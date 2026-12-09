//! Physical erasure is observable across every file in a graph namespace.
#![cfg(feature = "graph-cypher")]

use std::path::Path;
use volantis_db::ingest::{
    DeleteBatch, DocId, DocumentVersion, IngestBatch, IngestDocument, Revision,
};
use volantis_db::lifecycle::durability::{CommitTier, DurabilityMode};
use volantis_db::lifecycle::{CancelToken, DocumentFields, OpenOptions, QueryControl, Store};
use volantis_db::property_graph::staging::{StructuredOperation, StructuredWrite, WriteImage};
use volantis_db::property_graph::{
    ApplicationKey, CanonicalContents, EntityId, EntityKind, GraphDeleteMode, GraphGetOptions,
    GraphName, GraphProperty, GraphRevision, NodeId, NodeRef, PropertyData, PropertyValue, RelId,
};

const NODE_KEY: &str = "VDB2_node_key_ee2267e643";
const NODE_TEXT: &str = "VDB2_node_text_2778ded82d";
const EDGE_KEY: &str = "VDB2_edge_key_d27fbe47ca";
const EDGE_VALUE: &str = "VDB2_edge_value_6fc32edbcd";
const LIVE_TEXT: &str = "VDB2_live_text_4f6cebc5ec";
const DEAD: &[&str] = &[NODE_KEY, NODE_TEXT, EDGE_KEY, EDGE_VALUE];

fn scan(directory: &Path, marker: &str) -> Vec<std::path::PathBuf> {
    let mut matches = Vec::new();
    for entry in std::fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            matches.extend(scan(&path, marker));
        } else if std::fs::read(&path)
            .unwrap()
            .windows(marker.len())
            .any(|w| w == marker.as_bytes())
        {
            matches.push(path);
        }
    }
    matches
}

fn seed(store: &Store, control: &QueryControl) -> (NodeId, NodeId, RelId) {
    let rev1 = GraphRevision::new(1).unwrap();
    let rev2 = GraphRevision::new(2).unwrap();
    let dead = CanonicalContents::node(&mut [], &mut [], Some(NODE_TEXT), None).unwrap();
    let live = CanonicalContents::node(&mut [], &mut [], Some(LIVE_TEXT), None).unwrap();
    let a = ApplicationKey::new(EntityKind::Node, "people", NODE_KEY).unwrap();
    let b = ApplicationKey::new(EntityKind::Node, "people", "neighbour").unwrap();
    let edge = ApplicationKey::new(EntityKind::Relationship, "people", EDGE_KEY).unwrap();
    let properties = [GraphProperty::new(
        GraphName::new("note").unwrap(),
        PropertyValue::new(PropertyData::String(EDGE_VALUE)).unwrap(),
    )];
    let created = volantis_db::property_graph::with_local_refs(|refs| {
        let writes = [
            StructuredWrite {
                key: a,
                revision: rev1,
                operation: StructuredOperation::Create,
                image: Some(WriteImage::Node(&dead)),
            },
            StructuredWrite {
                key: b,
                revision: rev1,
                operation: StructuredOperation::Create,
                image: Some(WriteImage::Node(&live)),
            },
            StructuredWrite {
                key: edge,
                revision: rev1,
                operation: StructuredOperation::Create,
                image: Some(WriteImage::Relationship {
                    source: NodeRef::Local(refs.node(0).unwrap()),
                    target: NodeRef::Local(refs.node(1).unwrap()),
                    relationship_type: GraphName::new("LINK").unwrap(),
                    properties: &properties,
                }),
            },
        ];
        store.graph_apply(writes.as_slice(), control).unwrap()
    });
    store
        .graph_apply(
            [StructuredWrite {
                key: a,
                revision: rev2,
                operation: StructuredOperation::Delete(
                    created.receipts()[0].entity,
                    GraphDeleteMode::Detach,
                ),
                image: None,
            }]
            .as_slice(),
            control,
        )
        .unwrap();
    let [
        EntityId::Node(dead),
        EntityId::Node(live),
        EntityId::Relationship(edge),
    ] = std::array::from_fn(|i| created.receipts()[i].entity)
    else {
        panic!("unexpected graph receipts");
    };
    (dead, live, edge)
}

fn assert_graph(store: &Store, ids: (NodeId, NodeId, RelId), control: &QueryControl) {
    let nodes = store
        .get_nodes(
            &[ids.0, ids.1],
            GraphGetOptions {
                text: true,
                vector: false,
            },
            control,
        )
        .unwrap();
    assert!(nodes.nodes()[0].is_none());
    let live = nodes.nodes()[1].unwrap();
    assert_eq!(live.id, ids.1);
    assert_eq!(live.revision, GraphRevision::new(1).unwrap());
    assert_eq!(nodes.string(live.text.unwrap()), Some(LIVE_TEXT));
    assert!(
        store
            .get_relationships(&[ids.2], control)
            .unwrap()
            .relationships()[0]
            .is_none()
    );
}

fn assert_erased(path: &Path) {
    for marker in DEAD {
        assert!(
            scan(path, marker).is_empty(),
            "{marker} persists in {:?}",
            scan(path, marker)
        );
    }
    assert!(!scan(path, LIVE_TEXT).is_empty());
}

#[test]
fn erase_removes_detached_graph_bytes() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("people");
    let control = QueryControl::Cancel(CancelToken::new());
    let store = Store::create_graph(&path, OpenOptions::default(), None).unwrap();
    let ids = seed(&store, &control);
    for marker in DEAD {
        assert!(
            !scan(&path, marker).is_empty(),
            "{marker} must be present before erase"
        );
    }
    store.graph_erase().unwrap();
    assert_erased(&path);
    assert_graph(&store, ids, &control);
    store.close_graph().unwrap();
    let store = Store::open_graph(&path, OpenOptions::default(), None).unwrap();
    assert_erased(&path);
    assert_graph(&store, ids, &control);

    let image = CanonicalContents::node(&mut [], &mut [], None, None).unwrap();
    let recreated = store
        .graph_apply(
            [StructuredWrite {
                key: ApplicationKey::new(EntityKind::Node, "people", NODE_KEY).unwrap(),
                revision: GraphRevision::new(1).unwrap(),
                operation: StructuredOperation::Create,
                image: Some(WriteImage::Node(&image)),
            }]
            .as_slice(),
            &control,
        )
        .unwrap();
    assert_ne!(recreated.receipts()[0].entity, EntityId::Node(ids.0));
}

fn upsert_text(store: &Store, id: DocId, revision: u64, text: &str) {
    store
        .ingest(IngestBatch::new(vec![
            IngestDocument::new(
                DocumentVersion::new(id, Revision::new(revision)),
                vec![1.0, 0.0],
            )
            .with_text(text),
        ]))
        .unwrap();
}

#[test]
fn erase_removes_superseded_text_and_preserves_live_revisions() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("people");
    let options = OpenOptions::default();
    let store = Store::create_graph(&path, options.clone(), None).unwrap();
    let rewritten = DocId::new(5);
    let erased = DocId::new(6);
    let old_sealed = "VDB2_old_sealed_text_332d64";
    let old_active = "VDB2_old_active_text_d95469";
    let old_erased = "VDB2_old_erased_text_82ac55";
    let new_erased = "VDB2_new_erased_text_9c3855";
    let live = "VDB2_live_document_ad9c74";

    upsert_text(&store, rewritten, 1, old_sealed);
    upsert_text(&store, erased, 1, old_erased);
    store.seal().unwrap();
    upsert_text(&store, erased, 2, new_erased);
    store.seal().unwrap();
    upsert_text(&store, rewritten, 2, old_active);
    upsert_text(&store, rewritten, 3, live);
    store.delete(DeleteBatch::new(vec![erased])).unwrap();
    for marker in [old_sealed, old_active, old_erased, new_erased] {
        assert!(!scan(&path, marker).is_empty(), "fixture lost {marker}");
    }

    store.graph_erase().unwrap();
    let check = |store: &Store| {
        for marker in [old_sealed, old_active, old_erased, new_erased] {
            let hits = scan(&path, marker);
            assert!(hits.is_empty(), "{marker} persists in {hits:?}");
        }
        let rows = store
            .get_documents(&[rewritten, erased], DocumentFields::ALL)
            .unwrap();
        let doc = rows[0].as_ref().unwrap();
        assert_eq!(doc.revision, Revision::new(3));
        assert_eq!(doc.text.as_deref(), Some(live));
        assert!(rows[1].is_none());
    };
    check(&store);
    store.close_graph().unwrap();
    check(&Store::open_graph(&path, options, None).unwrap());
}

fn seed_people(
    store: &Store,
    control: &QueryControl,
    start: usize,
    count: usize,
    text: &str,
) -> Vec<EntityId> {
    let keys: Vec<_> = (start..start + count)
        .map(|person| format!("person:{person}"))
        .collect();
    let image = CanonicalContents::node(&mut [], &mut [], Some(text), None).unwrap();
    let writes: Vec<_> = keys
        .iter()
        .map(|key| StructuredWrite {
            key: ApplicationKey::new(EntityKind::Node, "people", key).unwrap(),
            revision: GraphRevision::new(1).unwrap(),
            operation: StructuredOperation::Create,
            image: Some(WriteImage::Node(&image)),
        })
        .collect();
    store
        .graph_apply(writes.as_slice(), control)
        .unwrap()
        .receipts()
        .iter()
        .map(|row| row.entity)
        .collect()
}

fn delete_person(store: &Store, control: &QueryControl, person: usize, id: EntityId) {
    store
        .graph_apply(
            [StructuredWrite {
                key: ApplicationKey::new(EntityKind::Node, "people", &format!("person:{person}"))
                    .unwrap(),
                revision: GraphRevision::new(2).unwrap(),
                operation: StructuredOperation::Delete(id, GraphDeleteMode::Detach),
                image: None,
            }]
            .as_slice(),
            control,
        )
        .unwrap();
}

#[test]
fn erase_is_bounded_and_preserves_clean_packs() {
    use std::time::{Duration, Instant};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("people");
    let control = QueryControl::Cancel(CancelToken::new());
    let options =
        OpenOptions::default().with_durability(DurabilityMode::Durable, CommitTier::Durable);
    let store = Store::create_graph(&path, options, None).unwrap();
    let healthy = "VDB2_untouched_people_pack_9801fe";
    let before = seed_people(&store, &control, 0, 500, healthy);
    assert_eq!(before.len(), 500);
    seed_people(&store, &control, 500, 500, "VDB2_other_people_pack_40fd4e");
    let mut healthy_packs = scan(&path, healthy);
    healthy_packs.retain(|path| path.extension().is_some_and(|ext| ext == "zgraph"));
    assert!(!healthy_packs.is_empty());

    let files = || -> std::collections::BTreeSet<_> {
        std::fs::read_dir(&path)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect()
    };
    let unknown = path.join("graph-ffffffffffffffffffffffffffffffff.zgraph");
    std::fs::write(&unknown, b"unregistered file").unwrap();
    let previous = files();
    let start = Instant::now();
    store.graph_erase().unwrap();
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "no-op: {:?}",
        start.elapsed()
    );
    assert_eq!(files(), previous);

    let mut pack_counts = Vec::new();
    for round in 0..6 {
        let key = 1000 + round;
        let id = seed_people(&store, &control, key, 1, "VDB2_deleted_person_c75386")[0];
        delete_person(&store, &control, key, id);
        let start = Instant::now();
        store.graph_erase().unwrap();
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "erase: {:?}",
            start.elapsed()
        );
        assert!(scan(&path, "VDB2_deleted_person_c75386").is_empty());
        assert!(
            healthy_packs.iter().all(|path| path.is_file()),
            "{healthy_packs:?}"
        );
        let after_erase = files();
        pack_counts.push(after_erase.len());
        store.graph_erase().unwrap();
        assert_eq!(files(), after_erase);
    }
    // A split may change the live pack count. Repeating the same amount of
    // work must settle instead of retaining a new generation of proof files.
    assert!(
        pack_counts[2..].iter().copied().max().unwrap() <= pack_counts[0] + 1,
        "erase accumulated files across rounds: {pack_counts:?}"
    );
    assert!(pack_counts[5] <= pack_counts[2], "{pack_counts:?}");
    eprintln!("erase file counts {pack_counts:?}");
}

#[test]
fn erase_drains_a_large_pack_with_many_live_records() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("people");
    let control = QueryControl::Cancel(CancelToken::new());
    let options = OpenOptions::default();
    let store = Store::create_graph(&path, options.clone(), None).unwrap();
    let marker = "VDB2_shared_large_pack_42cefd";
    let ids = seed_people(&store, &control, 0, 2400, marker);
    let target_key = "person:2399";
    delete_person(&store, &control, 2399, ids[2399]);
    assert!(
        scan(&path, target_key).iter().any(|file| {
            file.extension().is_some_and(|ext| ext == "zgraph")
                && std::fs::read(file)
                    .unwrap()
                    .windows(marker.len())
                    .filter(|bytes| *bytes == marker.as_bytes())
                    .take(513)
                    .count()
                    > 512
        }),
        "fixture must place the deleted key with more than one relocation window of live records"
    );

    store.graph_erase().unwrap();
    assert!(!path.join("graph-erase.ze").exists());
    assert!(scan(&path, target_key).is_empty());
    store.close_graph().unwrap();
    let reopened = Store::open_graph(&path, options, None).unwrap();
    assert!(scan(&path, target_key).is_empty());
    let [EntityId::Node(first), EntityId::Node(last)] = [ids[0], ids[2398]] else {
        panic!("fixture must contain nodes");
    };
    let result = reopened
        .get_nodes(
            &[first, last],
            GraphGetOptions {
                text: true,
                vector: false,
            },
            &control,
        )
        .unwrap();
    for node in result.nodes().iter().flatten() {
        assert_eq!(result.string(node.text.unwrap()), Some(marker));
    }
    assert_eq!(result.nodes().iter().flatten().count(), 2);
}

#[test]
fn erase_removes_overflow_application_keys() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("people");
    let control = QueryControl::Cancel(CancelToken::new());
    let store = Store::create_graph(&path, OpenOptions::default(), None).unwrap();
    let prefix = "overflow".repeat(640);
    let dead = "VDB2_dead_overflow_key_5649fe";
    let live = "VDB2_live_overflow_key_655ed1";
    let key_a = format!("{prefix}:{dead}");
    let key_b = format!("{prefix}:{live}");
    let a = ApplicationKey::new(EntityKind::Node, "people", &key_a).unwrap();
    let b = ApplicationKey::new(EntityKind::Node, "people", &key_b).unwrap();
    let image = CanonicalContents::node(&mut [], &mut [], None, None).unwrap();
    let create = [a, b].map(|key| StructuredWrite {
        key,
        revision: GraphRevision::new(1).unwrap(),
        operation: StructuredOperation::Create,
        image: Some(WriteImage::Node(&image)),
    });
    let ack = store.graph_apply(create.as_slice(), &control).unwrap();
    let delete = [StructuredWrite {
        key: a,
        revision: GraphRevision::new(2).unwrap(),
        operation: StructuredOperation::Delete(ack.receipts()[0].entity, GraphDeleteMode::Detach),
        image: None,
    }];
    store.graph_apply(delete.as_slice(), &control).unwrap();

    assert!(!scan(&path, dead).is_empty());
    store.graph_erase().unwrap();
    assert!(scan(&path, dead).is_empty());
    assert!(!scan(&path, live).is_empty());
    store.close_graph().unwrap();
    let reopened = Store::open_graph(&path, OpenOptions::default(), None).unwrap();
    reopened.graph_erase().unwrap();
    assert!(scan(&path, dead).is_empty());
    assert!(!scan(&path, live).is_empty());
}

#[cfg(feature = "test-seams")]
#[test]
fn erase_recovers_at_every_io_step() {
    crash_replay(0);
}

#[cfg(feature = "test-seams")]
#[test]
fn erase_recovers_at_every_io_step_with_many_packs() {
    crash_replay(14);
}

#[cfg(feature = "test-seams")]
fn crash_replay(extra_packs: usize) {
    use std::sync::Arc;
    use volantis_db::graph_storage_fault_test_support::open_native_graph_with_infrastructure;
    use volantis_db::vfs::{
        StdVfs, SyncKind, Vfs,
        crash::{CrashOperation, MemoryVfs, RecordingVfs},
    };

    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("source");
    let control = QueryControl::Cancel(CancelToken::new());
    let options = OpenOptions::default();
    let store = Store::open(&path, options.clone()).unwrap();
    store.enable_graph().unwrap();
    for index in 0..extra_packs {
        seed_people(
            &store,
            &control,
            index * 10,
            10,
            "VDB2_crash_fixture_live_pack",
        );
    }
    let ids = seed(&store, &control);
    let rewritten = DocId::new(42);
    upsert_text(&store, rewritten, 1, "VDB2_crash_old_document");
    store.seal().unwrap();
    upsert_text(&store, rewritten, 2, "VDB2_crash_current_document");
    store.seal().unwrap();
    store.close_graph().unwrap();

    let vfs = Arc::new(RecordingVfs::new(StdVfs));
    let store = open_native_graph_with_infrastructure(&path, options, vfs.clone()).unwrap();
    let start = vfs.operations().unwrap().len();
    let image = MemoryVfs::new();
    for entry in std::fs::read_dir(&path).unwrap() {
        let entry = entry.unwrap();
        image
            .insert(entry.path(), std::fs::read(entry.path()).unwrap())
            .unwrap();
    }
    let pack_count = image
        .files()
        .unwrap()
        .keys()
        .filter(|path| path.extension().is_some_and(|ext| ext == "zgraph"))
        .count();
    assert!(pack_count >= extra_packs * 2);
    store.graph_erase().unwrap();
    let operations = vfs.operations().unwrap();
    let operations = &operations[start..];
    // Erase upgrades a derived store to full sync before publication.
    let mut unsynced_objects = std::collections::BTreeSet::new();
    for (index, operation) in operations.iter().enumerate() {
        match operation {
            CrashOperation::Write { path, .. }
                if path.extension().is_some_and(|ext| ext == "zgraph") =>
            {
                unsynced_objects.insert(path);
            }
            CrashOperation::Sync {
                path,
                kind: SyncKind::Full,
            } => {
                unsynced_objects.remove(path);
            }
            CrashOperation::Append { path, .. } if path.ends_with("wal.ze") => {
                assert!(
                    unsynced_objects.is_empty(),
                    "unsynced objects at WAL step {index}"
                );
                assert_eq!(
                    operations.get(index + 1),
                    Some(&CrashOperation::Sync {
                        path: path.clone(),
                        kind: SyncKind::Full
                    }),
                    "WAL at step {index} was not full-synced",
                );
            }
            _ => {}
        }
    }
    assert!(unsynced_objects.is_empty());
    assert!(operations.iter().any(|op| matches!(
        op, CrashOperation::Append { path, .. } if path.ends_with("wal.ze")
    )));
    assert!(operations.iter().any(|op| matches!(
        op, CrashOperation::Rename { to, .. } if to.ends_with("wal.ze")
    )));
    assert!(operations.iter().any(|op| matches!(
        op, CrashOperation::Delete { path } if path.extension().is_some_and(|ext| ext == "zgraph")
    )));
    assert_eq!(
        operations
            .iter()
            .filter(|op| matches!(
                op, CrashOperation::Rename { to, .. } if to.ends_with("graph-erase.ze")
            ))
            .count(),
        2
    );
    let verify = |image: &MemoryVfs, step: usize, complete: bool| {
        let dir = tempfile::tempdir().unwrap();
        let replica = dir.path().join("replica");
        std::fs::create_dir(&replica).unwrap();
        for (file, bytes) in image.files().unwrap() {
            std::fs::write(replica.join(file.file_name().unwrap()), bytes).unwrap();
        }
        let intent = replica.join("graph-erase.ze").exists();
        let recovered = Store::open(&replica, OpenOptions::default())
            .unwrap_or_else(|error| panic!("erase I/O step {step}: {error}"));
        assert_graph(&recovered, ids, &control);
        let docs = recovered
            .get_documents(&[rewritten], DocumentFields::ALL)
            .unwrap();
        assert_eq!(
            docs[0].as_ref().unwrap().text.as_deref(),
            Some("VDB2_crash_current_document")
        );
        if intent || complete {
            assert_erased(&replica);
            assert!(
                scan(&replica, "VDB2_crash_old_document").is_empty(),
                "step {step}"
            );
            assert!(!replica.join("graph-erase.ze").exists());
        }
    };
    let mut complete = false;
    let mut torn_wal_checked = false;
    verify(&image, 0, false);
    for (index, operation) in operations.iter().enumerate() {
        match operation {
            CrashOperation::Write { path, bytes } => image.write(path, bytes).unwrap(),
            CrashOperation::OpenAppend { path } => {
                image.open_append(path).unwrap();
            }
            CrashOperation::Append { path, bytes } => {
                if !torn_wal_checked && path.ends_with("wal.ze") {
                    let torn = image.snapshot().unwrap();
                    torn.open_append(path)
                        .unwrap()
                        .append(&bytes[..bytes.len() / 2])
                        .unwrap();
                    verify(&torn, index + 1, false);
                    torn_wal_checked = true;
                }
                image.open_append(path).unwrap().append(bytes).unwrap();
            }
            CrashOperation::Rename { from, to } => image.rename(from, to).unwrap(),
            CrashOperation::Delete { path } => {
                image.delete(path).unwrap();
                complete |= path.ends_with("graph-erase.ze");
            }
            CrashOperation::Sync { .. } => {}
        }
        verify(&image, index + 1, complete);
    }
    assert!(torn_wal_checked);
    assert!(complete);
    eprintln!(
        "graph erase recovered after all {} I/O steps and one torn WAL with {pack_count} pre-erase packs",
        operations.len(),
    );
}
