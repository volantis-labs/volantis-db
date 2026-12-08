//! Physical erasure is observable across every file in a graph namespace.
#![cfg(feature = "graph-cypher")]

use std::path::Path;
use volantis_db::lifecycle::{CancelToken, OpenOptions, QueryControl, Store};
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

#[cfg(feature = "test-seams")]
#[test]
fn erase_recovers_at_each_publication_boundary() {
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
    let ids = seed(&store, &control);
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
    store.graph_erase().unwrap();
    let operations = vfs.operations().unwrap();
    let operations = &operations[start..];
    // Even though this store defaults to derived durability, erase must
    // sync every replacement artifact and WAL append before publication.
    for (index, operation) in operations.iter().enumerate() {
        if let CrashOperation::Append { path, .. } | CrashOperation::Write { path, .. } = operation
            && (path.ends_with("wal.ze") || path.extension().is_some_and(|ext| ext == "zgraph"))
        {
            assert_eq!(
                operations.get(index + 1),
                Some(&CrashOperation::Sync {
                    path: path.clone(),
                    kind: SyncKind::Full
                }),
                "erase I/O step {index} was not full-synced",
            );
        }
    }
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
        if intent || complete {
            assert_erased(&replica);
        }
    };
    let mut phase = 0;
    let mut boundaries = std::collections::BTreeSet::new();
    let mut torn_wal_checked = false;
    verify(&image, 0, false);
    for (index, operation) in operations.iter().enumerate() {
        let boundary = match operation {
            CrashOperation::Write { path, bytes } => {
                image.write(path, bytes).unwrap();
                if path.ends_with(".graph-erase.ze.tmp") {
                    "write erase intent"
                } else if path.ends_with(".wal.ze.purge.tmp") {
                    "write replacement WAL"
                } else if path.extension().is_some_and(|ext| ext == "zgraph") {
                    "write graph artifact"
                } else {
                    "write checkpoint data"
                }
            }
            CrashOperation::OpenAppend { path } => {
                image.open_append(path).unwrap();
                continue;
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
                "append WAL"
            }
            CrashOperation::Rename { from, to } => {
                image.rename(from, to).unwrap();
                if to.ends_with("graph-erase.ze") {
                    phase += 1;
                    "publish erase intent"
                } else if to.ends_with("wal.ze") {
                    "replace WAL"
                } else {
                    "publish checkpoint"
                }
            }
            CrashOperation::Delete { path } => {
                image.delete(path).unwrap();
                if path.ends_with("graph-erase.ze") {
                    "remove erase intent"
                } else if path.extension().is_some_and(|ext| ext == "zgraph") {
                    "unlink graph artifact"
                } else {
                    "unlink temporary file"
                }
            }
            // Sync changes durability without changing the issued byte image.
            CrashOperation::Sync { .. } => continue,
        };
        if boundaries.insert((phase, boundary)) {
            verify(&image, index + 1, boundary == "remove erase intent");
        }
    }
    assert!(torn_wal_checked);
    assert!(boundaries.contains(&(1, "append WAL")));
    assert!(boundaries.contains(&(2, "unlink graph artifact")));
    assert!(boundaries.contains(&(2, "replace WAL")));
    eprintln!(
        "graph erase recovered at {} I/O boundaries and one torn WAL",
        boundaries.len()
    );
}
