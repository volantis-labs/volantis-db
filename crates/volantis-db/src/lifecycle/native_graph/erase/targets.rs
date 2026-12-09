//! Identify obsolete payloads before publishing or rewriting any objects.

use super::super::{NativeGraphError, Store};
use super::io;
use crate::lifecycle::QueryControl;
use crate::property_graph::storage::artifact::{
    self, ArtifactId, BlockKind, ContainerKind, PhysicalRef,
};
use crate::property_graph::storage::memory::StorageMemory;
use crate::property_graph::storage::payload::PayloadRef;
use crate::property_graph::storage::records::{EraseRecord, erase_fence, erase_record};
use crate::property_graph::storage::stream::PayloadSlice;
use crate::property_graph::storage::tree::directory::{
    BlockSource, DirectoryCursor, TreeError, TreeResources,
};
use crate::property_graph::storage::tree::{Cell, Key, TreeKind, decode_page};
use crate::property_graph::storage::{MAX_NATIVE_ARTIFACTS, NativePreparationSource};
use crate::property_graph::{EntityId, GraphGeneration, StoreInstanceId};
use std::collections::{HashMap, HashSet};
use xxhash_rust::xxh3::xxh3_64;

pub(super) struct EraseTargets {
    pub(super) packs: Vec<ArtifactId>,
    pub(super) sweep: bool,
    pub(super) hidden_relationships: bool,
}

#[derive(Default)]
struct LiveBytes {
    // Match relocated copies by content. The checksum only indexes candidates;
    // equality is checked against the authenticated live block.
    blocks: HashMap<(u16, u64), PhysicalRef>,
    keys: HashSet<Vec<u8>>,
}

impl LiveBytes {
    fn trace(
        &mut self,
        source: &NativePreparationSource<'_, '_>,
        store: StoreInstanceId,
        generation: GraphGeneration,
        payload: PayloadRef,
        resources: &mut TreeResources<'_>,
    ) -> Result<(), TreeError> {
        let root = payload.reference();
        if sensitive(root.kind) {
            self.remember(source, root, resources)?;
            return Ok(());
        }
        let mut index = 1;
        while let Some(reference) =
            payload.physical_reference_at(source, store, generation, index, resources)?
        {
            self.remember(source, reference, resources)?;
            index += 1;
        }
        Ok(())
    }

    fn remember(
        &mut self,
        source: &NativePreparationSource<'_, '_>,
        reference: PhysicalRef,
        resources: &mut TreeResources<'_>,
    ) -> Result<(), TreeError> {
        let block = source.resolve(reference, resources)?;
        self.blocks
            .insert((reference.kind as u16, xxh3_64(block.payload())), reference);
        Ok(())
    }

    fn contains(
        &self,
        source: &NativePreparationSource<'_, '_>,
        kind: BlockKind,
        bytes: &[u8],
        resources: &mut TreeResources<'_>,
    ) -> Result<bool, TreeError> {
        match self.blocks.get(&(kind as u16, xxh3_64(bytes))) {
            Some(&reference) => Ok(source.resolve(reference, resources)?.payload() == bytes),
            None => Ok(false),
        }
    }
}

fn sensitive(kind: BlockKind) -> bool {
    matches!(
        kind,
        BlockKind::CanonicalImage
            | BlockKind::OperationProvenance
            | BlockKind::PayloadChunk
            | BlockKind::StoredText
            | BlockKind::StoredVector
    )
}

impl Store {
    pub(super) fn graph_erase_targets(
        &self,
        control: &QueryControl,
    ) -> Result<EraseTargets, NativeGraphError> {
        use crate::property_graph::resources::GraphResources;
        use crate::property_graph::staging::{WriteLimits, WriteMemory};

        let lease = self.admit_native_read()?;
        let bundle = lease.bundle();
        let roots = bundle.roots();
        let shared = GraphResources::from_store(self)?;
        let write = WriteMemory::new(&shared, WriteLimits::default())?;
        let storage = StorageMemory::new(&write, control, 32 * 1024 * 1024)?;
        let source = NativePreparationSource::new(&lease, &storage, MAX_NATIVE_ARTIFACTS)?;
        let mut resources = TreeResources::for_prepare(&storage, u64::MAX)?;
        let mut live = LiveBytes::default();
        let mut nodes = HashSet::new();
        let mut relationships = HashSet::new();
        let mut sweep = false;
        let mut hidden_relationships = false;

        for kind in [TreeKind::Nodes, TreeKind::Relationships] {
            let mut cursor =
                DirectoryCursor::seek(&source, roots.directory(kind)?, None, &mut resources)?;
            while let Some(entry) = cursor.next_entry(&mut resources)? {
                let stream = PayloadSlice::new(
                    &source,
                    roots.store(),
                    entry.creation_generation(),
                    PayloadRef::decode(entry.value())?,
                );
                let payloads = match erase_record(stream, &mut resources)? {
                    EraseRecord::Node(id, payloads) => {
                        nodes.insert(id);
                        payloads
                    }
                    EraseRecord::Relationship(id, from, to, payloads)
                        if nodes.contains(&from) && nodes.contains(&to) =>
                    {
                        relationships.insert(id);
                        payloads
                    }
                    EraseRecord::Relationship(..) => {
                        hidden_relationships = true;
                        sweep = true;
                        continue;
                    }
                    EraseRecord::Tombstone => {
                        sweep = true;
                        continue;
                    }
                };
                for payload in payloads {
                    live.trace(
                        &source,
                        roots.store(),
                        entry.creation_generation(),
                        payload,
                        &mut resources,
                    )?;
                }
            }
        }

        let mut cursor = DirectoryCursor::seek(
            &source,
            roots.directory(TreeKind::KeyFences)?,
            None,
            &mut resources,
        )?;
        while let Some(entry) = cursor.next_entry(&mut resources)? {
            let (id, deleted) = erase_fence(entry.value())?;
            let present = match id {
                EntityId::Node(id) => nodes.contains(&id),
                EntityId::Relationship(id) => relationships.contains(&id),
            };
            if deleted || !present {
                hidden_relationships |= !deleted && matches!(id, EntityId::Relationship(_));
                sweep = true;
                continue;
            }
            match entry.key() {
                Key::Inline(key) => {
                    live.keys.insert(key.to_vec());
                }
                Key::Overflow {
                    logical_length,
                    reference,
                } => live.trace(
                    &source,
                    roots.store(),
                    entry.creation_generation(),
                    PayloadRef::new(BlockKind::OverflowKey, logical_length, reference)?,
                    &mut resources,
                )?,
            }
        }

        let mut packs = Vec::new();
        for path in self
            .vfs
            .list(&self.directory)
            .map_err(|error| io(&self.directory, error))?
        {
            let Some(id) = super::super::recovery::artifact_name(&path) else {
                continue;
            };
            let bytes = self.vfs.read(&path).map_err(|error| io(&path, error))?;
            let Ok(frame) =
                artifact::decode(ContainerKind::Object, Some((roots.store(), id)), &bytes)
            else {
                // Unknown files do not establish an erase obligation. Reclaim
                // separately proves ownership of interrupted preparations.
                continue;
            };
            for index in 0..frame.block_count() {
                let reference = frame.reference(index).map_err(TreeError::from)?;
                if sensitive(reference.kind) {
                    let payload = frame
                        .resolve_framed_block(reference)
                        .map_err(TreeError::from)?;
                    if !live.contains(&source, reference.kind, payload, &mut resources)? {
                        packs.push(id);
                        break;
                    }
                } else if reference.kind == BlockKind::TreePage {
                    let payload = frame
                        .resolve_framed_block(reference)
                        .map_err(TreeError::from)?;
                    let kind = TreeKind::KeyFences;
                    if payload.get(6..8) != Some(&(kind as u16).to_le_bytes()) {
                        continue;
                    }
                    let page = decode_page(kind, payload).map_err(TreeError::from)?;
                    let mut obsolete = false;
                    for cell in 0..page.cell_count().map_err(TreeError::from)? {
                        let key = match page.cell(cell).map_err(TreeError::from)? {
                            Cell::Leaf { key, .. } => Some(key),
                            Cell::Branch { upper, .. } => upper,
                        };
                        if let Some(Key::Inline(key)) = key {
                            obsolete = !live.keys.contains(key);
                            if obsolete {
                                break;
                            }
                        }
                    }
                    if obsolete {
                        packs.push(id);
                        break;
                    }
                }
            }
        }
        packs.sort_unstable();
        Ok(EraseTargets {
            packs,
            sweep,
            hidden_relationships,
        })
    }
}
