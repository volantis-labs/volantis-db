//! Durable, synchronous erase of graph records after logical deletion.

mod targets;

use super::maintenance::{self, Erasure, MaintenanceLimits, NativeMaintenanceReport};
use super::write::io;
use super::{NativeGraphError, NativeGraphPublication, Store, StoreError};
use crate::lifecycle::durability::DurabilityPolicy;
use crate::lifecycle::{CancelToken, QueryControl};
use crate::property_graph::storage::artifact::{self, ArtifactId, BlockKind, ContainerKind};
use crate::property_graph::storage::consolidation::SweepResume;
use crate::property_graph::storage::tree::TreeKind;
use crate::vfs::SyncKind;
use std::io::ErrorKind;
use std::path::Path;
use std::sync::atomic::Ordering;

const INTENT: &str = "graph-erase.ze";
const TEMP: &str = ".graph-erase.ze.tmp";
const MAGIC: &[u8; 8] = b"VDBERASE";

const TARGET_MAGIC: &[u8; 8] = b"VDBERTGT";

enum EraseIntent {
    Sweep,
    LegacyCutoff(u64),
    Targets(Vec<ArtifactId>),
}

struct EraseGuard<'a> {
    publication: &'a NativeGraphPublication,
    durable_intent: bool,
}

impl Drop for EraseGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.publication.state.lock() {
            state.erase_owner = None;
            if !self.durable_intent {
                state.erase_pending = false;
                self.publication
                    .erase_durability
                    .store(false, Ordering::Release);
            }
        }
    }
}

impl Store {
    pub(crate) fn graph_storage_durability(&self) -> DurabilityPolicy {
        if self.native_graph.erase_durability.load(Ordering::Acquire) {
            DurabilityPolicy::FULL
        } else {
            self.durability_policy
        }
    }

    pub(crate) fn prepare_graph_erase_recovery(&self) -> Result<(), NativeGraphError> {
        if self.graph_erase_intent()?.is_some() {
            self.native_graph
                .erase_durability
                .store(true, Ordering::Release);
        }
        Ok(())
    }

    pub(crate) fn recover_pending_graph_erase(&self) -> Result<(), NativeGraphError> {
        if self.graph_erase_intent()?.is_some() {
            self.erase_native_graph()?;
        } else {
            // The pre-rename intent carries no erasure obligation.
            let temp = self.directory.join(TEMP);
            if !self
                .native_graph
                .read_only
                .load(std::sync::atomic::Ordering::Acquire)
            {
                self.remove_erase_file(&temp)?;
            }
        }
        Ok(())
    }

    pub(crate) fn erase_native_graph(&self) -> Result<(), NativeGraphError> {
        self.native_graph.require_writable()?;
        let _maintenance = self
            .maintenance
            .lock()
            .map_err(|_| StoreError::Synchronization {
                component: "graph erase",
            })?;
        let mut exclusive = self.admit_graph_erase()?;
        let control = QueryControl::Cancel(CancelToken::new());
        let intent = self.graph_erase_intent()?;
        exclusive.durable_intent = intent.is_some();
        let mut plan = None;
        if intent.is_none() {
            let targets = self.graph_erase_targets(&control)?;
            if !targets.sweep
                && targets.packs.is_empty()
                && self.obsolete_document_ids_for_erase()?.is_empty()
            {
                return Ok(());
            }
            plan = Some(targets);
        }
        if intent.is_none() && self.durability_policy != DurabilityPolicy::FULL {
            // Protect earlier acknowledged writes before the erase intent can
            // survive a crash independently of a derived store's old policy.
            let _state = self
                .state
                .lock()
                .map_err(|_| StoreError::Synchronization { component: "state" })?;
            let _wal = self
                .wal_writer
                .lock()
                .map_err(|_| StoreError::Synchronization {
                    component: "WAL writer",
                })?;
            self.sync_erase_baseline(self.vfs.as_ref(), true)?;
        }
        self.native_graph
            .erase_durability
            .store(true, Ordering::Release);
        let mut relocation_remaining = true;
        let mut targets = match intent {
            Some(EraseIntent::Targets(packs)) => packs,
            Some(EraseIntent::LegacyCutoff(cutoff)) => self.legacy_erase_targets(cutoff)?,
            intent => {
                if intent.is_none() {
                    exclusive.durable_intent = true;
                    self.write_graph_erase_intent(MAGIC, &0_u64.to_le_bytes())?;
                }
                self.erase_deleted_documents_locked().map_err(|error| {
                    StoreError::PurgeRecovery {
                        detail: error.to_string(),
                    }
                })?;
                let plan = match plan {
                    Some(plan) => plan,
                    None => self.graph_erase_targets(&control)?,
                };
                if plan.sweep {
                    relocation_remaining = self.sweep_graph_for_erase(
                        &control,
                        plan.hidden_relationships,
                        &plan.packs,
                    )?;
                }
                let mut bytes = Vec::with_capacity(plan.packs.len() * 16);
                for id in &plan.packs {
                    bytes.extend_from_slice(&id.get().to_le_bytes());
                }
                bytes.extend_from_slice(&xxhash_rust::xxh3::xxh3_64(&bytes).to_le_bytes());
                self.write_graph_erase_intent(TARGET_MAGIC, &bytes)?;
                plan.packs
            }
        };

        if !targets.is_empty() || self.erase_reclaim_in_progress()? {
            self.drain_graph_for_erase(&mut targets, relocation_remaining, &control)?;
        }
        self.fold_graph_erase(&control)?;
        // Exclude ordinary seal/close while removing obsolete temporary paths.
        let lifecycle = self
            .state
            .lock()
            .map_err(|_| StoreError::Synchronization { component: "state" })?;
        match *lifecycle {
            super::StoreState::Open => {}
            super::StoreState::Closing => return Err(StoreError::Closing.into()),
            super::StoreState::Closed => return Err(StoreError::Closed.into()),
        }
        self.cleanup_erase_orphans()?;
        super::super::cleanup_open_orphans(self)?;
        self.remove_erase_file(&self.directory.join(".wal.ze.purge.tmp"))?;
        self.remove_erase_file(&self.directory.join(TEMP))?;
        self.remove_erase_file(&self.directory.join(INTENT))?;

        let mut state =
            self.native_graph
                .state
                .lock()
                .map_err(|_| StoreError::Synchronization {
                    component: "graph erase",
                })?;
        state.erase_pending = false;
        self.native_graph
            .erase_durability
            .store(false, Ordering::Release);
        Ok(())
    }

    fn admit_graph_erase(&self) -> Result<EraseGuard<'_>, NativeGraphError> {
        self.require_no_snapshot_views()?;
        let mut state =
            self.native_graph
                .state
                .lock()
                .map_err(|_| StoreError::Synchronization {
                    component: "graph erase",
                })?;
        if state.current.is_none() {
            return Err(NativeGraphError::NotInstalled);
        }
        if state.closing || state.admissions_stopped {
            return Err(StoreError::Closing.into());
        }
        if state.leases.iter().any(Option::is_some)
            || state.preparations.iter().any(Option::is_some)
            || state.spills.iter().any(Option::is_some)
        {
            return Err(StoreError::SnapshotViewsOpen.into());
        }
        let was_pending = state.erase_pending;
        state.erase_pending = true;
        state.erase_owner = Some(std::thread::current().id());
        Ok(EraseGuard {
            publication: &self.native_graph,
            durable_intent: was_pending,
        })
    }

    fn graph_erase_intent(&self) -> Result<Option<EraseIntent>, NativeGraphError> {
        let path = self.directory.join(INTENT);
        match self.vfs.read(&path) {
            Ok(bytes) => {
                let (magic, body) = bytes
                    .split_at_checked(8)
                    .ok_or(NativeGraphError::Invalid("graph erase intent size"))?;
                if magic == TARGET_MAGIC {
                    let (body, checksum) =
                        body.split_last_chunk::<8>()
                            .ok_or(NativeGraphError::Invalid(
                                "graph erase target checksum extent",
                            ))?;
                    if xxhash_rust::xxh3::xxh3_64(body) != u64::from_le_bytes(*checksum) {
                        return Err(NativeGraphError::Invalid("graph erase target checksum"));
                    }
                    if body.len() % 16 != 0 {
                        return Err(NativeGraphError::Invalid("graph erase target extent"));
                    }
                    let packs = body
                        .as_chunks::<16>()
                        .0
                        .iter()
                        .map(|id| ArtifactId::new(u128::from_le_bytes(*id)))
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(
                            crate::property_graph::storage::tree::directory::TreeError::from,
                        )?;
                    if !packs.is_sorted_by(|left, right| left < right) {
                        return Err(NativeGraphError::Invalid("graph erase target order"));
                    }
                    return Ok(Some(EraseIntent::Targets(packs)));
                }
                if magic != MAGIC {
                    return Err(NativeGraphError::Invalid("graph erase intent magic"));
                }
                let cutoff = u64::from_le_bytes(
                    body.try_into()
                        .map_err(|_| NativeGraphError::Invalid("graph erase intent size"))?,
                );
                Ok(Some(if cutoff == 0 {
                    EraseIntent::Sweep
                } else {
                    EraseIntent::LegacyCutoff(cutoff)
                }))
            }
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
            Err(error) => Err(io(&path, error)),
        }
    }

    fn write_graph_erase_intent(
        &self,
        magic: &[u8; 8],
        body: &[u8],
    ) -> Result<(), NativeGraphError> {
        let path = self.directory.join(INTENT);
        let temp = self.directory.join(TEMP);
        let mut bytes = Vec::with_capacity(8 + body.len());
        bytes.extend_from_slice(magic);
        bytes.extend_from_slice(body);
        self.vfs.write(&temp, &bytes).map_err(|e| io(&temp, e))?;
        self.vfs
            .sync(&temp, SyncKind::Full)
            .map_err(|e| io(&temp, e))?;
        self.vfs.rename(&temp, &path).map_err(|e| io(&path, e))?;
        self.vfs
            .sync(&self.directory, SyncKind::Full)
            .map_err(|e| io(&self.directory, e))
    }

    fn remove_erase_file(&self, path: &Path) -> Result<(), NativeGraphError> {
        match self.vfs.delete(path) {
            Ok(()) => self
                .vfs
                .sync(&self.directory, SyncKind::Full)
                .map_err(|e| io(&self.directory, e)),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
            Err(error) => Err(io(path, error)),
        }
    }

    fn erase_reclaim_in_progress(&self) -> Result<bool, NativeGraphError> {
        let state = self
            .native_graph
            .state
            .lock()
            .map_err(|_| StoreError::Synchronization {
                component: "graph erase",
            })?;
        Ok(state
            .current
            .as_ref()
            .is_some_and(|bundle| bundle.reclaim().is_some()))
    }

    fn fold_graph_erase(&self, control: &QueryControl) -> Result<(), NativeGraphError> {
        let lease = self.admit_native_read()?;
        let needs_fold = lease.bundle().base().fold.envelope_sequence != lease.bundle().sequence();
        drop(lease);
        if needs_fold {
            self.checkpoint_native_graph_with_documents(control, true)?;
        }
        Ok(())
    }

    /// Erasure excludes readers, preparations and spills. Once its roots
    /// are folded, only the durable manifest can still require a graph pack.
    /// Reclaim's own proof objects may have become unregistered at that fold.
    fn cleanup_erase_orphans(&self) -> Result<(), NativeGraphError> {
        let (store, sequence) = {
            let state =
                self.native_graph
                    .state
                    .lock()
                    .map_err(|_| StoreError::Synchronization {
                        component: "graph erase",
                    })?;
            let bundle = state
                .current
                .as_ref()
                .ok_or(NativeGraphError::NotInstalled)?;
            (bundle.base().store, bundle.sequence())
        };
        let wal = self
            .wal_writer
            .lock()
            .map_err(|_| StoreError::Synchronization {
                component: "WAL writer",
            })?;
        let manifest = crate::manifest::io::load_manifest(
            self.vfs.as_ref(),
            &self.directory.join(crate::manifest::io::MANIFEST_FILE),
            wal.as_ref().ok_or(StoreError::ReadOnly)?.durable_end(),
        )
        .map_err(StoreError::Manifest)?;
        let graph = manifest.graph.ok_or(NativeGraphError::NotInstalled)?;
        let state = graph.state().map_err(StoreError::Manifest)?;
        if state.sequence != sequence || state.store != store || state.reclaim.is_some() {
            return Err(NativeGraphError::Invalid(
                "graph erase cleanup requires folded roots",
            ));
        }
        let retained: std::collections::HashSet<_> =
            graph.objects.iter().map(|object| object.artifact).collect();
        let mut removed = false;
        for path in self
            .vfs
            .list(&self.directory)
            .map_err(|error| io(&self.directory, error))?
        {
            let Some(id) = super::recovery::artifact_name(&path) else {
                continue;
            };
            if retained.contains(&id) {
                continue;
            }
            let bytes = self.vfs.read(&path).map_err(|error| io(&path, error))?;
            if artifact::decode(ContainerKind::Object, Some((state.store, id)), &bytes).is_ok() {
                self.vfs.delete(&path).map_err(|error| io(&path, error))?;
                removed = true;
            }
        }
        if removed {
            self.vfs
                .sync(&self.directory, SyncKind::Full)
                .map_err(|error| io(&self.directory, error))?;
        }
        Ok(())
    }

    fn graph_erase_step(
        &self,
        control: &QueryControl,
        erasure: Erasure<'_>,
    ) -> Result<NativeMaintenanceReport, NativeGraphError> {
        let mut limits = MaintenanceLimits {
            relocation_bytes: 6 * 1024 * 1024,
            work: (!matches!(erasure, Erasure::Reclaim)).then_some(4 * 1024 * 1024 * 1024),
            ..MaintenanceLimits::default()
        };
        loop {
            let admission = self.admit_native_graph_maintenance()?;
            let result =
                maintenance::commit_step(self, &admission, control, limits, None, Some(erasure));
            match result {
                Err(NativeGraphError::StalePreparation) => continue,
                Err(NativeGraphError::Read(
                    crate::property_graph::storage::tree::directory::TreeError::Memory
                    | crate::property_graph::storage::tree::directory::TreeError::Work,
                )) if matches!(erasure, Erasure::Relocate(_) | Erasure::Sweep { .. })
                    && limits.relocation_bytes > MaintenanceLimits::default().relocation_bytes =>
                {
                    limits.relocation_bytes /= 2;
                }
                _ => return result,
            }
        }
    }

    fn sweep_graph_for_erase(
        &self,
        control: &QueryControl,
        hidden_relationships: bool,
        packs: &[ArtifactId],
    ) -> Result<bool, NativeGraphError> {
        if self.admit_native_read()?.bundle().sequence() == 0 {
            return Ok(false);
        }
        *self
            .native_graph
            .sweep_resume
            .lock()
            .map_err(|_| StoreError::Synchronization {
                component: "graph erase sweep",
            })? = SweepResume::default();
        // Hidden relationships need a separate sweep so an unvisited
        // incident record cannot get copied into a replacement pack.
        let mut targets = if hidden_relationships { &[][..] } else { packs };
        let mut relationships_finished = !hidden_relationships;
        let mut node_passes = 0;
        let mut relocation_remaining = hidden_relationships;
        loop {
            let report = self.graph_erase_step(
                control,
                Erasure::Sweep {
                    hidden_relationships,
                    targets,
                },
            )?;
            let Some(erased_records) = report.erasure_sweep else {
                continue;
            };
            if !targets.is_empty() {
                relocation_remaining = report.relocation_remaining;
                targets = &[];
            }
            let resume =
                self.native_graph
                    .sweep_resume
                    .lock()
                    .map_err(|_| StoreError::Synchronization {
                        component: "graph erase sweep",
                    })?;
            if relationships_finished && resume.nodes.is_none() {
                node_passes += 1;
            }
            relationships_finished |= resume.relationships.is_none();
            // The first wrap can start partway through the node directory.
            // Visit it again with all hidden relationships already removed.
            let finished = if hidden_relationships {
                node_passes >= 2
            } else {
                resume.nodes.is_none()
            };
            let more_possible = if hidden_relationships {
                erased_records != 0
            } else {
                erased_records >= MaintenanceLimits::default().sweep_limit
            };
            if finished && !more_possible {
                return Ok(relocation_remaining);
            }
        }
    }

    fn legacy_erase_targets(&self, cutoff: u64) -> Result<Vec<ArtifactId>, NativeGraphError> {
        let identity = self.admit_native_read()?.bundle().base().store;
        let mut targets = Vec::new();
        for path in self
            .vfs
            .list(&self.directory)
            .map_err(|e| io(&self.directory, e))?
        {
            let Some(id) = super::recovery::artifact_name(&path) else {
                continue;
            };
            let bytes = self.vfs.read(&path).map_err(|e| io(&path, e))?;
            // Partial preparations are removed by the same reclaim proof.
            let Ok(frame) = artifact::decode(ContainerKind::Object, Some((identity, id)), &bytes)
            else {
                targets.push(id);
                continue;
            };
            if frame.identity().creation_serial > cutoff {
                continue;
            }
            for index in 0..frame.block_count() {
                let reference = frame
                    .reference(index)
                    .map_err(crate::property_graph::storage::tree::directory::TreeError::from)?;
                let carries_graph_data = match reference.kind {
                    BlockKind::CanonicalImage
                    | BlockKind::OperationProvenance
                    | BlockKind::OverflowKey
                    | BlockKind::PayloadChunk
                    | BlockKind::StoredText
                    | BlockKind::StoredVector => true,
                    BlockKind::TreePage => {
                        let page = frame.resolve_framed_block(reference).map_err(
                            crate::property_graph::storage::tree::directory::TreeError::from,
                        )?;
                        page.get(6..8) == Some(&(TreeKind::KeyFences as u16).to_le_bytes())
                    }
                    _ => false,
                };
                if carries_graph_data {
                    targets.push(id);
                    break;
                }
            }
        }
        targets.sort_unstable();
        Ok(targets)
    }

    fn drain_graph_for_erase(
        &self,
        targets: &mut Vec<ArtifactId>,
        mut relocation_remaining: bool,
        control: &QueryControl,
    ) -> Result<(), NativeGraphError> {
        while self.erase_reclaim_in_progress()? {
            self.graph_erase_step(control, Erasure::Reclaim)?;
        }
        if !targets.is_empty() {
            // Move all live references first. A proof against the old roots
            // would protect the same packs we are about to replace.
            while relocation_remaining {
                let report = self.graph_erase_step(control, Erasure::Relocate(targets))?;
                relocation_remaining = report.relocation_remaining;
                if relocation_remaining && report.relocated_bytes == 0 {
                    return Err(NativeGraphError::Invalid(
                        "graph erase could not relocate pack references",
                    ));
                }
            }

            // A pre-sweep pack may have been retained only by the old WAL.
            // Clear complete unregistered objects before creating a proof for
            // the remaining, inventory-registered targets.
            self.fold_graph_erase(control)?;
            let lifecycle = self
                .state
                .lock()
                .map_err(|_| StoreError::Synchronization { component: "state" })?;
            if *lifecycle != super::StoreState::Open {
                return Err(StoreError::Closing.into());
            }
            self.cleanup_erase_orphans()?;
        }
        loop {
            let mut index = 0;
            while let Some(&artifact) = targets.get(index) {
                let path = crate::property_graph::storage::allocation::artifact_path(
                    &self.directory,
                    artifact,
                );
                match self.vfs.open(&path) {
                    Ok(_) => index += 1,
                    Err(error) if error.kind() == ErrorKind::NotFound => {
                        targets.remove(index);
                    }
                    Err(error) => return Err(io(&path, error)),
                }
            }
            if targets.is_empty() {
                return Ok(());
            }
            self.graph_erase_step(control, Erasure::Reclaim)?;
            if !self.erase_reclaim_in_progress()? {
                return Err(NativeGraphError::Invalid(
                    "graph erase target has no reclaim proof",
                ));
            }
            while self.erase_reclaim_in_progress()? {
                self.graph_erase_step(control, Erasure::Reclaim)?;
            }
        }
    }
}
