//! Durable, synchronous erase of graph records after logical deletion.

use super::maintenance::{self, Erasure, MaintenanceLimits, NativeMaintenanceReport};
use super::write::io;
use super::{NativeGraphError, NativeGraphPublication, Store, StoreError};
use crate::lifecycle::durability::DurabilityPolicy;
use crate::lifecycle::{CancelToken, QueryControl};
use crate::property_graph::storage::artifact::{self, BlockKind, ContainerKind};
use crate::property_graph::storage::consolidation::SweepResume;
use crate::property_graph::storage::tree::TreeKind;
use crate::vfs::SyncKind;
use std::io::ErrorKind;
use std::path::Path;
use std::sync::atomic::Ordering;

const INTENT: &str = "graph-erase.ze";
const TEMP: &str = ".graph-erase.ze.tmp";
const MAGIC: &[u8; 8] = b"VDBERASE";

struct EraseGuard<'a>(&'a NativeGraphPublication);

impl Drop for EraseGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.0.state.lock() {
            state.erase_owner = None;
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
        let _exclusive = self.admit_graph_erase()?;
        let control = QueryControl::Cancel(CancelToken::new());
        let intent = self.graph_erase_intent()?;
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
        let cutoff = match intent {
            Some(cutoff) if cutoff != 0 => cutoff,
            intent => {
                if intent.is_none() {
                    self.write_graph_erase_intent(0)?;
                }
                self.erase_deleted_documents_locked().map_err(|error| {
                    StoreError::PurgeRecovery {
                        detail: error.to_string(),
                    }
                })?;
                self.checkpoint_native_graph_with_documents(&control, true)?;
                self.sweep_graph_for_erase(&control)?;
                let cutoff = self.native_graph.serial_fence()?.max(1);
                self.write_graph_erase_intent(cutoff)?;
                cutoff
            }
        };

        self.drain_graph_for_erase(cutoff, &control)?;
        self.checkpoint_native_graph_with_documents(&control, true)?;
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
        state.erase_pending = true;
        state.erase_owner = Some(std::thread::current().id());
        Ok(EraseGuard(&self.native_graph))
    }

    fn graph_erase_intent(&self) -> Result<Option<u64>, NativeGraphError> {
        let path = self.directory.join(INTENT);
        match self.vfs.read(&path) {
            Ok(bytes) => {
                let (magic, cutoff) = bytes
                    .split_at_checked(8)
                    .ok_or(NativeGraphError::Invalid("graph erase intent size"))?;
                let cutoff = cutoff
                    .try_into()
                    .map_err(|_| NativeGraphError::Invalid("graph erase intent size"))?;
                if magic != MAGIC {
                    return Err(NativeGraphError::Invalid("graph erase intent magic"));
                }
                Ok(Some(u64::from_le_bytes(cutoff)))
            }
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
            Err(error) => Err(io(&path, error)),
        }
    }

    fn write_graph_erase_intent(&self, cutoff: u64) -> Result<(), NativeGraphError> {
        let path = self.directory.join(INTENT);
        let temp = self.directory.join(TEMP);
        let mut bytes = [0; 16];
        bytes[..8].copy_from_slice(MAGIC);
        bytes[8..].copy_from_slice(&cutoff.to_le_bytes());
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

    fn graph_erase_step(
        &self,
        control: &QueryControl,
        erasure: Erasure<'_>,
    ) -> Result<NativeMaintenanceReport, NativeGraphError> {
        loop {
            let admission = self.admit_native_graph_maintenance()?;
            let result = maintenance::commit_step(
                self,
                &admission,
                control,
                MaintenanceLimits::default(),
                None,
                Some(erasure),
            );
            if !matches!(result, Err(NativeGraphError::StalePreparation)) {
                return result;
            }
        }
    }

    fn sweep_graph_for_erase(&self, control: &QueryControl) -> Result<(), NativeGraphError> {
        if self.admit_native_read()?.bundle().sequence() == 0 {
            return Ok(());
        }
        *self
            .native_graph
            .sweep_resume
            .lock()
            .map_err(|_| StoreError::Synchronization {
                component: "graph erase sweep",
            })? = SweepResume::default();
        let mut relationships_finished = false;
        let mut node_passes = 0;
        loop {
            let report = self.graph_erase_step(control, Erasure::Sweep)?;
            let Some(erased_fences) = report.erasure_sweep else {
                continue;
            };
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
            if node_passes >= 2 && erased_fences == 0 {
                return Ok(());
            }
        }
    }

    fn drain_graph_for_erase(
        &self,
        cutoff: u64,
        control: &QueryControl,
    ) -> Result<(), NativeGraphError> {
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

        let mut steps_without_unlink = 0;
        loop {
            let count = targets.len();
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
            if targets.is_empty() && !self.native_graph.has_pending_reclaim()? {
                return Ok(());
            }
            if count != targets.len() {
                steps_without_unlink = 0;
            } else {
                steps_without_unlink += 1;
                if steps_without_unlink > 64 {
                    return Err(NativeGraphError::Invalid(
                        "graph erase could not drain retained artifacts",
                    ));
                }
            }
            self.graph_erase_step(control, Erasure::Drain(&targets))?;
        }
    }
}
