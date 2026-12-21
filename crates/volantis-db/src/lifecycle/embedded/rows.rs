//! One pinned generation of an embedded namespace, read in place.
//!
//! A chunk query, a neighbour search and the embedding worker each visit
//! every live row. This module admits such a read once and lends the stored
//! bytes of each row from the pinned generation. The cost is linear in the
//! live rows, a row is copied only when the caller keeps it, and a concurrent
//! write cannot make the read stale.
use super::*;
use crate::segment::reader::{SegmentReader, StoredMetadataRows, StoredTextRows};
use std::ops::ControlFlow;

/// Storage position of one live row in a pinned generation.
#[derive(Clone, Copy, Debug)]
pub(super) struct RowLocator {
    /// Ordinal in the snapshot segments; `None` names the active segment.
    segment: Option<usize>,
    row: u32,
}

/// One live row lent from a pinned generation.
pub(super) struct RowRef<'a> {
    pub(super) locator: RowLocator,
    pub(super) version: DocumentVersion,
    pub(super) timestamp: i64,
    /// Stored source text; `None` when the row has none.
    pub(super) text: Option<&'a str>,
    /// Complete stored metadata envelope; empty when the row has none.
    pub(super) metadata: &'a [u8],
}

fn geometry(detail: String) -> StoreError {
    StoreError::Segment(crate::segment::SegmentError::Geometry(detail))
}

/// Row regions of one sealed segment, validated once per reader.
struct SealedRows<'a> {
    segment: &'a SegmentReader,
    columns: Arc<crate::meta::ColumnStore>,
    text: Option<StoredTextRows<'a>>,
    metadata: Option<StoredMetadataRows<'a>>,
}

impl<'a> SealedRows<'a> {
    fn open(segment: &'a SegmentReader) -> Result<Self, StoreError> {
        Ok(Self {
            segment,
            columns: segment.query_columns()?,
            text: segment.query_stored_text().map_err(StoreError::Segment)?,
            metadata: segment
                .query_stored_metadata()
                .map_err(StoreError::Segment)?,
        })
    }

    fn row(&self, ordinal: usize, row: u32) -> Result<RowRef<'a>, StoreError> {
        let index = row as usize;
        let version = self
            .segment
            .document_version(index)
            .map_err(StoreError::Segment)?
            .ok_or_else(|| geometry(format!("sealed document row {row} has no identity")))?;
        let timestamp = self
            .columns
            .timestamp(row)
            .ok_or_else(|| geometry(format!("sealed document row {row} has no timestamp")))?;
        let text = match self.text {
            Some(rows) => rows
                .row(index)
                .ok_or_else(|| geometry(format!("stored-text row {row} is invalid")))?,
            None => None,
        };
        let metadata = match self.metadata {
            Some(rows) => rows
                .row(index)
                .ok_or_else(|| geometry(format!("stored-metadata row {row} is invalid")))?,
            None => &[],
        };
        Ok(RowRef {
            locator: RowLocator {
                segment: Some(ordinal),
                row,
            },
            version,
            timestamp,
            text,
            metadata,
        })
    }
}

fn active_row(active: &crate::ingest::ActiveSegment, row: u32) -> Result<RowRef<'_>, StoreError> {
    let index = row as usize;
    Ok(RowRef {
        locator: RowLocator { segment: None, row },
        version: active
            .document(index)
            .ok_or(StoreError::ActiveRowOverflow)?,
        timestamp: active
            .timestamps()
            .get(index)
            .copied()
            .ok_or(StoreError::ActiveRowOverflow)?,
        text: active.text(index)?,
        metadata: active.metadata(index).unwrap_or_default(),
    })
}

/// One admitted read of a single generation, held for a whole embedded call.
pub(super) struct PinnedRows<'s> {
    store: &'s Store,
    admitted: AdmittedDocumentRead<'s>,
    lease: SnapshotLease,
    control: QueryControl,
}

impl Store {
    /// Admits one read of the current generation. Every row that the result
    /// lends comes from this generation.
    pub(super) fn pin_rows(&self, control: &QueryControl) -> Result<PinnedRows<'_>, QueryError> {
        let control = control.clone().with_clock(Arc::clone(&self.clock));
        control.checkpoint()?;
        let admitted = self.admit_document_read().map_err(QueryError::Store)?;
        let lease = SnapshotLease::new_at(Arc::clone(&admitted.snapshot), admitted.generation);
        Ok(PinnedRows {
            store: self,
            admitted,
            lease,
            control,
        })
    }
}

impl PinnedRows<'_> {
    /// Generation of every row this read lends.
    pub(super) const fn generation(&self) -> u64 {
        self.admitted.generation
    }

    /// Copies the given documents from the pinned generation.
    pub(super) fn documents(
        &self,
        ids: &[crate::ingest::DocId],
        fields: DocumentFields,
    ) -> Result<Vec<Option<StoredDocument>>, StoreError> {
        Store::read_document_ids(&self.admitted, ids, fields)
    }

    /// Visits each live row that `filter` admits, in storage order: the
    /// sealed segments in snapshot order, then the active segment, with
    /// ascending rows in each. `visit` stops the walk with `Break`.
    pub(super) fn for_each(
        &self,
        filter: Option<&QueryFilter>,
        mut visit: impl FnMut(&RowRef<'_>) -> Result<ControlFlow<()>, QueryError>,
    ) -> Result<(), QueryError> {
        let predicate = filter.and_then(|filter| filter.predicate.as_ref());
        if let Some(predicate) = predicate {
            crate::planner::validate_predicate(predicate, &self.store.schema).map_err(|error| {
                QueryError::Store(StoreError::InvalidScan {
                    detail: error.to_string(),
                })
            })?;
        }
        let eligible = filter.and_then(|filter| filter.eligible_ids.as_ref());
        let admits = |row: &RowRef<'_>| {
            eligible.is_none_or(|ids| ids.numeric.binary_search(&row.version.doc_id()).is_ok())
        };
        let mut work = 0_usize;
        for (ordinal, segment) in self.admitted.snapshot.segments().iter().enumerate() {
            let rows = sealed_scan_rows(segment, predicate)?;
            if rows.cardinality() == 0 {
                continue;
            }
            let sealed = SealedRows::open(segment).map_err(QueryError::Store)?;
            for row in rows.iter() {
                scan_control_checkpoint(&self.control, &self.lease, &mut work)?;
                let row = sealed.row(ordinal, row).map_err(QueryError::Store)?;
                if admits(&row) && visit(&row)?.is_break() {
                    return Ok(());
                }
            }
        }
        let active = &self.admitted.active;
        for row in active_scan_rows(active, &self.store.schema, predicate)?.iter() {
            scan_control_checkpoint(&self.control, &self.lease, &mut work)?;
            let row = active_row(active, row).map_err(QueryError::Store)?;
            if admits(&row) && visit(&row)?.is_break() {
                return Ok(());
            }
        }
        Ok(())
    }

    fn sealed(&self, ordinal: usize) -> Result<&SegmentReader, StoreError> {
        self.admitted
            .snapshot
            .segments()
            .get(ordinal)
            .ok_or_else(|| {
                geometry(format!(
                    "pinned read names absent segment ordinal {ordinal}"
                ))
            })
    }

    /// Lends one visited row again, for a caller that keeps it.
    pub(super) fn row(&self, locator: RowLocator) -> Result<RowRef<'_>, StoreError> {
        match locator.segment {
            Some(ordinal) => SealedRows::open(self.sealed(ordinal)?)?.row(ordinal, locator.row),
            None => active_row(&self.admitted.active, locator.row),
        }
    }

    /// Copies the non-null typed attributes of one visited row.
    pub(super) fn attributes(
        &self,
        locator: RowLocator,
    ) -> Result<Vec<(ColumnId, PredicateValue)>, StoreError> {
        match locator.segment {
            Some(ordinal) => {
                let columns = self.sealed(ordinal)?.query_columns()?;
                materialize_sealed_attributes(&columns, locator.row)
            }
            None => self.admitted.active.column_values(locator.row as usize),
        }
    }
}
