//! Lock-free `AtomicU64` operational counters for [`super::SeriesStore`].

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Immutable point-in-time snapshot of [`super::SeriesStore`] operational counters (`store.metrics()`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StoreMetrics {
    pub steps_ingested: u64,
    pub raw_bytes_ingested: u64,
    pub disk_bytes_written: u64,
    pub ingest_time_ns: u64,
    pub async_wait_time_ns: u64,
    pub flushes: u64,
    pub flush_time_ns: u64,
    pub blocks_keyframe: u64,
    pub blocks_sub_prev: u64,
    pub blocks_sub_keyframe: u64,
    pub blocks_derived_rne: u64,
    pub exact_cache_hits: u64,
    pub exact_cache_misses: u64,
    pub exact_cache_evictions: u64,
    pub exact_cache_used_bytes: u64,
    pub view_cache_used_bytes: u64,
    pub steps_read: u64,
    pub blocks_decoded: u64,
    pub slices_read: u64,
}

#[derive(Default)]
pub(super) struct AtomicMetrics {
    steps_ingested: AtomicU64,
    raw_bytes_ingested: AtomicU64,
    disk_bytes_written: AtomicU64,
    ingest_time_ns: AtomicU64,
    async_wait_time_ns: AtomicU64,
    flushes: AtomicU64,
    flush_time_ns: AtomicU64,
    blocks_keyframe: AtomicU64,
    blocks_sub_prev: AtomicU64,
    blocks_sub_keyframe: AtomicU64,
    blocks_derived_rne: AtomicU64,
    exact_cache_hits: AtomicU64,
    exact_cache_misses: AtomicU64,
    exact_cache_evictions: AtomicU64,
    exact_cache_used_bytes: AtomicU64,
    view_cache_used_bytes: AtomicU64,
    steps_read: AtomicU64,
    blocks_decoded: AtomicU64,
    slices_read: AtomicU64,
}

#[inline]
pub(super) fn elapsed_ns(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

impl AtomicMetrics {
    #[must_use]
    pub(super) fn snapshot(&self) -> StoreMetrics {
        StoreMetrics {
            steps_ingested: self.steps_ingested.load(Ordering::Relaxed),
            raw_bytes_ingested: self.raw_bytes_ingested.load(Ordering::Relaxed),
            disk_bytes_written: self.disk_bytes_written.load(Ordering::Relaxed),
            ingest_time_ns: self.ingest_time_ns.load(Ordering::Relaxed),
            async_wait_time_ns: self.async_wait_time_ns.load(Ordering::Relaxed),
            flushes: self.flushes.load(Ordering::Relaxed),
            flush_time_ns: self.flush_time_ns.load(Ordering::Relaxed),
            blocks_keyframe: self.blocks_keyframe.load(Ordering::Relaxed),
            blocks_sub_prev: self.blocks_sub_prev.load(Ordering::Relaxed),
            blocks_sub_keyframe: self.blocks_sub_keyframe.load(Ordering::Relaxed),
            blocks_derived_rne: self.blocks_derived_rne.load(Ordering::Relaxed),
            exact_cache_hits: self.exact_cache_hits.load(Ordering::Relaxed),
            exact_cache_misses: self.exact_cache_misses.load(Ordering::Relaxed),
            exact_cache_evictions: self.exact_cache_evictions.load(Ordering::Relaxed),
            exact_cache_used_bytes: self.exact_cache_used_bytes.load(Ordering::Relaxed),
            view_cache_used_bytes: self.view_cache_used_bytes.load(Ordering::Relaxed),
            steps_read: self.steps_read.load(Ordering::Relaxed),
            blocks_decoded: self.blocks_decoded.load(Ordering::Relaxed),
            slices_read: self.slices_read.load(Ordering::Relaxed),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn record_ingest(
        &self,
        raw_bytes: u64,
        disk_bytes: u64,
        elapsed_ns: u64,
        keyframe: u64,
        sub_prev: u64,
        sub_keyframe: u64,
        derived_rne: u64,
    ) {
        self.steps_ingested.fetch_add(1, Ordering::Relaxed);
        self.raw_bytes_ingested.fetch_add(raw_bytes, Ordering::Relaxed);
        self.disk_bytes_written.fetch_add(disk_bytes, Ordering::Relaxed);
        self.ingest_time_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
        if keyframe > 0 {
            self.blocks_keyframe.fetch_add(keyframe, Ordering::Relaxed);
        }
        if sub_prev > 0 {
            self.blocks_sub_prev.fetch_add(sub_prev, Ordering::Relaxed);
        }
        if sub_keyframe > 0 {
            self.blocks_sub_keyframe.fetch_add(sub_keyframe, Ordering::Relaxed);
        }
        if derived_rne > 0 {
            self.blocks_derived_rne.fetch_add(derived_rne, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(super) fn record_flush(&self, elapsed_ns: u64) {
        self.flushes.fetch_add(1, Ordering::Relaxed);
        self.flush_time_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn add_async_wait_ns(&self, ns: u64) {
        self.async_wait_time_ns.fetch_add(ns, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn add_exact_cache_hits(&self, n: u64) {
        if n > 0 {
            self.exact_cache_hits.fetch_add(n, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(super) fn add_exact_cache_misses(&self, n: u64) {
        if n > 0 {
            self.exact_cache_misses.fetch_add(n, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(super) fn add_exact_cache_evictions(&self, n: u64) {
        if n > 0 {
            self.exact_cache_evictions.fetch_add(n, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(super) fn set_cache_used_bytes(&self, exact_bytes: u64, view_bytes: u64) {
        self.exact_cache_used_bytes.store(exact_bytes, Ordering::Relaxed);
        self.view_cache_used_bytes.store(view_bytes, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn inc_steps_read(&self) {
        self.steps_read.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn add_blocks_decoded(&self, n: u64) {
        if n > 0 {
            self.blocks_decoded.fetch_add(n, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(super) fn inc_slices_read(&self) {
        self.slices_read.fetch_add(1, Ordering::Relaxed);
    }
}
