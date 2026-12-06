use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use chronosdb_core::{available_ram_per_rank_bytes, total_ram_per_rank_bytes};

#[cfg(target_os = "linux")]
const LINUX_MMAP_POOL_THRESHOLD_BYTES: usize = 2 * 1024 * 1024;
#[cfg(target_os = "linux")]
const HUGEPAGE_ALIGN_BYTES: usize = 2 * 1024 * 1024;
const PRESSURE_PROBE_TTL: Duration = Duration::from_millis(10);

#[derive(Debug, Clone, Copy)]
pub struct StagingPoolConfig {
    pub max_bytes: usize,
    pub pressure_relief: bool,
    pub min_avail_bytes: u64,
    pub min_avail_pct: u8,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct StagingPoolStats {
    pub max_bytes: usize,
    pub allocated_bytes: usize,
    pub idle_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub recycled: u64,
    pub shed: u64,
}

enum StagingBlock {
    Vec(Vec<u8>),
    #[cfg(target_os = "linux")]
    Mmap {
        raw_ptr: *mut u8,
        raw_len: usize,
        aligned_ptr: *mut u8,
        aligned_cap: usize,
    },
}

// SAFETY: Each `StagingBlock` uniquely owns its heap buffer or private anonymous `mmap` region
// until shared read-only via `Arc<dyn AsRef<[u8]> + Send + Sync>`.
unsafe impl Send for StagingBlock {}
// SAFETY: Shared references only expose immutable byte slices after initialization completes.
unsafe impl Sync for StagingBlock {}

impl Drop for StagingBlock {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if let Self::Mmap {
            raw_ptr, raw_len, ..
        } = *self
        {
            // SAFETY: `raw_ptr` and `raw_len` came from a successful `libc::mmap` call of `raw_len` bytes.
            unsafe {
                let _ = libc::munmap(raw_ptr.cast::<libc::c_void>(), raw_len);
            }
        }
    }
}

impl StagingBlock {
    fn allocate(min_bytes: usize) -> Self {
        #[cfg(target_os = "linux")]
        if min_bytes >= LINUX_MMAP_POOL_THRESHOLD_BYTES {
            if let Some(block) = Self::try_alloc_linux_hugepage(min_bytes) {
                return block;
            }
        }
        Self::Vec(Vec::with_capacity(min_bytes))
    }

    #[cfg(target_os = "linux")]
    fn try_alloc_linux_hugepage(min_bytes: usize) -> Option<Self> {
        let align_mask = HUGEPAGE_ALIGN_BYTES - 1;
        let aligned_cap = min_bytes.checked_add(align_mask)? & !align_mask;
        let raw_len = aligned_cap.checked_add(HUGEPAGE_ALIGN_BYTES)?;
        // SAFETY: Anonymous private read/write mapping with no fd.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                raw_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return None;
        }
        let raw_addr = raw as usize;
        let Some(aligned_unmasked) = raw_addr.checked_add(align_mask) else {
            // SAFETY: Undo mapping on overflow.
            unsafe {
                let _ = libc::munmap(raw, raw_len);
            }
            return None;
        };
        let aligned_addr = aligned_unmasked & !align_mask;
        let aligned_ptr = aligned_addr as *mut u8;
        // SAFETY: `[aligned_ptr, aligned_ptr + aligned_cap)` is 2 MiB aligned and strictly inside `[raw, raw + raw_len)`.
        unsafe {
            let _ = libc::madvise(
                aligned_ptr.cast::<libc::c_void>(),
                aligned_cap,
                libc::MADV_HUGEPAGE,
            );
        }
        Some(Self::Mmap {
            raw_ptr: raw.cast::<u8>(),
            raw_len,
            aligned_ptr,
            aligned_cap,
        })
    }

    fn cap(&self) -> usize {
        match self {
            Self::Vec(v) => v.capacity(),
            #[cfg(target_os = "linux")]
            Self::Mmap { aligned_cap, .. } => *aligned_cap,
        }
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        match self {
            Self::Vec(v) => v.as_mut_ptr(),
            #[cfg(target_os = "linux")]
            Self::Mmap { aligned_ptr, .. } => *aligned_ptr,
        }
    }

    fn as_slice(&self, len: usize) -> &[u8] {
        debug_assert!(len <= self.cap());
        match self {
            Self::Vec(v) => {
                // SAFETY: `PooledSlot` initializes `0..len` before exposing `&[u8]`.
                unsafe { std::slice::from_raw_parts(v.as_ptr(), len) }
            }
            #[cfg(target_os = "linux")]
            Self::Mmap { aligned_ptr, .. } => {
                // SAFETY: `PooledSlot` initializes `0..len` within `[aligned_ptr, aligned_ptr + aligned_cap)`.
                unsafe { std::slice::from_raw_parts(*aligned_ptr, len) }
            }
        }
    }
}

struct PoolState {
    freelist: BTreeMap<usize, Vec<StagingBlock>>,
    allocated_bytes: usize,
    idle_bytes: usize,
    closed: bool,
    last_pressure_probe: Option<(Instant, bool)>,
}

pub struct StagingPoolInner {
    cfg: StagingPoolConfig,
    state: Mutex<PoolState>,
    hits: AtomicU64,
    misses: AtomicU64,
    recycled: AtomicU64,
    shed: AtomicU64,
}

impl StagingPoolInner {
    fn is_under_memory_pressure(&self, state: &mut PoolState) -> bool {
        if !self.cfg.pressure_relief {
            return false;
        }
        if let Some((probed_at, cached)) = state.last_pressure_probe {
            if probed_at.elapsed() < PRESSURE_PROBE_TTL {
                return cached;
            }
        }
        let avail_opt = available_ram_per_rank_bytes();
        let total_opt = total_ram_per_rank_bytes();
        let under = match avail_opt {
            Some(avail) => {
                let below_floor = avail < self.cfg.min_avail_bytes;
                let below_pct = self.cfg.min_avail_pct > 0
                    && total_opt.is_some_and(|total| {
                        total > 0
                            && avail.saturating_mul(100)
                                < total.saturating_mul(u64::from(self.cfg.min_avail_pct))
                    });
                below_floor || below_pct
            }
            None => false,
        };
        state.last_pressure_probe = Some((Instant::now(), under));
        under
    }

    fn evict_idle_for_budget(state: &mut PoolState, max_bytes: usize, needed: usize) {
        while state.allocated_bytes.saturating_add(needed) > max_bytes {
            let Some(&largest_cap) = state.freelist.keys().next_back() else {
                break;
            };
            let remove_key = if let Some(bucket) = state.freelist.get_mut(&largest_cap) {
                if let Some(block) = bucket.pop() {
                    let cap = block.cap();
                    state.allocated_bytes = state.allocated_bytes.saturating_sub(cap);
                    state.idle_bytes = state.idle_bytes.saturating_sub(cap);
                    drop(block);
                }
                bucket.is_empty()
            } else {
                false
            };
            if remove_key {
                state.freelist.remove(&largest_cap);
            }
        }
    }
}

/// Reusable pre-faulted async snapshot staging pool (`C4`) with per-rank memory-pressure relief.
#[derive(Clone)]
pub struct StagingPool {
    inner: Arc<StagingPoolInner>,
}

impl StagingPool {
    #[must_use]
    pub fn new(cfg: StagingPoolConfig) -> Self {
        Self {
            inner: Arc::new(StagingPoolInner {
                cfg,
                state: Mutex::new(PoolState {
                    freelist: BTreeMap::new(),
                    allocated_bytes: 0,
                    idle_bytes: 0,
                    closed: false,
                    last_pressure_probe: None,
                }),
                hits: AtomicU64::new(0),
                misses: AtomicU64::new(0),
                recycled: AtomicU64::new(0),
                shed: AtomicU64::new(0),
            }),
        }
    }

    #[must_use]
    pub fn acquire(&self, len: usize) -> Option<PooledSlot> {
        if len == 0 || self.inner.cfg.max_bytes == 0 || len > self.inner.cfg.max_bytes {
            self.inner.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let max_acceptable = len.saturating_mul(2).max(len.saturating_add(4096));
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.closed {
            self.inner.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }

        let matched_cap = st
            .freelist
            .range(len..=max_acceptable)
            .find(|(_, vec)| !vec.is_empty())
            .map(|(&k, _)| k);

        if let Some(cap) = matched_cap {
            let mut empty_bucket = false;
            let block = st.freelist.get_mut(&cap).and_then(|bucket| {
                let b = bucket.pop();
                empty_bucket = bucket.is_empty();
                b
            });
            if empty_bucket {
                st.freelist.remove(&cap);
            }
            if let Some(block) = block {
                st.idle_bytes = st.idle_bytes.saturating_sub(block.cap());
                self.inner.hits.fetch_add(1, Ordering::Relaxed);
                return Some(PooledSlot {
                    block: Some(block),
                    len,
                    pool: Arc::downgrade(&self.inner),
                });
            }
        }

        StagingPoolInner::evict_idle_for_budget(&mut st, self.inner.cfg.max_bytes, len);
        if st.allocated_bytes.saturating_add(len) > self.inner.cfg.max_bytes {
            self.inner.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }

        let block = StagingBlock::allocate(len);
        let cap = block.cap();
        if st.allocated_bytes.saturating_add(cap) > self.inner.cfg.max_bytes {
            drop(block);
            self.inner.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        st.allocated_bytes = st.allocated_bytes.saturating_add(cap);
        self.inner.misses.fetch_add(1, Ordering::Relaxed);
        Some(PooledSlot {
            block: Some(block),
            len,
            pool: Arc::downgrade(&self.inner),
        })
    }

    pub fn close_and_clear(&self) {
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.closed = true;
        let drained = std::mem::take(&mut st.freelist);
        for (_, blocks) in drained {
            for b in blocks {
                let cap = b.cap();
                st.allocated_bytes = st.allocated_bytes.saturating_sub(cap);
                st.idle_bytes = st.idle_bytes.saturating_sub(cap);
                drop(b);
            }
        }
    }

    #[must_use]
    pub fn stats(&self) -> StagingPoolStats {
        let st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        StagingPoolStats {
            max_bytes: self.inner.cfg.max_bytes,
            allocated_bytes: st.allocated_bytes,
            idle_bytes: st.idle_bytes,
            hits: self.inner.hits.load(Ordering::Relaxed),
            misses: self.inner.misses.load(Ordering::Relaxed),
            recycled: self.inner.recycled.load(Ordering::Relaxed),
            shed: self.inner.shed.load(Ordering::Relaxed),
        }
    }
}

/// Pooled staging buffer returned to `StagingPool` (or shed under memory pressure) on `Drop`.
pub struct PooledSlot {
    block: Option<StagingBlock>,
    len: usize,
    pool: Weak<StagingPoolInner>,
}

impl PooledSlot {
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.block
            .as_mut()
            .map_or(std::ptr::NonNull::<u8>::dangling().as_ptr(), StagingBlock::as_mut_ptr)
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl AsRef<[u8]> for PooledSlot {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        match &self.block {
            Some(b) => b.as_slice(self.len),
            None => &[],
        }
    }
}

impl Drop for PooledSlot {
    fn drop(&mut self) {
        let Some(block) = self.block.take() else {
            return;
        };
        let cap = block.cap();
        let Some(pool) = self.pool.upgrade() else {
            drop(block);
            return;
        };
        let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.closed {
            st.allocated_bytes = st.allocated_bytes.saturating_sub(cap);
            drop(block);
            return;
        }
        if pool.is_under_memory_pressure(&mut st) {
            st.allocated_bytes = st.allocated_bytes.saturating_sub(cap);
            pool.shed.fetch_add(1, Ordering::Relaxed);
            drop(block);
            return;
        }
        st.idle_bytes = st.idle_bytes.saturating_add(cap);
        st.freelist.entry(cap).or_default().push(block);
        pool.recycled.fetch_add(1, Ordering::Relaxed);
    }
}
