//! Priority-aware byte-budgeted LRU caches for exact blocks and lossy weight views.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::Hash;
use std::sync::Arc;

use super::TensorBytes;
use crate::types::TensorClass;

#[inline]
pub(super) const fn class_cache_priority(tc: TensorClass) -> u8 {
    match tc {
        TensorClass::Master => 0,
        TensorClass::V => 1,
        TensorClass::Buffer => 2,
        TensorClass::M | TensorClass::Derived => 3,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CacheEvictionPolicy {
    Lru,
    PinSamePriority,
}

/// Priority-ordered, byte-budgeted cache enforcing `used_bytes <= max_bytes` (`US-09`).
///
/// Admission priority is strict (`0 = Master > 1 = V > 2 = Buffer > 3 = M`): inserting a
/// lower-priority item never evicts a higher-priority item.
/// Under `PinSamePriority` (used for `exact_prev_cache`), inserting a tensor never evicts
/// an already-pinned tensor of the same or higher priority, preventing 0% hit-rate thrashing
/// during sequential multi-tensor scans when `working_set > max_bytes`.
pub(super) struct PriorityByteLruCache<K, V> {
    max_bytes: usize,
    used_bytes: usize,
    seq: u64,
    policy: CacheEvictionPolicy,
    entries: HashMap<K, (u8, u64, usize, V)>,
    order: BTreeMap<(Reverse<u8>, u64), K>,
}

impl<K: Eq + Hash + Clone, V> PriorityByteLruCache<K, V> {
    pub(super) fn new(max_bytes: usize) -> Self {
        Self::with_policy(max_bytes, CacheEvictionPolicy::Lru)
    }

    pub(super) fn new_scan_resistant(max_bytes: usize) -> Self {
        Self::with_policy(max_bytes, CacheEvictionPolicy::PinSamePriority)
    }

    pub(super) fn with_policy(max_bytes: usize, policy: CacheEvictionPolicy) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            seq: 0,
            policy,
            entries: HashMap::new(),
            order: BTreeMap::new(),
        }
    }

    pub(super) fn get(&mut self, key: &K) -> Option<&V> {
        let new_seq = self.seq.wrapping_add(1);
        self.seq = new_seq;
        if let Some((prio, old_seq, _, _)) = self.entries.get_mut(key) {
            let p = *prio;
            self.order.remove(&(Reverse(p), *old_seq));
            *old_seq = new_seq;
            self.order.insert((Reverse(p), new_seq), key.clone());
            return self.entries.get(key).map(|(_, _, _, v)| v);
        }
        None
    }

    #[inline]
    fn can_evict(&self, existing_prio: u8, incoming_prio: u8) -> bool {
        match self.policy {
            CacheEvictionPolicy::Lru => existing_prio >= incoming_prio,
            CacheEvictionPolicy::PinSamePriority => existing_prio > incoming_prio,
        }
    }

    /// Returns `true` iff `insert_with_priority(key, priority, byte_size, ...)` would admit the item.
    #[must_use]
    pub(super) fn can_accept_with_priority(
        &self,
        key: &K,
        priority: u8,
        byte_size: usize,
    ) -> bool {
        if self.max_bytes == 0 || byte_size > self.max_bytes {
            return false;
        }
        let existing = self.entries.get(key).map_or(0, |&(_, _, b, _)| b);
        let effective_used = self.used_bytes.saturating_sub(existing);
        if effective_used.saturating_add(byte_size) <= self.max_bytes {
            return true;
        }
        let mut reclaimable = self.max_bytes.saturating_sub(effective_used);
        for (&(Reverse(eprio), _), k) in &self.order {
            if k == key {
                continue;
            }
            if !self.can_evict(eprio, priority) {
                break;
            }
            if let Some((_, _, ebytes, _)) = self.entries.get(k) {
                reclaimable = reclaimable.saturating_add(*ebytes);
                if reclaimable >= byte_size {
                    return true;
                }
            }
        }
        reclaimable >= byte_size
    }

    /// Evicts `key` if present, then inserts `(priority, value)` iff `byte_size <= max_bytes`
    /// and evicting entries permitted by `policy` can free enough budget.
    ///
    /// Returns `(inserted, evicted_count)` where `evicted_count` counts capacity-driven evictions
    /// (excluding overwriting the same key).
    pub(super) fn insert_with_priority(
        &mut self,
        key: K,
        priority: u8,
        byte_size: usize,
        value: V,
    ) -> (bool, u64) {
        self.remove(&key);
        if self.max_bytes == 0 || byte_size > self.max_bytes {
            return (false, 0);
        }
        let mut evicted_count = 0u64;
        if self.used_bytes.saturating_add(byte_size) > self.max_bytes {
            let mut reclaimable = self.max_bytes.saturating_sub(self.used_bytes);
            for (&(Reverse(eprio), _), k) in &self.order {
                if !self.can_evict(eprio, priority) {
                    break;
                }
                if let Some((_, _, ebytes, _)) = self.entries.get(k) {
                    reclaimable = reclaimable.saturating_add(*ebytes);
                    if reclaimable >= byte_size {
                        break;
                    }
                }
            }
            if reclaimable < byte_size {
                return (false, 0);
            }
            while self.used_bytes.saturating_add(byte_size) > self.max_bytes {
                let Some((&(Reverse(eprio), eseq), oldest_key)) = self.order.iter().next() else {
                    break;
                };
                if !self.can_evict(eprio, priority) {
                    break;
                }
                let k_owned = oldest_key.clone();
                self.order.remove(&(Reverse(eprio), eseq));
                if let Some((_, _, evicted_bytes, _)) = self.entries.remove(&k_owned) {
                    self.used_bytes = self.used_bytes.saturating_sub(evicted_bytes);
                    evicted_count = evicted_count.saturating_add(1);
                }
            }
        }
        let s = self.seq.wrapping_add(1);
        self.seq = s;
        self.used_bytes += byte_size;
        self.entries
            .insert(key.clone(), (priority, s, byte_size, value));
        self.order.insert((Reverse(priority), s), key);
        (true, evicted_count)
    }

    pub(super) fn insert(&mut self, key: K, byte_size: usize, value: V) {
        let _ = self.insert_with_priority(key, 0, byte_size, value);
    }

    pub(super) fn remove(&mut self, key: &K) {
        if let Some((prio, seq, bytes, _)) = self.entries.remove(key) {
            self.order.remove(&(Reverse(prio), seq));
            self.used_bytes = self.used_bytes.saturating_sub(bytes);
        }
    }

    pub(super) fn retain_keys(&mut self, keep: &HashSet<K>) {
        let stale: Vec<K> = self
            .entries
            .keys()
            .filter(|k| !keep.contains(*k))
            .cloned()
            .collect();
        for k in stale {
            self.remove(&k);
        }
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.used_bytes = 0;
    }

    #[must_use]
    pub(super) fn used_bytes(&self) -> usize {
        self.used_bytes
    }
}

#[derive(Clone)]
pub(super) struct ExactCacheItem {
    pub(super) step_id: u64,
    pub(super) chain_depth: u8,
    pub(super) raw_bytes: TensorBytes,
}

#[derive(Clone)]
pub(super) struct ViewCacheItem {
    pub(super) step_id: u64,
    pub(super) units_since_keyframe: u32,
    pub(super) w_hat: Arc<Vec<f32>>,
}

