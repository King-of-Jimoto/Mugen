#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::collections::HashMap;

use crate::error::{MugenError, Result};
use crate::manifest::PageEntry;
use crate::types::{PageId, TierState, DISK_PAGE_ALIGN};

const RECENCY_DECAY_PER_TICK: f32 = 0.1;

#[derive(Debug, Clone, PartialEq)]
pub struct TierPageMeta {
    pub page_id: PageId,
    pub tier: TierState,
    pub slot_idx: Option<u64>,
    pub last_access_tick: u64,
    pub importance_score: f32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllocationOutcome {
    pub slot_idx: u64,
    pub byte_offset: u64,
    pub demoted_page_ids: Vec<PageId>,
    pub reused_freelist_slot: bool,
}

#[derive(Debug, Clone)]
pub struct WarmColdTierManager {
    max_warm_bytes: u64,
    aligned_page_bytes: u64,
    max_warm_slots: u64,
    high_water_slots: u64,
    freelist: Vec<u64>,
    pages: HashMap<PageId, TierPageMeta>,
    warm_count: usize,
    cold_count: usize,
    latest_tick: u64,
}

impl WarmColdTierManager {
    pub fn from_restored_entries(
        max_warm_bytes: u64,
        aligned_page_bytes: u64,
        entries: &[&PageEntry],
    ) -> Result<Self> {
        let mut mgr = Self::new(max_warm_bytes, aligned_page_bytes)?;
        let mut occupied = std::collections::HashSet::new();
        let mut max_slot_plus_one = 0u64;

        for (tick_idx, entry) in entries.iter().enumerate() {
            let tick = (tick_idx as u64) + 1;
            mgr.latest_tick = mgr.latest_tick.max(tick);
            match entry.tier {
                TierState::WarmKv => {
                    if entry.kvpage_offset < DISK_PAGE_ALIGN
                        || (entry.kvpage_offset - DISK_PAGE_ALIGN) % aligned_page_bytes != 0
                    {
                        return Err(MugenError::CorruptRecord(format!(
                            "misaligned WarmKv offset {} on page_id={}",
                            entry.kvpage_offset, entry.page_id
                        )));
                    }
                    let slot_idx = (entry.kvpage_offset - DISK_PAGE_ALIGN) / aligned_page_bytes;
                    if !occupied.insert(slot_idx) {
                        return Err(MugenError::CorruptRecord(format!(
                            "duplicate WarmKv slot {slot_idx}"
                        )));
                    }
                    max_slot_plus_one = max_slot_plus_one.max(slot_idx + 1);
                    mgr.pages.insert(
                        entry.page_id,
                        TierPageMeta {
                            page_id: entry.page_id,
                            tier: TierState::WarmKv,
                            slot_idx: Some(slot_idx),
                            last_access_tick: tick,
                            importance_score: 1.0,
                        },
                    );
                    mgr.warm_count += 1;
                }
                TierState::ColdTok => {
                    mgr.pages.insert(
                        entry.page_id,
                        TierPageMeta {
                            page_id: entry.page_id,
                            tier: TierState::ColdTok,
                            slot_idx: None,
                            last_access_tick: tick,
                            importance_score: 1.0,
                        },
                    );
                    mgr.cold_count += 1;
                }
                TierState::Resident => {
                    return Err(MugenError::CorruptRecord(format!(
                        "on-disk manifest cannot contain Resident tier for page_id={}",
                        entry.page_id
                    )));
                }
            }
        }

        mgr.high_water_slots = max_slot_plus_one;
        for slot in 0..max_slot_plus_one {
            if !occupied.contains(&slot) {
                mgr.push_free_slot(slot);
            }
        }
        mgr.trim_high_water_slots();
        Ok(mgr)
    }

    pub fn new(max_warm_bytes: u64, aligned_page_bytes: u64) -> Result<Self> {
        if aligned_page_bytes < DISK_PAGE_ALIGN || aligned_page_bytes % DISK_PAGE_ALIGN != 0 {
            return Err(MugenError::InvalidConfig(format!(
                "aligned_page_bytes ({aligned_page_bytes}) must be a multiple of {DISK_PAGE_ALIGN}"
            )));
        }
        let max_warm_slots = Self::compute_max_warm_slots(max_warm_bytes, aligned_page_bytes);
        Ok(Self {
            max_warm_bytes,
            aligned_page_bytes,
            max_warm_slots,
            high_water_slots: 0,
            freelist: Vec::new(),
            pages: HashMap::new(),
            warm_count: 0,
            cold_count: 0,
            latest_tick: 0,
        })
    }

    #[inline]
    fn compute_max_warm_slots(max_warm_bytes: u64, aligned_page_bytes: u64) -> u64 {
        (max_warm_bytes.saturating_sub(DISK_PAGE_ALIGN) / aligned_page_bytes).max(1)
    }

    #[inline]
    fn sanitize_score(score: f32) -> f32 {
        if score.is_finite() {
            score.max(0.0)
        } else {
            0.0
        }
    }

    fn slot_byte_offset(&self, slot_idx: u64) -> Result<u64> {
        slot_idx
            .checked_mul(self.aligned_page_bytes)
            .and_then(|b| DISK_PAGE_ALIGN.checked_add(b))
            .ok_or_else(|| MugenError::OutOfCapacity("slot byte offset overflowed u64".to_string()))
    }

    #[inline]
    fn page_utility(meta: &TierPageMeta, reference_tick: u64) -> f32 {
        let age = reference_tick.saturating_sub(meta.last_access_tick) as f32;
        (Self::sanitize_score(meta.importance_score) + 1.0) / (1.0 + age * RECENCY_DECAY_PER_TICK)
    }

    fn compare_eviction_priority(
        a: &TierPageMeta,
        b: &TierPageMeta,
        reference_tick: u64,
    ) -> Ordering {
        let util_a = Self::page_utility(a, reference_tick);
        let util_b = Self::page_utility(b, reference_tick);
        util_a
            .total_cmp(&util_b)
            .then_with(|| a.last_access_tick.cmp(&b.last_access_tick))
            .then_with(|| {
                a.slot_idx
                    .unwrap_or(u64::MAX)
                    .cmp(&b.slot_idx.unwrap_or(u64::MAX))
            })
    }

    fn push_free_slot(&mut self, slot_idx: u64) {
        if !self.freelist.contains(&slot_idx) {
            self.freelist.push(slot_idx);
            self.freelist.sort_unstable_by(|a, b| b.cmp(a));
        }
    }

    fn trim_high_water_slots(&mut self) {
        while self.high_water_slots > 0 {
            let tail_slot = self.high_water_slots - 1;
            if let Some(pos) = self.freelist.iter().position(|&s| s == tail_slot) {
                self.freelist.remove(pos);
                self.high_water_slots -= 1;
            } else {
                break;
            }
        }
    }

    fn select_victim_page_id(&self, reference_tick: u64) -> Option<PageId> {
        self.pages
            .values()
            .filter(|meta| meta.tier == TierState::WarmKv && meta.slot_idx.is_some())
            .min_by(|a, b| Self::compare_eviction_priority(a, b, reference_tick))
            .map(|meta| meta.page_id)
    }

    fn demote_page(&mut self, page_id: PageId) -> Option<u64> {
        let meta = self.pages.get_mut(&page_id)?;
        if meta.tier != TierState::WarmKv {
            return None;
        }
        let freed_slot = meta.slot_idx.take();
        meta.tier = TierState::ColdTok;
        self.warm_count = self.warm_count.saturating_sub(1);
        self.cold_count += 1;
        freed_slot
    }

    pub fn allocate_warm_slot(
        &mut self,
        page_id: PageId,
        importance_score: f32,
        tick: u64,
    ) -> Result<AllocationOutcome> {
        self.latest_tick = self.latest_tick.max(tick);
        let clean_score = Self::sanitize_score(importance_score);

        if let Some(existing) = self.pages.get_mut(&page_id) {
            if existing.tier == TierState::WarmKv {
                if let Some(slot_idx) = existing.slot_idx {
                    existing.importance_score = clean_score;
                    existing.last_access_tick = existing.last_access_tick.max(tick);
                    let byte_offset = self.slot_byte_offset(slot_idx)?;
                    return Ok(AllocationOutcome {
                        slot_idx,
                        byte_offset,
                        demoted_page_ids: Vec::new(),
                        reused_freelist_slot: false,
                    });
                }
            }
        }

        let mut demoted_page_ids = Vec::new();
        // Enforce active warm_count quota BEFORE popping from freelist (Falsification F04b):
        // after `compact_to_quota`, `freelist` may hold freed low-index slots even when
        // `warm_count == max_warm_slots`, so we must demote a victim first to stay <= quota!
        while (self.warm_count as u64) >= self.max_warm_slots {
            let victim_id = self
                .select_victim_page_id(self.latest_tick)
                .ok_or_else(|| {
                    MugenError::InvalidConfig(
                        "no warm page available for demotion at capacity".to_string(),
                    )
                })?;
            let recycled_slot = self.demote_page(victim_id).ok_or_else(|| {
                MugenError::InvalidConfig("failed to demote selected victim page".to_string())
            })?;
            self.push_free_slot(recycled_slot);
            self.trim_high_water_slots();
            demoted_page_ids.push(victim_id);
        }

        let (slot_idx, reused_freelist_slot) = if let Some(free_slot) = self.freelist.pop() {
            (free_slot, true)
        } else {
            let new_slot = self.high_water_slots;
            self.high_water_slots += 1;
            (new_slot, !demoted_page_ids.is_empty())
        };

        let byte_offset = self.slot_byte_offset(slot_idx)?;

        if let Some(existing) = self.pages.get_mut(&page_id) {
            if existing.tier == TierState::ColdTok {
                self.cold_count = self.cold_count.saturating_sub(1);
            } else if existing.tier == TierState::WarmKv {
                self.warm_count = self.warm_count.saturating_sub(1);
            }
            existing.tier = TierState::WarmKv;
            existing.slot_idx = Some(slot_idx);
            existing.last_access_tick = tick;
            existing.importance_score = clean_score;
        } else {
            self.pages.insert(
                page_id,
                TierPageMeta {
                    page_id,
                    tier: TierState::WarmKv,
                    slot_idx: Some(slot_idx),
                    last_access_tick: tick,
                    importance_score: clean_score,
                },
            );
        }
        self.warm_count += 1;

        Ok(AllocationOutcome {
            slot_idx,
            byte_offset,
            demoted_page_ids,
            reused_freelist_slot,
        })
    }

    pub fn touch(&mut self, page_id: PageId, tick: u64, score_boost: f32) -> Result<()> {
        let meta = self
            .pages
            .get_mut(&page_id)
            .ok_or(MugenError::PageNotFound(page_id))?;

        self.latest_tick = self.latest_tick.max(tick);
        meta.last_access_tick = meta.last_access_tick.max(tick);
        let boost = Self::sanitize_score(score_boost);
        meta.importance_score = Self::sanitize_score(meta.importance_score + boost);
        Ok(())
    }

    pub fn compact_to_quota(&mut self, new_max_warm_bytes: u64) -> Result<Vec<PageId>> {
        let new_max_warm_slots =
            Self::compute_max_warm_slots(new_max_warm_bytes, self.aligned_page_bytes);
        let target_warm = new_max_warm_slots as usize;

        let mut demoted_page_ids = Vec::new();
        while self.warm_count > target_warm {
            let Some(victim_id) = self.select_victim_page_id(self.latest_tick) else {
                break;
            };
            if let Some(freed_slot) = self.demote_page(victim_id) {
                self.push_free_slot(freed_slot);
                demoted_page_ids.push(victim_id);
            }
        }

        self.trim_high_water_slots();
        self.max_warm_bytes = new_max_warm_bytes;
        self.max_warm_slots = new_max_warm_slots;
        Ok(demoted_page_ids)
    }

    #[must_use]
    pub fn max_warm_bytes(&self) -> u64 {
        self.max_warm_bytes
    }

    #[must_use]
    pub fn warm_page_count(&self) -> usize {
        self.warm_count
    }

    #[must_use]
    pub fn cold_page_count(&self) -> usize {
        self.cold_count
    }

    #[must_use]
    pub fn disk_bytes_used(&self) -> u64 {
        DISK_PAGE_ALIGN.saturating_add(
            self.high_water_slots
                .saturating_mul(self.aligned_page_bytes),
        )
    }

    #[must_use]
    pub fn tier_of(&self, page_id: PageId) -> Option<TierState> {
        self.pages.get(&page_id).map(|meta| meta.tier)
    }

    #[must_use]
    pub fn meta_of(&self, page_id: PageId) -> Option<&TierPageMeta> {
        self.pages.get(&page_id)
    }

    #[must_use]
    pub fn max_warm_slots(&self) -> u64 {
        self.max_warm_slots
    }

    #[must_use]
    pub fn high_water_slots(&self) -> u64 {
        self.high_water_slots
    }

    #[must_use]
    pub fn latest_tick(&self) -> u64 {
        self.latest_tick
    }

    /// Allocates a Warm slot while avoiding any slot index in `forbidden_slots` (so currently
    /// committed live slots in `manifest.mgidx` are never overwritten before manifest commit, `D52-3`).
    pub fn allocate_warm_slot_avoiding(
        &mut self,
        page_id: PageId,
        importance_score: f32,
        tick: u64,
        forbidden_slots: &std::collections::HashSet<u64>,
    ) -> Result<AllocationOutcome> {
        self.latest_tick = self.latest_tick.max(tick);
        let clean_score = Self::sanitize_score(importance_score);

        // Reuse existing WarmKv slot without unnecessary victim demotion when not forbidden.
        if let Some(existing) = self.pages.get_mut(&page_id) {
            if existing.tier == TierState::WarmKv {
                if let Some(slot_idx) = existing.slot_idx {
                    if !forbidden_slots.contains(&slot_idx) {
                        existing.last_access_tick = tick;
                        existing.importance_score = clean_score;
                        let byte_offset = self.slot_byte_offset(slot_idx)?;
                        return Ok(AllocationOutcome {
                            slot_idx,
                            byte_offset,
                            demoted_page_ids: Vec::new(),
                            reused_freelist_slot: false,
                        });
                    }
                }
            }
        }

        let mut demoted_page_ids = Vec::new();
        while (self.warm_count as u64) >= self.max_warm_slots {
            let victim_id = self
                .select_victim_page_id(self.latest_tick)
                .ok_or_else(|| {
                    MugenError::InvalidConfig(
                        "no warm page available for demotion at capacity".to_string(),
                    )
                })?;
            let recycled_slot = self.demote_page(victim_id).ok_or_else(|| {
                MugenError::InvalidConfig("failed to demote selected victim page".to_string())
            })?;
            self.push_free_slot(recycled_slot);
            self.trim_high_water_slots();
            demoted_page_ids.push(victim_id);
        }

        let mut chosen_pos: Option<usize> = None;
        for (idx, &slot) in self.freelist.iter().enumerate().rev() {
            if !forbidden_slots.contains(&slot) {
                chosen_pos = Some(idx);
                break;
            }
        }
        let (slot_idx, reused_freelist_slot) = if let Some(pos) = chosen_pos {
            (self.freelist.remove(pos), true)
        } else {
            while forbidden_slots.contains(&self.high_water_slots) {
                let skipped = self.high_water_slots;
                self.high_water_slots += 1;
                self.push_free_slot(skipped);
            }
            let new_slot = self.high_water_slots;
            self.high_water_slots += 1;
            (new_slot, false)
        };

        let byte_offset = self.slot_byte_offset(slot_idx)?;
        let mut old_slot_to_free = None;
        let existed = if let Some(existing) = self.pages.get_mut(&page_id) {
            if existing.tier == TierState::ColdTok {
                self.cold_count = self.cold_count.saturating_sub(1);
            } else if existing.tier == TierState::WarmKv {
                old_slot_to_free = existing.slot_idx.take();
                self.warm_count = self.warm_count.saturating_sub(1);
            }
            existing.tier = TierState::WarmKv;
            existing.slot_idx = Some(slot_idx);
            existing.last_access_tick = tick;
            existing.importance_score = clean_score;
            true
        } else {
            false
        };
        if let Some(old_s) = old_slot_to_free {
            self.push_free_slot(old_s);
            self.trim_high_water_slots();
        }
        if !existed {
            self.pages.insert(
                page_id,
                TierPageMeta {
                    page_id,
                    tier: TierState::WarmKv,
                    slot_idx: Some(slot_idx),
                    last_access_tick: tick,
                    importance_score: clean_score,
                },
            );
        }
        self.warm_count += 1;

        Ok(AllocationOutcome {
            slot_idx,
            byte_offset,
            demoted_page_ids,
            reused_freelist_slot,
        })
    }

    #[must_use]
    pub fn warm_slot_assignments(&self) -> Vec<(PageId, u64)> {
        let mut out: Vec<(PageId, u64)> = self
            .pages
            .values()
            .filter_map(|m| {
                if m.tier == TierState::WarmKv {
                    m.slot_idx.map(|s| (m.page_id, s))
                } else {
                    None
                }
            })
            .collect();
        out.sort_unstable_by_key(|&(_, s)| s);
        out
    }

    pub fn pop_low_free_slot(
        &mut self,
        max_target_slot: u64,
        forbidden_slots: &std::collections::HashSet<u64>,
    ) -> Option<u64> {
        let mut found: Option<usize> = None;
        for (idx, &slot) in self.freelist.iter().enumerate().rev() {
            if slot < max_target_slot && !forbidden_slots.contains(&slot) {
                found = Some(idx);
                break;
            }
        }
        found.map(|i| self.freelist.remove(i))
    }

    pub fn relocate_warm_slot(&mut self, page_id: PageId, new_slot: u64) -> Result<u64> {
        let new_offset = self.slot_byte_offset(new_slot)?;
        if self.pages.values().any(|m| {
            m.page_id != page_id && m.tier == TierState::WarmKv && m.slot_idx == Some(new_slot)
        }) {
            return Err(MugenError::InvalidConfig(format!(
                "cannot relocate page {page_id} into already-occupied WarmKv slot {new_slot}"
            )));
        }
        let Some(meta) = self.pages.get_mut(&page_id) else {
            return Err(MugenError::PageNotFound(page_id));
        };
        if meta.tier != TierState::WarmKv {
            return Err(MugenError::InvalidConfig(
                "cannot relocate non-WarmKv page".to_string(),
            ));
        }
        let old_slot = meta.slot_idx.replace(new_slot);
        if let Some(pos) = self.freelist.iter().position(|&s| s == new_slot) {
            self.freelist.remove(pos);
        }
        if new_slot >= self.high_water_slots {
            for gap in self.high_water_slots..new_slot {
                self.push_free_slot(gap);
            }
            self.high_water_slots = new_slot + 1;
        }
        if let Some(old_s) = old_slot {
            if old_s != new_slot {
                self.push_free_slot(old_s);
            }
        }
        self.trim_high_water_slots();
        Ok(new_offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_1000_pages_within_quota_and_preserves_important_pages() {
        let aligned_page_bytes = 4096_u64;
        let warm_quota_slots = 16_u64;
        let max_warm_bytes = DISK_PAGE_ALIGN + warm_quota_slots * aligned_page_bytes;

        let mut mgr = WarmColdTierManager::new(max_warm_bytes, aligned_page_bytes).unwrap();
        let pinned_important_ids: [u64; 2] = [0, 7];

        for i in 0..1000_u64 {
            let outcome = mgr.allocate_warm_slot(i, 1.0, i).unwrap();
            assert!(mgr.disk_bytes_used() <= max_warm_bytes);
            if i < warm_quota_slots {
                assert!(!outcome.reused_freelist_slot);
            } else {
                assert!(outcome.reused_freelist_slot);
                assert_eq!(outcome.demoted_page_ids.len(), 1);
            }

            if pinned_important_ids.contains(&i) {
                mgr.touch(i, i, 500.0).unwrap();
            } else if i % 50 == 0 {
                for &pinned in &pinned_important_ids {
                    mgr.touch(pinned, i, 100.0).unwrap();
                }
            }
        }

        assert_eq!(mgr.warm_page_count(), 16);
        assert_eq!(mgr.cold_page_count(), 984);
        for &pinned in &pinned_important_ids {
            assert_eq!(mgr.tier_of(pinned), Some(TierState::WarmKv));
        }
    }

    #[test]
    fn compact_to_quota_never_exceeds_new_quota_on_subsequent_allocations() {
        // Falsification F04b regression test: high-importance pages sit at high slots 4..8,
        // low-importance pages at slots 0..4 are freed into freelist on compact_to_quota(4 slots).
        // Subsequent allocations MUST stay <= 4 warm pages!
        let aligned = 4096_u64;
        let mut mgr = WarmColdTierManager::new(DISK_PAGE_ALIGN + 8 * aligned, aligned).unwrap();
        for i in 0..8u64 {
            let score = if i >= 4 { 100.0 } else { 1.0 };
            mgr.allocate_warm_slot(i, score, i).unwrap();
        }
        let demoted = mgr.compact_to_quota(DISK_PAGE_ALIGN + 4 * aligned).unwrap();
        assert_eq!(demoted.len(), 4);
        assert_eq!(mgr.warm_page_count(), 4);

        for next_id in 10..20u64 {
            mgr.allocate_warm_slot(next_id, 5.0, next_id).unwrap();
            assert!(
                mgr.warm_page_count() <= 4,
                "warm_page_count {} exceeded shrunk quota 4!",
                mgr.warm_page_count()
            );
        }
    }
}
