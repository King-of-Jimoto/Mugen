#![forbid(unsafe_code)]

use crate::config::MugenConfig;
use crate::error::{MugenError, Result};
use crate::types::{LogicalPos, PageId, PhysicalSlot};

/// Physical slot relocation required for live Zone 2 tokens when elastic direct
/// borrowing shifts `active_zone2_start()` due to Zone 0 or Zone 1 growth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Zone2Relocation {
    pub src_start: PhysicalSlot,
    pub dst_start: PhysicalSlot,
    pub len: u32,
}

/// Result of planning a Zone 1 (Swap-In Window) mount for a single step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Zone1MountPlan {
    /// All pages assigned to Zone 1 in strictly ascending `PageId` (chronological) order.
    pub mounted_pages: Vec<(PageId, PhysicalSlot)>,
    /// Subset of `mounted_pages` already resident at the exact same physical slot
    /// from the previous mount (zero DMA reload required).
    pub reused_pages: Vec<(PageId, PhysicalSlot)>,
    /// Subset of `mounted_pages` that must be loaded via DMA into their assigned slot.
    pub dma_load_pages: Vec<(PageId, PhysicalSlot)>,
    /// Half-open `[start, end)` slot range for trailing synthetic tokens, if `synth_tokens > 0`.
    pub synth_slot_range: Option<(PhysicalSlot, PhysicalSlot)>,
    /// Total occupied slots inside Zone 1 (`mounted_pages.len() * B + synth_tokens`).
    pub zone1_used: u32,
    /// Monotonic step tick associated with this mount plan.
    pub step_tick: u64,
    /// Required Zone 2 physical slot relocation when elastic direct borrowing moves
    /// `active_zone2_start()` while `ring_used > 0`.
    pub zone2_relocation: Option<Zone2Relocation>,
}

/// Metadata describing a single evicted page from the head of Zone 2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvictedPageSpan {
    pub page_id: PageId,
    pub logical_start: LogicalPos,
    pub logical_end: LogicalPos,
    pub src_slot_start: PhysicalSlot,
    pub src_slot_end: PhysicalSlot,
}

/// Action emitted by Zone 2 (Sliding Ring) when appending streaming tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Zone2StepAction {
    EvictAndShift {
        evicted_pages: Vec<EvictedPageSpan>,
        shift_left_tokens: u32,
        remaining_src_start: PhysicalSlot,
        remaining_dst_start: PhysicalSlot,
        remaining_len: u32,
    },
    WriteSlots {
        slot_start: PhysicalSlot,
        n_tokens: u32,
        logical_start: LogicalPos,
    },
}

/// 3-Zone physical KV cache slot allocator over `[0, W)`.
#[derive(Debug, Clone)]
pub struct ThreeZoneAllocator {
    w_pin: u32,
    w_swap: u32,
    w_ring: u32,
    total_window: u32,
    sink_tokens: u32,
    evict_batch_pages: u32,
    page_tokens: u32,
    anchor_used: u32,
    mounted_pages: Vec<(PageId, PhysicalSlot)>,
    synth_slot_range: Option<(PhysicalSlot, PhysicalSlot)>,
    zone1_used: u32,
    last_mount_tick: Option<u64>,
    ring_used: u32,
    ring_logical_start: LogicalPos,
    next_page_id: PageId,
    /// When `false` (default), Zone 2 is fixed to `[w_pin + w_swap, total_window)`.
    /// When `true` (`#98`), Zone 2 elastically borrows unused Zone 0 / Zone 1 slots
    /// contiguously over `[anchor_used + zone1_used, total_window)` so direct attention
    /// utilizes 100% of `W` before evicting to SSD.
    elastic_direct_borrow: bool,
}

impl ThreeZoneAllocator {
    pub fn new(config: &MugenConfig) -> Result<Self> {
        config.validate()?;
        let page_tokens = u32::from(config.geometry.page_tokens);
        let total_window = config
            .w_pin
            .checked_add(config.w_swap)
            .and_then(|v| v.checked_add(config.w_ring))
            .ok_or_else(|| {
                MugenError::InvalidConfig("w_pin + w_swap + w_ring overflows u32".to_string())
            })?;

        Ok(Self {
            w_pin: config.w_pin,
            w_swap: config.w_swap,
            w_ring: config.w_ring,
            total_window,
            sink_tokens: config.sink_tokens,
            evict_batch_pages: config.evict_batch_pages,
            page_tokens,
            anchor_used: config.sink_tokens,
            mounted_pages: Vec::new(),
            synth_slot_range: None,
            zone1_used: 0,
            last_mount_tick: None,
            ring_used: 0,
            ring_logical_start: 0,
            next_page_id: 0,
            elastic_direct_borrow: false,
        })
    }

    /// Checked mode toggle for elastic direct borrowing.
    /// Rejects transitions that would exceed fixed Zone 2 capacity (`ring_used > w_ring`)
    /// or invalidate already-mounted Zone 1 slots.
    pub fn try_set_elastic_direct_borrow(&mut self, enabled: bool) -> Result<()> {
        if enabled == self.elastic_direct_borrow {
            return Ok(());
        }
        if !enabled && self.ring_used > self.w_ring {
            return Err(MugenError::OutOfCapacity(format!(
                "cannot disable elastic_direct_borrow while ring_used ({}) > w_ring ({}); reclaim first",
                self.ring_used, self.w_ring
            )));
        }
        if self.zone1_used != 0 || !self.mounted_pages.is_empty() {
            return Err(MugenError::InvalidConfig(
                "cannot toggle elastic_direct_borrow while Zone 1 has mounted pages".to_string(),
            ));
        }
        self.elastic_direct_borrow = enabled;
        Ok(())
    }

    #[inline]
    pub fn set_elastic_direct_borrow(&mut self, enabled: bool) {
        // Guard against out-of-bounds physical slot corruption when ring_used > w_ring.
        if !enabled && self.ring_used > self.w_ring {
            return;
        }
        self.elastic_direct_borrow = enabled;
    }

    #[inline]
    pub fn elastic_direct_borrow(&self) -> bool {
        self.elastic_direct_borrow
    }

    /// Effective Zone 2 capacity in tokens (`w_ring` when fixed; `total_window - anchor_used - zone1_used`
    /// when elastic direct borrowing is active, always `>= w_ring`).
    #[inline]
    pub fn effective_ring_capacity(&self) -> u32 {
        if !self.elastic_direct_borrow {
            self.w_ring
        } else {
            self.total_window
                .saturating_sub(self.anchor_used)
                .saturating_sub(self.zone1_used)
        }
    }

    /// Contiguous physical start slot of Zone 2 (`w_pin + w_swap` when fixed;
    /// `anchor_used + zone1_used` when elastic direct borrowing is active).
    #[inline]
    pub fn active_zone2_start(&self) -> PhysicalSlot {
        if !self.elastic_direct_borrow {
            self.w_pin + self.w_swap
        } else {
            self.anchor_used + self.zone1_used
        }
    }

    #[inline]
    pub fn total_window(&self) -> u32 {
        self.total_window
    }

    #[inline]
    pub fn zone0_range(&self) -> (PhysicalSlot, PhysicalSlot) {
        (0, self.w_pin)
    }

    #[inline]
    pub fn zone1_range(&self) -> (PhysicalSlot, PhysicalSlot) {
        let start = self.w_pin;
        (start, start + self.w_swap)
    }

    #[inline]
    pub fn zone2_range(&self) -> (PhysicalSlot, PhysicalSlot) {
        let start = self.w_pin + self.w_swap;
        (start, self.total_window)
    }

    #[inline]
    pub fn page_tokens(&self) -> u32 {
        self.page_tokens
    }

    #[inline]
    pub fn sink_tokens(&self) -> u32 {
        self.sink_tokens
    }

    #[inline]
    pub fn anchor_used(&self) -> u32 {
        self.anchor_used
    }

    #[inline]
    pub fn zone1_used(&self) -> u32 {
        self.zone1_used
    }

    #[inline]
    pub fn mounted_pages(&self) -> &[(PageId, PhysicalSlot)] {
        &self.mounted_pages
    }

    #[inline]
    pub fn synth_slot_range(&self) -> Option<(PhysicalSlot, PhysicalSlot)> {
        self.synth_slot_range
    }

    #[inline]
    pub fn last_mount_tick(&self) -> Option<u64> {
        self.last_mount_tick
    }

    #[inline]
    pub fn ring_used(&self) -> u32 {
        self.ring_used
    }

    #[inline]
    pub fn ring_logical_start(&self) -> LogicalPos {
        self.ring_logical_start
    }

    #[inline]
    pub fn next_page_id(&self) -> PageId {
        self.next_page_id
    }

    pub fn set_ring_logical_start(&mut self, logical_start: LogicalPos) -> Result<()> {
        if self.ring_used != 0 || self.next_page_id != 0 {
            return Err(MugenError::InvalidConfig(
                "cannot change ring_logical_start after Zone 2 streaming has begun".to_string(),
            ));
        }
        self.ring_logical_start = logical_start;
        Ok(())
    }

    pub fn set_resume_cursor(
        &mut self,
        next_page_id: PageId,
        ring_logical_start: LogicalPos,
    ) -> Result<()> {
        if self.ring_used != 0 {
            return Err(MugenError::InvalidConfig(
                "cannot set resume cursor while Zone 2 ring contains active tokens".to_string(),
            ));
        }
        self.next_page_id = next_page_id;
        self.ring_logical_start = ring_logical_start;
        Ok(())
    }

    fn evict_one_batch(&mut self, z2_start: PhysicalSlot) -> Result<Zone2StepAction> {
        let shift_left_tokens = self.evict_batch_pages * self.page_tokens;
        if shift_left_tokens == 0 || self.ring_used < shift_left_tokens {
            return Err(MugenError::OutOfCapacity(format!(
                "Zone 2 ring_used ({}) smaller than evict batch ({shift_left_tokens})",
                self.ring_used
            )));
        }
        let z2_end = self.total_window;
        let mut evicted_pages = Vec::with_capacity(self.evict_batch_pages as usize);
        for i in 0..self.evict_batch_pages {
            let offset_tokens = i * self.page_tokens;
            let page_id = self.next_page_id + u64::from(i);
            let logical_start = self.ring_logical_start + u64::from(offset_tokens);
            let logical_end = logical_start + u64::from(self.page_tokens);
            let src_slot_start = z2_start + offset_tokens;
            let src_slot_end = src_slot_start + self.page_tokens;
            debug_assert!(src_slot_start >= z2_start && src_slot_end <= z2_end);

            evicted_pages.push(EvictedPageSpan {
                page_id,
                logical_start,
                logical_end,
                src_slot_start,
                src_slot_end,
            });
        }

        let remaining_len = self.ring_used - shift_left_tokens;
        let remaining_src_start = z2_start + shift_left_tokens;
        let remaining_dst_start = z2_start;

        self.next_page_id = self
            .next_page_id
            .checked_add(u64::from(self.evict_batch_pages))
            .ok_or_else(|| {
                MugenError::OutOfCapacity("Zone 2 next_page_id overflowed u64".to_string())
            })?;
        self.ring_logical_start = self
            .ring_logical_start
            .checked_add(u64::from(shift_left_tokens))
            .ok_or_else(|| {
                MugenError::OutOfCapacity("Zone 2 ring_logical_start overflowed u64".to_string())
            })?;
        self.ring_used = remaining_len;

        Ok(Zone2StepAction::EvictAndShift {
            evicted_pages,
            shift_left_tokens,
            remaining_src_start,
            remaining_dst_start,
            remaining_len,
        })
    }

    /// Gradually evicts `evict_batch_pages` page batches from the head of Zone 2 until
    /// `ring_used <= target_ring_cap.max(w_ring)` (`F-D02`), returning borrowed Zone 0/1 slots
    /// cleanly without ever exceeding `total_window`.
    pub fn reclaim_borrowed_ring_to_capacity(
        &mut self,
        target_ring_cap: u32,
    ) -> Result<Vec<Zone2StepAction>> {
        let cap = target_ring_cap.max(self.w_ring);
        let mut actions = Vec::new();
        if self.ring_used <= cap {
            return Ok(actions);
        }
        let z2_start = self.active_zone2_start();
        while self.ring_used > cap {
            actions.push(self.evict_one_batch(z2_start)?);
        }
        Ok(actions)
    }

    pub fn pin_anchor_tokens_with_relocation(
        &mut self,
        n_tokens: u32,
    ) -> Result<((PhysicalSlot, PhysicalSlot), Option<Zone2Relocation>)> {
        let start = self.anchor_used;
        let end = start.checked_add(n_tokens).ok_or_else(|| {
            MugenError::OutOfCapacity(format!(
                "Zone 0 anchor allocation overflows u32: used={start}, requested={n_tokens}"
            ))
        })?;
        if end > self.w_pin {
            return Err(MugenError::OutOfCapacity(format!(
                "Zone 0 capacity exceeded: used={start}, requested={n_tokens}, w_pin={}",
                self.w_pin
            )));
        }
        if self.elastic_direct_borrow
            && end
                .saturating_add(self.zone1_used)
                .saturating_add(self.ring_used)
                > self.total_window
        {
            return Err(MugenError::OutOfCapacity(format!(
                "elastic Zone 0 pin requires reclaiming borrowed Zone 2 slots first: anchor_end={end}, zone1_used={}, ring_used={}, total_window={}",
                self.zone1_used, self.ring_used, self.total_window
            )));
        }
        let old_z2_start = self.active_zone2_start();
        self.anchor_used = end;
        let new_z2_start = self.active_zone2_start();
        let relocation =
            if self.elastic_direct_borrow && self.ring_used > 0 && new_z2_start != old_z2_start {
                Some(Zone2Relocation {
                    src_start: old_z2_start,
                    dst_start: new_z2_start,
                    len: self.ring_used,
                })
            } else {
                None
            };
        Ok(((start, end), relocation))
    }

    pub fn pin_anchor_tokens(&mut self, n_tokens: u32) -> Result<(PhysicalSlot, PhysicalSlot)> {
        self.pin_anchor_tokens_with_relocation(n_tokens)
            .map(|(range, _)| range)
    }

    pub fn plan_zone1_mount(
        &mut self,
        requested_pages: &[PageId],
        synth_tokens: u32,
        step_tick: u64,
    ) -> Result<Zone1MountPlan> {
        let mut sorted_pages: Vec<PageId> = requested_pages.to_vec();
        sorted_pages.sort_unstable();
        sorted_pages.dedup();

        let page_count = u32::try_from(sorted_pages.len()).map_err(|_| {
            MugenError::OutOfCapacity("Zone 1 requested page count exceeds u32::MAX".to_string())
        })?;
        let raw_tokens = page_count.checked_mul(self.page_tokens).ok_or_else(|| {
            MugenError::OutOfCapacity("Zone 1 raw page tokens overflow u32".to_string())
        })?;
        let total_needed = raw_tokens.checked_add(synth_tokens).ok_or_else(|| {
            MugenError::OutOfCapacity("Zone 1 total requested tokens overflow u32".to_string())
        })?;

        if total_needed > self.w_swap {
            return Err(MugenError::OutOfCapacity(format!(
                "Zone 1 capacity exceeded: pages={} * {} + synth={} = {} > w_swap={}",
                page_count, self.page_tokens, synth_tokens, total_needed, self.w_swap
            )));
        }

        if self.elastic_direct_borrow
            && self
                .anchor_used
                .saturating_add(total_needed)
                .saturating_add(self.ring_used)
                > self.total_window
        {
            return Err(MugenError::OutOfCapacity(format!(
                "elastic Zone 1 mount requires reclaiming borrowed Zone 2 slots first: anchor_used={}, needed={total_needed}, ring_used={}, total_window={}",
                self.anchor_used, self.ring_used, self.total_window
            )));
        }

        let (z1_start, z1_end) = if self.elastic_direct_borrow {
            (self.anchor_used, self.anchor_used + self.w_swap)
        } else {
            self.zone1_range()
        };
        let mut mounted_pages = Vec::with_capacity(sorted_pages.len());
        let mut reused_pages = Vec::new();
        let mut dma_load_pages = Vec::new();

        let mut cursor = z1_start;
        for page_id in sorted_pages {
            let slot_start = cursor;
            let slot_end = slot_start + self.page_tokens;
            debug_assert!(slot_start >= z1_start && slot_end <= z1_end);

            mounted_pages.push((page_id, slot_start));

            let is_reused = self
                .mounted_pages
                .binary_search_by_key(&page_id, |&(pid, _)| pid)
                .ok()
                .map(|idx| self.mounted_pages[idx].1 == slot_start)
                .unwrap_or(false);

            if is_reused {
                reused_pages.push((page_id, slot_start));
            } else {
                dma_load_pages.push((page_id, slot_start));
            }

            cursor = slot_end;
        }

        let synth_slot_range = if synth_tokens > 0 {
            let synth_start = cursor;
            let synth_end = synth_start + synth_tokens;
            debug_assert!(synth_start >= z1_start && synth_end <= z1_end);
            Some((synth_start, synth_end))
        } else {
            None
        };

        let old_z2_start = self.active_zone2_start();
        self.mounted_pages = mounted_pages.clone();
        self.synth_slot_range = synth_slot_range;
        self.zone1_used = total_needed;
        self.last_mount_tick = Some(step_tick);
        let new_z2_start = self.active_zone2_start();
        let zone2_relocation =
            if self.elastic_direct_borrow && self.ring_used > 0 && new_z2_start != old_z2_start {
                Some(Zone2Relocation {
                    src_start: old_z2_start,
                    dst_start: new_z2_start,
                    len: self.ring_used,
                })
            } else {
                None
            };

        Ok(Zone1MountPlan {
            mounted_pages,
            reused_pages,
            dma_load_pages,
            synth_slot_range,
            zone1_used: total_needed,
            step_tick,
            zone2_relocation,
        })
    }

    pub fn append_ring_tokens(&mut self, n_tokens: u32) -> Result<Vec<Zone2StepAction>> {
        if n_tokens == 0 {
            return Ok(Vec::new());
        }

        let ring_cap = self.effective_ring_capacity();
        let z2_start = self.active_zone2_start();
        let mut actions = Vec::new();
        let mut remaining = n_tokens;

        while remaining > 0 {
            if self.ring_used >= ring_cap {
                actions.push(self.evict_one_batch(z2_start)?);
            }

            let available = ring_cap - self.ring_used;
            let chunk = remaining.min(available);
            let slot_start = z2_start + self.ring_used;
            let logical_start = self.ring_logical_start + u64::from(self.ring_used);

            self.ring_used += chunk;
            remaining -= chunk;

            actions.push(Zone2StepAction::WriteSlots {
                slot_start,
                n_tokens: chunk,
                logical_start,
            });
        }

        Ok(actions)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> MugenConfig {
        let mut cfg = MugenConfig::default_8b_8k();
        cfg.geometry.page_tokens = 32;
        cfg.w_pin = 64;
        cfg.w_swap = 256; // 8 pages of 32 tokens
        cfg.w_ring = 192; // 6 pages of 32 tokens
        cfg.sink_tokens = 4;
        cfg.evict_batch_pages = 2; // 64 tokens per eviction
        cfg
    }

    #[test]
    fn zone0_sink_and_anchor_capacity_guards() {
        let mut cfg = test_config();
        cfg.sink_tokens = 65;
        assert!(matches!(
            ThreeZoneAllocator::new(&cfg),
            Err(MugenError::InvalidConfig(_))
        ));

        let cfg = test_config();
        let mut alloc = ThreeZoneAllocator::new(&cfg).expect("valid config");
        assert_eq!(alloc.zone0_range(), (0, 64));
        assert_eq!(alloc.anchor_used(), 4);

        let r1 = alloc.pin_anchor_tokens(20).expect("fits in zone 0");
        assert_eq!(r1, (4, 24));
        let r2 = alloc.pin_anchor_tokens(40).expect("fills zone 0 exactly");
        assert_eq!(r2, (24, 64));
        assert!(matches!(
            alloc.pin_anchor_tokens(1),
            Err(MugenError::OutOfCapacity(_))
        ));
    }

    #[test]
    fn zone1_ascending_order_dedup_and_reuse_hits() {
        let cfg = test_config();
        let mut alloc = ThreeZoneAllocator::new(&cfg).expect("valid config");
        assert_eq!(alloc.zone1_range(), (64, 320));

        let plan1 = alloc
            .plan_zone1_mount(&[10, 3, 7, 3, 10], 12, 1)
            .expect("mount plan 1");
        assert_eq!(plan1.mounted_pages, vec![(3, 64), (7, 96), (10, 128)]);
        assert!(plan1.reused_pages.is_empty());
        assert_eq!(plan1.dma_load_pages, vec![(3, 64), (7, 96), (10, 128)]);
        assert_eq!(plan1.synth_slot_range, Some((160, 172)));

        let plan2 = alloc
            .plan_zone1_mount(&[7, 10, 3], 0, 2)
            .expect("mount plan 2");
        assert_eq!(plan2.reused_pages, vec![(3, 64), (7, 96), (10, 128)]);
        assert!(plan2.dma_load_pages.is_empty());

        let plan3 = alloc
            .plan_zone1_mount(&[3, 7, 12], 8, 3)
            .expect("mount plan 3");
        assert_eq!(plan3.reused_pages, vec![(3, 64), (7, 96)]);
        assert_eq!(plan3.dma_load_pages, vec![(12, 128)]);
        assert_eq!(plan3.synth_slot_range, Some((160, 168)));
    }

    #[test]
    fn zone2_streaming_two_million_plus_tokens_invariants() {
        let cfg = test_config();
        let mut alloc = ThreeZoneAllocator::new(&cfg).expect("valid config");
        let w = alloc.total_window();
        let (z2_start, z2_end) = alloc.zone2_range();

        let target_tokens: u64 = 2_000_064;
        let mut total_written: u64 = 0;
        let mut expected_next_logical_write: LogicalPos = 0;
        let mut expected_next_evict_page: PageId = 0;
        let mut expected_next_evict_logical: LogicalPos = 0;
        let chunk_pattern: [u32; 7] = [1, 15, 32, 128, 7, 257, 48];
        let mut step_idx: usize = 0;

        while total_written < target_tokens {
            let planned = chunk_pattern[step_idx % chunk_pattern.len()];
            let remain = (target_tokens - total_written).min(u64::from(planned)) as u32;
            let actions = alloc.append_ring_tokens(remain).expect("append succeeds");

            for action in actions {
                match action {
                    Zone2StepAction::EvictAndShift {
                        evicted_pages,
                        shift_left_tokens,
                        remaining_src_start,
                        remaining_dst_start,
                        remaining_len,
                    } => {
                        assert_eq!(evicted_pages.len(), cfg.evict_batch_pages as usize);
                        assert_eq!(shift_left_tokens, cfg.evict_batch_pages * 32);
                        assert_eq!(remaining_dst_start, z2_start);
                        assert!(remaining_src_start + remaining_len <= z2_end);
                        for page in evicted_pages {
                            assert_eq!(page.page_id, expected_next_evict_page);
                            assert_eq!(page.logical_start, expected_next_evict_logical);
                            assert!(page.src_slot_end <= w);
                            expected_next_evict_page += 1;
                            expected_next_evict_logical += 32;
                        }
                    }
                    Zone2StepAction::WriteSlots {
                        slot_start,
                        n_tokens,
                        logical_start,
                    } => {
                        assert!(slot_start >= z2_start && slot_start + n_tokens <= w);
                        assert_eq!(logical_start, expected_next_logical_write);
                        expected_next_logical_write += u64::from(n_tokens);
                        total_written += u64::from(n_tokens);
                    }
                }
            }
            assert!(alloc.ring_used() <= cfg.w_ring);
            step_idx += 1;
        }
        assert_eq!(total_written, target_tokens);
    }

    #[test]
    fn f_d01_elastic_zero_evictions_up_to_full_window_and_exact_overflow() {
        // W = 64 + 256 + 192 = 512, page_tokens = 32, evict_batch_pages = 2 (64 tokens)
        let cfg = test_config();
        let mut alloc = ThreeZoneAllocator::new(&cfg).expect("valid config");
        alloc.set_elastic_direct_borrow(true);
        assert!(alloc.elastic_direct_borrow());

        // Pin 16 extra anchor tokens -> anchor_used = 4 + 16 = 20 (leaving 44 unused in Zone 0 + 256 in Zone 1)
        let _ = alloc.pin_anchor_tokens(16).expect("pin anchor");
        assert_eq!(alloc.anchor_used(), 20);
        assert_eq!(alloc.effective_ring_capacity(), 512 - 20);
        assert_eq!(alloc.active_zone2_start(), 20);

        // Stream all 492 = W - anchor_used tokens: strictly ZERO evictions!
        let acts = alloc.append_ring_tokens(492).expect("fill full W");
        let evictions = acts
            .iter()
            .filter(|a| matches!(a, Zone2StepAction::EvictAndShift { .. }))
            .count();
        assert_eq!(evictions, 0, "F-D01: zero evictions within full W");
        assert_eq!(alloc.next_page_id(), 0);
        assert_eq!(
            alloc.anchor_used() + alloc.zone1_used() + alloc.ring_used(),
            alloc.total_window()
        );

        // +1 token triggers the exact first eviction batch (2 pages = 64 tokens).
        let acts_over = alloc.append_ring_tokens(1).expect("overflow by 1");
        let ev_over = acts_over
            .iter()
            .filter(|a| matches!(a, Zone2StepAction::EvictAndShift { .. }))
            .count();
        assert_eq!(ev_over, 1, "F-D01: +1 token triggers exact first eviction");
        assert_eq!(alloc.next_page_id(), 2);
        assert_eq!(alloc.ring_logical_start(), 64);
        assert_eq!(alloc.ring_used(), 492 - 64 + 1);
        assert!(
            alloc.anchor_used() + alloc.zone1_used() + alloc.ring_used() <= alloc.total_window()
        );
    }

    #[test]
    fn f_d02_elastic_reclaim_borrowed_ring_for_zone1_and_zone0_invariants() {
        let cfg = test_config();
        let mut alloc = ThreeZoneAllocator::new(&cfg).expect("valid config");
        alloc.set_elastic_direct_borrow(true);
        let _ = alloc.pin_anchor_tokens(16).expect("anchor_used = 20");
        let _ = alloc.append_ring_tokens(492).expect("fill full W = 512");

        // Un-reclaimed Zone 1 mount of 4 pages (128 tokens) fails closed.
        assert!(matches!(
            alloc.plan_zone1_mount(&[0, 1, 2, 3], 0, 1),
            Err(MugenError::OutOfCapacity(_))
        ));

        // Reclaim borrowed ring down to 512 - 20 - 128 = 364 tokens (2 batches of 64 -> 492 - 128 = 364).
        let target_z1 = alloc.total_window() - alloc.anchor_used() - 128;
        let rec_z1 = alloc
            .reclaim_borrowed_ring_to_capacity(target_z1)
            .expect("reclaim for Zone 1");
        assert_eq!(rec_z1.len(), 2);
        assert_eq!(alloc.ring_used(), 364);
        assert_eq!(alloc.next_page_id(), 4);

        let plan = alloc
            .plan_zone1_mount(&[0, 1, 2, 3], 0, 1)
            .expect("mount 4 pages after reclaim");
        assert_eq!(plan.mounted_pages[0], (0, 20));
        assert_eq!(alloc.active_zone2_start(), 20 + 128);
        assert_eq!(
            alloc.anchor_used() + alloc.zone1_used() + alloc.ring_used(),
            alloc.total_window()
        );

        // Un-reclaimed extra Zone 0 pin fails closed when active slots == total_window.
        assert!(matches!(
            alloc.pin_anchor_tokens(12),
            Err(MugenError::OutOfCapacity(_))
        ));

        // Reclaim for 12 extra anchor tokens (target = 512 - 32 - 128 = 352 -> 1 batch of 64 -> 300).
        let target_z0 = alloc.total_window() - (alloc.anchor_used() + 12) - alloc.zone1_used();
        let rec_z0 = alloc
            .reclaim_borrowed_ring_to_capacity(target_z0)
            .expect("reclaim for Zone 0");
        assert_eq!(rec_z0.len(), 1);
        assert_eq!(alloc.ring_used(), 300);
        let r_pin = alloc
            .pin_anchor_tokens(12)
            .expect("pin after reclaim succeeds");
        assert_eq!(r_pin, (20, 32));
        assert!(
            alloc.anchor_used() + alloc.zone1_used() + alloc.ring_used() <= alloc.total_window()
        );
    }

    #[test]
    fn p0_elastic_relocation_emitted_and_unsafe_mode_toggle_rejected() {
        let mut cfg = MugenConfig::default_8b_8k();
        cfg.w_pin = 64;
        cfg.w_swap = 128;
        cfg.w_ring = 320;
        cfg.sink_tokens = 16;
        cfg.evict_batch_pages = 2;
        cfg.geometry.page_tokens = 32;
        let mut alloc = ThreeZoneAllocator::new(&cfg).expect("allocator");
        alloc
            .try_set_elastic_direct_borrow(true)
            .expect("enable elastic");
        alloc.append_ring_tokens(496).expect("fill borrowed ring");

        // Disabling elastic while ring_used (496) > w_ring (320) must be rejected.
        assert!(alloc.try_set_elastic_direct_borrow(false).is_err());
        alloc.set_elastic_direct_borrow(false);
        assert!(
            alloc.elastic_direct_borrow(),
            "guard must keep elastic enabled"
        );

        // Reclaim enough slots to mount 2 pages (64 tokens) in Zone 1 and pin 16 more anchor tokens.
        let _ = alloc
            .reclaim_borrowed_ring_to_capacity(320)
            .expect("reclaim");
        let plan = alloc.plan_zone1_mount(&[0, 1], 0, 1).expect("mount");
        assert_eq!(
            plan.zone2_relocation,
            Some(Zone2Relocation {
                src_start: 16,
                dst_start: 80,
                len: alloc.ring_used(),
            })
        );
        let (_, pin_reloc) = alloc.pin_anchor_tokens_with_relocation(16).expect("pin");
        assert_eq!(
            pin_reloc,
            Some(Zone2Relocation {
                src_start: 80,
                dst_start: 96,
                len: alloc.ring_used(),
            })
        );
    }
}
