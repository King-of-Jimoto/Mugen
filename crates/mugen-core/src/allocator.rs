#![forbid(unsafe_code)]

use crate::config::MugenConfig;
use crate::error::{MugenError, Result};
use crate::types::{LogicalPos, PageId, PhysicalSlot};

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
        })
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

    pub fn pin_anchor_tokens(&mut self, n_tokens: u32) -> Result<(PhysicalSlot, PhysicalSlot)> {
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
        self.anchor_used = end;
        Ok((start, end))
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

        let (z1_start, z1_end) = self.zone1_range();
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

        self.mounted_pages = mounted_pages.clone();
        self.synth_slot_range = synth_slot_range;
        self.zone1_used = total_needed;
        self.last_mount_tick = Some(step_tick);

        Ok(Zone1MountPlan {
            mounted_pages,
            reused_pages,
            dma_load_pages,
            synth_slot_range,
            zone1_used: total_needed,
            step_tick,
        })
    }

    pub fn append_ring_tokens(&mut self, n_tokens: u32) -> Result<Vec<Zone2StepAction>> {
        if n_tokens == 0 {
            return Ok(Vec::new());
        }

        let (z2_start, z2_end) = self.zone2_range();
        let shift_left_tokens = self.evict_batch_pages * self.page_tokens;
        let mut actions = Vec::new();
        let mut remaining = n_tokens;

        while remaining > 0 {
            if self.ring_used == self.w_ring {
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
                        MugenError::OutOfCapacity(
                            "Zone 2 ring_logical_start overflowed u64".to_string(),
                        )
                    })?;
                self.ring_used = remaining_len;

                actions.push(Zone2StepAction::EvictAndShift {
                    evicted_pages,
                    shift_left_tokens,
                    remaining_src_start,
                    remaining_dst_start,
                    remaining_len,
                });
            }

            let available = self.w_ring - self.ring_used;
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
}
