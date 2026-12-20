//! C11 FFI entrypoints with `catch_unwind` panic guards, bounded quantized `(K_pre, V)` staging,
//! transactional eviction into quota-managed Warm/Cold storage, non-zero pinned prefix alignment,
//! and zero-UB raw pointer writes for uninitialized C output buffers.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::{c_char, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use mugen_core::allocator::{ThreeZoneAllocator, Zone2StepAction};
use mugen_core::config::{Clock, FallbackPolicy, MugenConfig, SystemClock};
use mugen_core::manifest::crc32c;
use mugen_core::packer::{pack_hybrid_budget, sanitize_plugin_candidates, SanitizeConfig};
use mugen_core::quant::{dequantize_tensor, quantize_tensor};
use mugen_core::rope::RopeTable;
use mugen_core::selector::{BuiltinMinHashSelector, PageSelector};
use mugen_core::types::{
    ModelGeometry, MountCandidate, PageId, QuantType, RopeStyle, ShiftPolicy, TierState, TokenId,
    QUANT_GROUP_SIZE,
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MugenStatus {
    Ok = 0,
    ErrNullPtr = 1,
    ErrInvalidConfig = 2,
    ErrCapacity = 3,
    ErrCorrupt = 4,
    ErrPanic = 5,
    ErrInternal = 6,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MugenConfigC {
    pub w_pin: u32,
    pub w_swap: u32,
    pub w_ring: u32,
    pub sink_tokens: u32,
    pub evict_batch_pages: u32,
    pub n_layer: u16,
    pub n_head_kv: u16,
    pub head_dim: u16,
    pub page_tokens: u16,
    pub quant_type: u8,
    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MugenCandidateKind {
    RawPage = 1,
    SynthSpan = 2,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MugenMountCandidateC {
    pub kind: MugenCandidateKind,
    pub page_id: u64,
    pub synth_tokens: *const u32,
    pub n_tokens: u32,
    pub score: f32,
}

pub type OnPageEvictedFn = unsafe extern "C" fn(
    user_ctx: *mut c_void,
    page_id: u64,
    logical_pos_start: u64,
    token_ids: *const u32,
    n_tokens: u32,
    utf8_text: *const c_char,
    utf8_len: usize,
    unix_ts: i64,
) -> i32;

pub type SelectMountsFn = unsafe extern "C" fn(
    user_ctx: *mut c_void,
    query_tokens: *const u32,
    n_query_tokens: u32,
    swap_budget_tokens: u32,
    out_candidates: *mut MugenMountCandidateC,
    max_candidates: u32,
    out_count: *mut u32,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MugenSelectorVTable {
    pub user_ctx: *mut c_void,
    pub on_page_evicted: Option<OnPageEvictedFn>,
    pub select_mounts: Option<SelectMountsFn>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MugenRingActionKindC {
    EvictShift = 1,
    WriteSlots = 2,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MugenRingActionC {
    pub kind: MugenRingActionKindC,
    pub slot_start: u32,
    pub n_tokens: u32,
    pub shift_left_tokens: u32,
    pub remaining_src_start: u32,
    pub remaining_dst_start: u32,
    pub remaining_len: u32,
    pub logical_start: u64,
    pub first_evicted_page_id: u64,
    pub n_evicted_pages: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MugenPageMountC {
    pub page_id: u64,
    pub slot_start: u32,
    pub n_tokens: u32,
    pub is_reused: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MugenTurnPlanC {
    pub n_reused_pages: u32,
    pub n_dma_pages: u32,
    pub prefill_slot_start: u32,
    pub n_prefill_tokens: u32,
}

/// Compact per-token staged `(K_pre, V)` stored in quantized form whenever
/// `elements_per_token_per_tensor()` is a multiple of `QUANT_GROUP_SIZE` (32),
/// avoiding duplicate `k_rot` arrays and keeping full 8B 32-layer 5,120-token ring
/// staging at `~180 MiB` (`<< 1 GiB`, Devin `D26`).
enum StagedTensorPayload {
    Quantized(Box<[u8]>),
    Fp32(Box<[f32]>),
}

impl StagedTensorPayload {
    fn payload_bytes(&self) -> u64 {
        match self {
            Self::Quantized(b) => b.len() as u64,
            Self::Fp32(f) => (f.len() * core::mem::size_of::<f32>()) as u64,
        }
    }
}

struct StagedTokenLayerKv {
    k_pre: StagedTensorPayload,
    v: StagedTensorPayload,
}

impl StagedTokenLayerKv {
    fn resident_bytes(&self) -> u64 {
        self.k_pre.payload_bytes()
            + self.v.payload_bytes()
            + (core::mem::size_of::<((u16, u64), Self)>() as u64)
    }
}

struct StoredLayerPageKv {
    k_pre_q: Box<[u8]>,
    k_crc32c: u32,
    v_q: Box<[u8]>,
    v_crc32c: u32,
}

impl StoredLayerPageKv {
    fn payload_bytes(&self) -> u64 {
        (self.k_pre_q.len() + self.v_q.len()) as u64
    }
}

pub struct MugenEngine {
    config: MugenConfig,
    allocator: ThreeZoneAllocator,
    rope_table: RopeTable,
    builtin_selector: BuiltinMinHashSelector,
    external_vtable: Option<MugenSelectorVTable>,
    ring_token_fifo: VecDeque<TokenId>,
    tapped_layers: Vec<bool>,
    staged_ring_kv: HashMap<(u16, u64), StagedTokenLayerKv>,
    staged_kv_bytes: u64,
    evicted_warm_kv: HashMap<(PageId, u16), StoredLayerPageKv>,
    warm_pages_fifo: VecDeque<(PageId, u64)>,
    warm_page_set: HashSet<PageId>,
    warm_kv_bytes: u64,
    page_tokens_store: HashMap<PageId, Box<[TokenId]>>,
    last_ring_actions: Vec<MugenRingActionC>,
    last_turn_mounts: Vec<MugenPageMountC>,
    last_turn_synth_tokens: Vec<u32>,
    tapped_tensors: u64,
    step_tick: u64,
}

impl MugenEngine {
    fn demote_oldest_warm_until(&mut self, max_allowed_bytes: u64) {
        while self.warm_kv_bytes > max_allowed_bytes {
            let Some((old_pid, old_bytes)) = self.warm_pages_fifo.pop_front() else {
                self.warm_kv_bytes = 0;
                break;
            };
            self.warm_page_set.remove(&old_pid);
            let n_layer = self.config.geometry.n_layer;
            for l in 0..n_layer {
                self.evicted_warm_kv.remove(&(old_pid, l));
            }
            self.warm_kv_bytes = self.warm_kv_bytes.saturating_sub(old_bytes);
            if let Some(toks) = self.page_tokens_store.get(&old_pid) {
                self.builtin_selector
                    .attach_cold_tokens(old_pid, toks.to_vec());
            }
            self.builtin_selector
                .update_tier(old_pid, TierState::ColdTok);
        }
    }
}

fn guard_ffi<F: FnOnce() -> MugenStatus>(f: F) -> MugenStatus {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(status) => status,
        Err(_) => MugenStatus::ErrPanic,
    }
}

/// Fills `out_cfg` with ADR-0001 default 8B 8K parameters.
///
/// # Safety
/// `out_cfg` must be either null (returns `ErrNullPtr`) or a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn mugen_default_config(out_cfg: *mut MugenConfigC) -> MugenStatus {
    guard_ffi(|| {
        if out_cfg.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let d = MugenConfig::default_8b_8k();
        unsafe {
            ptr::write(
                out_cfg,
                MugenConfigC {
                    w_pin: d.w_pin,
                    w_swap: d.w_swap,
                    w_ring: d.w_ring,
                    sink_tokens: d.sink_tokens,
                    evict_batch_pages: d.evict_batch_pages,
                    n_layer: d.geometry.n_layer,
                    n_head_kv: d.geometry.n_head_kv,
                    head_dim: d.geometry.head_dim,
                    page_tokens: d.geometry.page_tokens,
                    quant_type: d.geometry.quant_type as u8,
                    rope_freq_base: d.geometry.rope_freq_base,
                    rope_freq_scale: d.geometry.rope_freq_scale,
                },
            );
        }
        MugenStatus::Ok
    })
}

/// Creates a new `MugenEngine` instance.
///
/// # Safety
/// `cfg` and `out_engine` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn mugen_engine_create(
    cfg: *const MugenConfigC,
    out_engine: *mut *mut MugenEngine,
) -> MugenStatus {
    guard_ffi(|| {
        if cfg.is_null() || out_engine.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let raw = unsafe { *cfg };
        let Some(quant_type) = QuantType::from_u8(raw.quant_type) else {
            return MugenStatus::ErrInvalidConfig;
        };

        let rust_cfg = MugenConfig {
            w_pin: raw.w_pin,
            w_swap: raw.w_swap,
            w_ring: raw.w_ring,
            sink_tokens: raw.sink_tokens,
            evict_batch_pages: raw.evict_batch_pages,
            max_warm_bytes: 16 << 30,
            max_host_staging_bytes: 1 << 30,
            shift_policy: ShiftPolicy::ShadowPreRopeRing,
            fallback_policy: FallbackPolicy::AutoDemoteModeB,
            geometry: ModelGeometry {
                n_layer: raw.n_layer,
                n_head_kv: raw.n_head_kv,
                head_dim: raw.head_dim,
                page_tokens: raw.page_tokens,
                quant_type,
                rope_freq_base: raw.rope_freq_base,
                rope_freq_scale: raw.rope_freq_scale,
                rope_style: RopeStyle::NeoXHalfSplit,
            },
        };

        let Ok(allocator) = ThreeZoneAllocator::new(&rust_cfg) else {
            return MugenStatus::ErrInvalidConfig;
        };
        let Ok(rope_table) = RopeTable::new(
            allocator.total_window(),
            rust_cfg.geometry.head_dim,
            rust_cfg.geometry.rope_freq_base,
            rust_cfg.geometry.rope_freq_scale,
            rust_cfg.geometry.rope_style,
        ) else {
            return MugenStatus::ErrInvalidConfig;
        };

        let n_layer = usize::from(rust_cfg.geometry.n_layer);
        let engine = Box::new(MugenEngine {
            config: rust_cfg,
            allocator,
            rope_table,
            builtin_selector: BuiltinMinHashSelector::new(),
            external_vtable: None,
            ring_token_fifo: VecDeque::new(),
            tapped_layers: vec![false; n_layer],
            staged_ring_kv: HashMap::new(),
            staged_kv_bytes: 0,
            evicted_warm_kv: HashMap::new(),
            warm_pages_fifo: VecDeque::new(),
            warm_page_set: HashSet::new(),
            warm_kv_bytes: 0,
            page_tokens_store: HashMap::new(),
            last_ring_actions: Vec::new(),
            last_turn_mounts: Vec::new(),
            last_turn_synth_tokens: Vec::new(),
            tapped_tensors: 0,
            step_tick: 0,
        });

        unsafe {
            ptr::write(out_engine, Box::into_raw(engine));
        }
        MugenStatus::Ok
    })
}

/// Destroys a `MugenEngine` instance; safe no-op on null pointer.
///
/// # Safety
/// `engine` must be null or a pointer previously allocated by `mugen_engine_create`.
#[no_mangle]
pub unsafe extern "C" fn mugen_engine_destroy(engine: *mut MugenEngine) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !engine.is_null() {
            unsafe {
                drop(Box::from_raw(engine));
            }
        }
    }));
}

/// Updates Warm KV and Host Staging memory limits on `engine`, immediately demoting
/// oldest Warm KV pages to Cold Token Mode B if `warm_kv_bytes > max_warm_bytes` (`D25`, `D26`).
///
/// # Safety
/// `engine` must be a valid pointer returned by `mugen_engine_create`.
#[no_mangle]
pub unsafe extern "C" fn mugen_engine_set_memory_limits(
    engine: *mut MugenEngine,
    max_warm_bytes: u64,
    max_host_staging_bytes: u64,
) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let eng = unsafe { &mut *engine };
        if eng.staged_kv_bytes > max_host_staging_bytes {
            return MugenStatus::ErrCapacity;
        }
        eng.config.max_warm_bytes = max_warm_bytes;
        eng.config.max_host_staging_bytes = max_host_staging_bytes;
        eng.demote_oldest_warm_until(max_warm_bytes);
        MugenStatus::Ok
    })
}

/// Sets Zone 2's initial conversation logical position offset (e.g., matching the length of a
/// Zone 0 pinned prefix so `mugen_tap_pre_rope`, `mugen_step_ring`, `mugen_read_ring_kv`, and
/// eviction notifications share a single logical coordinate system, Devin `D24`).
///
/// Must be called before streaming tokens into Zone 2 (`ring_used == 0 && next_page_id == 0`).
///
/// # Safety
/// `engine` must be a valid pointer returned by `mugen_engine_create`.
#[no_mangle]
pub unsafe extern "C" fn mugen_set_ring_logical_start(
    engine: *mut MugenEngine,
    logical_start: u64,
) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let eng = unsafe { &mut *engine };
        if !eng.staged_ring_kv.is_empty() {
            return MugenStatus::ErrInvalidConfig;
        }
        match eng.allocator.set_ring_logical_start(logical_start) {
            Ok(()) => MugenStatus::Ok,
            Err(_) => MugenStatus::ErrInvalidConfig,
        }
    })
}

/// Pins `n_extra_tokens` into Zone 0 (on top of `sink_tokens`) and, if Zone 2 has not begun
/// streaming yet (`ring_used == 0 && next_page_id == 0`), aligns Zone 2's logical start to
/// `anchor_used` (`D24`).
///
/// # Safety
/// `engine` must be non-null; `out_slot_start` and `out_slot_end` may be null or valid pointers.
#[no_mangle]
pub unsafe extern "C" fn mugen_pin_anchor_tokens(
    engine: *mut MugenEngine,
    n_extra_tokens: u32,
    out_slot_start: *mut u32,
    out_slot_end: *mut u32,
) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let eng = unsafe { &mut *engine };
        let Ok((start, end)) = eng.allocator.pin_anchor_tokens(n_extra_tokens) else {
            return MugenStatus::ErrCapacity;
        };
        if eng.allocator.ring_used() == 0
            && eng.allocator.next_page_id() == 0
            && eng.staged_ring_kv.is_empty()
        {
            let _ = eng.allocator.set_ring_logical_start(u64::from(end));
        }
        if !out_slot_start.is_null() {
            unsafe {
                ptr::write(out_slot_start, start);
            }
        }
        if !out_slot_end.is_null() {
            unsafe {
                ptr::write(out_slot_end, end);
            }
        }
        MugenStatus::Ok
    })
}

/// Registers an external C-ABI selector vtable on `engine`.
///
/// # Safety
/// `engine` must be a valid pointer returned by `mugen_engine_create`.
#[no_mangle]
pub unsafe extern "C" fn mugen_engine_register_selector(
    engine: *mut MugenEngine,
    vtable: MugenSelectorVTable,
) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let eng = unsafe { &mut *engine };
        eng.external_vtable = Some(vtable);
        MugenStatus::Ok
    })
}

/// Hook 1: Captures and quantizes/stages Pre-RoPE `(K_pre, V)` into engine-owned buffers
/// within `max_host_staging_bytes` (`D10`, `D26`).
///
/// # Safety
/// `engine`, `k_pre_ptr`, and `v_ptr` must be valid non-null pointers for `n_floats` elements.
#[no_mangle]
pub unsafe extern "C" fn mugen_tap_pre_rope(
    engine: *mut MugenEngine,
    layer_idx: u16,
    logical_pos: u64,
    k_pre_ptr: *const f32,
    v_ptr: *const f32,
    n_floats: usize,
) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null() || k_pre_ptr.is_null() || v_ptr.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let eng = unsafe { &mut *engine };
        if layer_idx >= eng.config.geometry.n_layer {
            return MugenStatus::ErrInvalidConfig;
        }
        let per_tok = eng.config.geometry.elements_per_token_per_tensor();
        if per_tok == 0 || n_floats == 0 || n_floats % per_tok != 0 {
            return MugenStatus::ErrInvalidConfig;
        }

        let ring_start = eng.allocator.ring_logical_start();
        if logical_pos < ring_start {
            return MugenStatus::ErrInvalidConfig;
        }

        let batch_tokens = n_floats / per_tok;
        let max_stage_ahead =
            u64::from(eng.allocator.ring_used()) + u64::from(eng.config.w_ring).saturating_mul(2);
        let Some(end_logical) = logical_pos.checked_add(batch_tokens as u64) else {
            return MugenStatus::ErrCapacity;
        };
        if end_logical.saturating_sub(ring_start) > max_stage_ahead {
            return MugenStatus::ErrCapacity;
        }

        let k_slice = unsafe { slice::from_raw_parts(k_pre_ptr, n_floats) };
        let v_slice = unsafe { slice::from_raw_parts(v_ptr, n_floats) };
        if k_slice.iter().any(|x| !x.is_finite()) || v_slice.iter().any(|x| !x.is_finite()) {
            return MugenStatus::ErrCorrupt;
        }

        let quant = eng.config.geometry.quant_type;
        let quantize_per_token = per_tok % QUANT_GROUP_SIZE == 0;

        // Pre-compute byte delta & quantize transactionally before mutating engine state (`D23`, `D26`)
        let mut staged_batch = Vec::with_capacity(batch_tokens);
        let mut added_bytes = 0u64;
        let mut replaced_bytes = 0u64;

        for t in 0..batch_tokens {
            let pos = logical_pos + (t as u64);
            if let Some(existing) = eng.staged_ring_kv.get(&(layer_idx, pos)) {
                replaced_bytes = replaced_bytes.saturating_add(existing.resident_bytes());
            }

            let src_start = t * per_tok;
            let src_end = src_start + per_tok;
            let entry = if quantize_per_token {
                let Ok(kq) = quantize_tensor(&k_slice[src_start..src_end], quant) else {
                    return MugenStatus::ErrCorrupt;
                };
                let Ok(vq) = quantize_tensor(&v_slice[src_start..src_end], quant) else {
                    return MugenStatus::ErrCorrupt;
                };
                StagedTokenLayerKv {
                    k_pre: StagedTensorPayload::Quantized(kq.into_boxed_slice()),
                    v: StagedTensorPayload::Quantized(vq.into_boxed_slice()),
                }
            } else {
                StagedTokenLayerKv {
                    k_pre: StagedTensorPayload::Fp32(k_slice[src_start..src_end].into()),
                    v: StagedTensorPayload::Fp32(v_slice[src_start..src_end].into()),
                }
            };

            added_bytes = added_bytes.saturating_add(entry.resident_bytes());
            let next_total = eng
                .staged_kv_bytes
                .saturating_sub(replaced_bytes)
                .saturating_add(added_bytes);
            if next_total > eng.config.max_host_staging_bytes {
                return MugenStatus::ErrCapacity;
            }
            staged_batch.push((pos, entry));
        }

        eng.tapped_layers[usize::from(layer_idx)] = true;
        for (pos, entry) in staged_batch {
            let new_b = entry.resident_bytes();
            if let Some(old) = eng.staged_ring_kv.insert((layer_idx, pos), entry) {
                eng.staged_kv_bytes = eng.staged_kv_bytes.saturating_sub(old.resident_bytes());
            }
            eng.staged_kv_bytes = eng.staged_kv_bytes.saturating_add(new_b);
        }

        eng.tapped_tensors = eng.tapped_tensors.saturating_add(1);
        MugenStatus::Ok
    })
}

/// Hook 2: Transactionally steps Zone 2 Sliding Ring with `n_new_tokens`, pre-validating &
/// quantizing all evicted pages before mutating allocator/FIFO/staged state (`D23`), and
/// enforcing `max_warm_bytes` with automatic Cold Token demotion (`D25`).
///
/// # Safety
/// `engine` and `new_tokens` (when `n_new_tokens > 0`) must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn mugen_step_ring(
    engine: *mut MugenEngine,
    new_tokens: *const u32,
    n_new_tokens: u32,
    out_evicted_pages: *mut u32,
    out_shifted_tokens: *mut u32,
) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        if n_new_tokens > 0 && new_tokens.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let eng = unsafe { &mut *engine };
        let toks = if n_new_tokens > 0 {
            unsafe { slice::from_raw_parts(new_tokens, n_new_tokens as usize) }
        } else {
            &[]
        };

        // Phase 1: Simulate allocator step on a clone & pre-quantize all evicted pages non-destructively (`D23`)
        let mut next_allocator = eng.allocator.clone();
        let Ok(actions) = next_allocator.append_ring_tokens(n_new_tokens) else {
            return MugenStatus::ErrCapacity;
        };

        let page_len = usize::from(eng.config.geometry.page_tokens);
        let per_tok = eng.config.geometry.elements_per_token_per_tensor();
        let quant = eng.config.geometry.quant_type;
        let quantize_per_token = per_tok % QUANT_GROUP_SIZE == 0;
        let tok_q_bytes = if quantize_per_token {
            (per_tok / QUANT_GROUP_SIZE) * quant.bytes_per_group32()
        } else {
            0
        };

        let active_layers: Vec<u16> = eng
            .tapped_layers
            .iter()
            .enumerate()
            .filter_map(|(idx, &active)| if active { Some(idx as u16) } else { None })
            .collect();

        let mut prepared_evictions: HashMap<PageId, Vec<(u16, StoredLayerPageKv)>> = HashMap::new();

        for action in &actions {
            if let Zone2StepAction::EvictAndShift { evicted_pages, .. } = action {
                for ev in evicted_pages {
                    let mut layer_list = Vec::new();
                    for &layer_idx in &active_layers {
                        let mut any_tapped = false;
                        for tok_off in 0..page_len {
                            let pos = ev.logical_start + (tok_off as u64);
                            if eng.staged_ring_kv.contains_key(&(layer_idx, pos)) {
                                any_tapped = true;
                                break;
                            }
                        }
                        if !any_tapped {
                            continue;
                        }

                        let (k_q, v_q) = if quantize_per_token {
                            let total_q = page_len * tok_q_bytes;
                            let mut k_buf = vec![0u8; total_q];
                            let mut v_buf = vec![0u8; total_q];
                            for tok_off in 0..page_len {
                                let pos = ev.logical_start + (tok_off as u64);
                                if let Some(staged) = eng.staged_ring_kv.get(&(layer_idx, pos)) {
                                    let dst = tok_off * tok_q_bytes..(tok_off + 1) * tok_q_bytes;
                                    if let (
                                        StagedTensorPayload::Quantized(kb),
                                        StagedTensorPayload::Quantized(vb),
                                    ) = (&staged.k_pre, &staged.v)
                                    {
                                        k_buf[dst.clone()].copy_from_slice(kb);
                                        v_buf[dst].copy_from_slice(vb);
                                    }
                                }
                            }
                            (k_buf, v_buf)
                        } else {
                            let mut page_k_pre = vec![0.0_f32; page_len * per_tok];
                            let mut page_v = vec![0.0_f32; page_len * per_tok];
                            for tok_off in 0..page_len {
                                let pos = ev.logical_start + (tok_off as u64);
                                if let Some(staged) = eng.staged_ring_kv.get(&(layer_idx, pos)) {
                                    let dst = tok_off * per_tok..(tok_off + 1) * per_tok;
                                    if let (
                                        StagedTensorPayload::Fp32(kf),
                                        StagedTensorPayload::Fp32(vf),
                                    ) = (&staged.k_pre, &staged.v)
                                    {
                                        page_k_pre[dst.clone()].copy_from_slice(kf);
                                        page_v[dst].copy_from_slice(vf);
                                    }
                                }
                            }
                            let Ok(kq) = quantize_tensor(&page_k_pre, quant) else {
                                return MugenStatus::ErrCorrupt;
                            };
                            let Ok(vq) = quantize_tensor(&page_v, quant) else {
                                return MugenStatus::ErrCorrupt;
                            };
                            (kq, vq)
                        };

                        let k_crc = crc32c(&k_q);
                        let v_crc = crc32c(&v_q);
                        layer_list.push((
                            layer_idx,
                            StoredLayerPageKv {
                                k_pre_q: k_q.into_boxed_slice(),
                                k_crc32c: k_crc,
                                v_q: v_q.into_boxed_slice(),
                                v_crc32c: v_crc,
                            },
                        ));
                    }
                    prepared_evictions.insert(ev.page_id, layer_list);
                }
            }
        }

        // Phase 2: Infallible Commit (`allocator`, `staged_ring_kv`, `ring_token_fifo`, Warm/Cold store)
        eng.allocator = next_allocator;
        eng.last_ring_actions.clear();
        let mut tok_cursor = 0usize;
        let mut total_evicted = 0u32;
        let mut total_shifted = 0u32;
        let now_ts = SystemClock.now_unix_secs();
        let (z2_start, _) = eng.allocator.zone2_range();

        for action in actions {
            match action {
                Zone2StepAction::EvictAndShift {
                    evicted_pages,
                    shift_left_tokens,
                    remaining_src_start,
                    remaining_dst_start,
                    remaining_len,
                } => {
                    total_shifted = total_shifted.saturating_add(shift_left_tokens);
                    let first_ev_start = evicted_pages.first().map_or(0, |e| e.logical_start);
                    let first_ev_pid = evicted_pages.first().map_or(0, |e| e.page_id);

                    eng.last_ring_actions.push(MugenRingActionC {
                        kind: MugenRingActionKindC::EvictShift,
                        slot_start: z2_start,
                        n_tokens: shift_left_tokens,
                        shift_left_tokens,
                        remaining_src_start,
                        remaining_dst_start,
                        remaining_len,
                        logical_start: first_ev_start,
                        first_evicted_page_id: first_ev_pid,
                        n_evicted_pages: evicted_pages.len() as u32,
                    });

                    for ev in evicted_pages {
                        total_evicted = total_evicted.saturating_add(1);
                        for &layer_idx in &active_layers {
                            for tok_off in 0..page_len {
                                let pos = ev.logical_start + (tok_off as u64);
                                if let Some(removed) = eng.staged_ring_kv.remove(&(layer_idx, pos))
                                {
                                    eng.staged_kv_bytes = eng
                                        .staged_kv_bytes
                                        .saturating_sub(removed.resident_bytes());
                                }
                            }
                        }

                        let mut page_toks = Vec::with_capacity(page_len);
                        for _ in 0..page_len {
                            if let Some(t) = eng.ring_token_fifo.pop_front() {
                                page_toks.push(t);
                            }
                        }
                        eng.page_tokens_store
                            .insert(ev.page_id, page_toks.clone().into_boxed_slice());

                        let layer_artifacts =
                            prepared_evictions.remove(&ev.page_id).unwrap_or_default();
                        let page_warm_bytes: u64 =
                            layer_artifacts.iter().map(|(_, s)| s.payload_bytes()).sum();

                        let initial_tier = if page_warm_bytes == 0
                            || page_warm_bytes > eng.config.max_warm_bytes
                        {
                            TierState::ColdTok
                        } else {
                            let target = eng.config.max_warm_bytes.saturating_sub(page_warm_bytes);
                            eng.demote_oldest_warm_until(target);
                            for (layer_idx, stored) in layer_artifacts {
                                eng.evicted_warm_kv.insert((ev.page_id, layer_idx), stored);
                            }
                            eng.warm_kv_bytes = eng.warm_kv_bytes.saturating_add(page_warm_bytes);
                            eng.warm_pages_fifo.push_back((ev.page_id, page_warm_bytes));
                            eng.warm_page_set.insert(ev.page_id);
                            TierState::WarmKv
                        };

                        eng.builtin_selector.on_page_evicted(
                            ev.page_id,
                            &page_toks,
                            1.0,
                            initial_tier,
                            now_ts,
                        );
                        if let Some(vt) = eng.external_vtable {
                            if let Some(cb) = vt.on_page_evicted {
                                let _ = unsafe {
                                    cb(
                                        vt.user_ctx,
                                        ev.page_id,
                                        ev.logical_start,
                                        page_toks.as_ptr(),
                                        page_toks.len() as u32,
                                        ptr::null(),
                                        0,
                                        now_ts,
                                    )
                                };
                            }
                        }
                    }
                }
                Zone2StepAction::WriteSlots {
                    slot_start,
                    n_tokens,
                    logical_start,
                } => {
                    eng.last_ring_actions.push(MugenRingActionC {
                        kind: MugenRingActionKindC::WriteSlots,
                        slot_start,
                        n_tokens,
                        shift_left_tokens: 0,
                        remaining_src_start: 0,
                        remaining_dst_start: 0,
                        remaining_len: 0,
                        logical_start,
                        first_evicted_page_id: 0,
                        n_evicted_pages: 0,
                    });

                    let end = (tok_cursor + n_tokens as usize).min(toks.len());
                    for &t in &toks[tok_cursor..end] {
                        eng.ring_token_fifo.push_back(t);
                    }
                    tok_cursor = end;
                }
            }
        }

        if !out_evicted_pages.is_null() {
            unsafe {
                ptr::write(out_evicted_pages, total_evicted);
            }
        }
        if !out_shifted_tokens.is_null() {
            unsafe {
                ptr::write(out_shifted_tokens, total_shifted);
            }
        }
        MugenStatus::Ok
    })
}

/// Copies out the ordered sequence of `EvictShift` and `WriteSlots` actions emitted by the
/// most recent `mugen_step_ring` call using `ptr::copy_nonoverlapping` so uninitialized C
/// output buffers never trigger Rust slice UB (`D12`, `D27`).
///
/// # Safety
/// `engine` and `out_count` must be non-null; if `max_actions > 0`, `out_actions` must be
/// writable for `max_actions` elements (may be uninitialized).
#[no_mangle]
pub unsafe extern "C" fn mugen_get_last_ring_actions(
    engine: *const MugenEngine,
    out_actions: *mut MugenRingActionC,
    max_actions: u32,
    out_count: *mut u32,
) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null() || out_count.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        if max_actions > 0 && out_actions.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let eng = unsafe { &*engine };
        let total = eng.last_ring_actions.len();
        unsafe {
            ptr::write(out_count, total as u32);
        }
        if max_actions == 0 {
            return MugenStatus::Ok;
        }
        if total > max_actions as usize {
            return MugenStatus::ErrCapacity;
        }
        if total > 0 {
            unsafe {
                ptr::copy_nonoverlapping(eng.last_ring_actions.as_ptr(), out_actions, total);
            }
        }
        MugenStatus::Ok
    })
}

/// Derives and copies out the active Zone 2 token's RoPE-rotated `K` (at current shifted
/// physical slot `w_pin + w_swap + ring_offset`) and `V` for `layer_idx` into raw pointers
/// (`D10`, `D12`, `D26`, `D27`).
///
/// # Safety
/// `engine`, `out_k_rot`, and `out_v` must be valid writable pointers for `n_floats` elements
/// (may be uninitialized).
#[no_mangle]
pub unsafe extern "C" fn mugen_read_ring_kv(
    engine: *const MugenEngine,
    layer_idx: u16,
    ring_offset: u32,
    out_k_rot: *mut f32,
    out_v: *mut f32,
    n_floats: usize,
) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null() || out_k_rot.is_null() || out_v.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let eng = unsafe { &*engine };
        if layer_idx >= eng.config.geometry.n_layer || ring_offset >= eng.allocator.ring_used() {
            return MugenStatus::ErrInvalidConfig;
        }
        let per_tok = eng.config.geometry.elements_per_token_per_tensor();
        if n_floats != per_tok {
            return MugenStatus::ErrInvalidConfig;
        }
        let logical_pos = eng.allocator.ring_logical_start() + u64::from(ring_offset);
        let Some(entry) = eng.staged_ring_kv.get(&(layer_idx, logical_pos)) else {
            return MugenStatus::ErrCorrupt;
        };

        let quant = eng.config.geometry.quant_type;
        let mut k_buf = vec![0.0_f32; n_floats];
        let mut v_buf = vec![0.0_f32; n_floats];

        match &entry.k_pre {
            StagedTensorPayload::Quantized(qb) => {
                if dequantize_tensor(qb, n_floats, quant, &mut k_buf).is_err() {
                    return MugenStatus::ErrCorrupt;
                }
            }
            StagedTensorPayload::Fp32(fb) => k_buf.copy_from_slice(fb),
        }
        match &entry.v {
            StagedTensorPayload::Quantized(qb) => {
                if dequantize_tensor(qb, n_floats, quant, &mut v_buf).is_err() {
                    return MugenStatus::ErrCorrupt;
                }
            }
            StagedTensorPayload::Fp32(fb) => v_buf.copy_from_slice(fb),
        }

        let (z2_start, _) = eng.allocator.zone2_range();
        let phys_slot = z2_start + ring_offset;
        if eng
            .rope_table
            .apply_in_place(&mut k_buf, eng.config.geometry.n_head_kv, phys_slot)
            .is_err()
        {
            return MugenStatus::ErrInternal;
        }

        unsafe {
            ptr::copy_nonoverlapping(k_buf.as_ptr(), out_k_rot, n_floats);
            ptr::copy_nonoverlapping(v_buf.as_ptr(), out_v, n_floats);
        }
        MugenStatus::Ok
    })
}

/// Hook 3: Selects & packs Mode A (Direct KV) + Mode B (Token Mini-Prefill) into Zone 1,
/// automatically demoting Cold/evicted-KV pages to Mode B `SynthSpan` (`D25`).
///
/// # Safety
/// `engine`, `latest_tokens` (when `n_tokens > 0`), and `out_plan` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn mugen_prepare_turn_or_stream(
    engine: *mut MugenEngine,
    latest_tokens: *const u32,
    n_tokens: u32,
    out_plan: *mut MugenTurnPlanC,
) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null() || out_plan.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        if n_tokens > 0 && latest_tokens.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let eng = unsafe { &mut *engine };
        let query = if n_tokens > 0 {
            unsafe { slice::from_raw_parts(latest_tokens, n_tokens as usize) }
        } else {
            &[]
        };

        eng.step_tick = eng.step_tick.saturating_add(1);
        let now_ts = SystemClock.now_unix_secs();
        let max_cands = 64usize;

        let raw_candidates: Vec<MountCandidate> = if let Some(vt) = eng.external_vtable {
            if let Some(sel_cb) = vt.select_mounts {
                let mut raw_buf = vec![
                    MugenMountCandidateC {
                        kind: MugenCandidateKind::RawPage,
                        page_id: 0,
                        synth_tokens: ptr::null(),
                        n_tokens: 0,
                        score: 0.0,
                    };
                    max_cands
                ];
                let mut out_count = 0u32;
                let rc = unsafe {
                    sel_cb(
                        vt.user_ctx,
                        query.as_ptr(),
                        n_tokens,
                        eng.config.w_swap,
                        raw_buf.as_mut_ptr(),
                        max_cands as u32,
                        &mut out_count,
                    )
                };
                if rc == 0 {
                    let count = (out_count as usize).min(max_cands);
                    let mut parsed = Vec::with_capacity(count);
                    for item in &raw_buf[..count] {
                        match item.kind {
                            MugenCandidateKind::RawPage => {
                                parsed.push(MountCandidate::RawPage {
                                    page_id: item.page_id,
                                    score: item.score,
                                });
                            }
                            MugenCandidateKind::SynthSpan => {
                                if !item.synth_tokens.is_null() && item.n_tokens > 0 {
                                    let span = unsafe {
                                        slice::from_raw_parts(
                                            item.synth_tokens,
                                            item.n_tokens as usize,
                                        )
                                    };
                                    parsed.push(MountCandidate::SynthSpan {
                                        tokens: span.to_vec(),
                                        score: item.score,
                                    });
                                }
                            }
                        }
                    }
                    let max_known = eng.allocator.next_page_id().checked_sub(1);
                    sanitize_plugin_candidates(
                        parsed,
                        SanitizeConfig {
                            max_candidates: max_cands,
                            known_max_page_id: max_known,
                            strict_plugin_mode: false,
                        },
                    )
                    .unwrap_or_default()
                } else {
                    eng.builtin_selector.select(query, 16, now_ts)
                }
            } else {
                eng.builtin_selector.select(query, 16, now_ts)
            }
        } else {
            eng.builtin_selector.select(query, 16, now_ts)
        };

        // Auto-demote any RawPage candidate whose Warm KV is absent/demoted to Mode B SynthSpan (`D25`)
        let any_warm_kv_recorded = eng.tapped_layers.iter().any(|&b| b);
        let candidates: Vec<MountCandidate> = raw_candidates
            .into_iter()
            .filter_map(|c| match c {
                MountCandidate::RawPage { page_id, score }
                    if any_warm_kv_recorded && !eng.warm_page_set.contains(&page_id) =>
                {
                    eng.page_tokens_store
                        .get(&page_id)
                        .filter(|toks| !toks.is_empty())
                        .map(|toks| MountCandidate::SynthSpan {
                            tokens: toks.to_vec(),
                            score,
                        })
                }
                other => Some(other),
            })
            .collect();

        let Ok(packed) = pack_hybrid_budget(
            &candidates,
            eng.config.w_swap,
            eng.config.geometry.page_tokens,
        ) else {
            return MugenStatus::ErrInternal;
        };

        let synth_len = packed.synth_tokens.len() as u32;
        let Ok(mount_plan) =
            eng.allocator
                .plan_zone1_mount(&packed.raw_pages, synth_len, eng.step_tick)
        else {
            return MugenStatus::ErrCapacity;
        };

        let page_tokens_u32 = u32::from(eng.config.geometry.page_tokens);
        eng.last_turn_mounts = mount_plan
            .mounted_pages
            .iter()
            .map(|&(page_id, slot_start)| {
                let is_reused = u8::from(mount_plan.reused_pages.contains(&(page_id, slot_start)));
                MugenPageMountC {
                    page_id,
                    slot_start,
                    n_tokens: page_tokens_u32,
                    is_reused,
                }
            })
            .collect();
        eng.last_turn_synth_tokens = packed.synth_tokens;

        let (prefill_slot_start, n_prefill_tokens) = match mount_plan.synth_slot_range {
            Some((s, e)) => (s, e - s),
            None => (eng.config.w_pin + mount_plan.zone1_used, 0),
        };

        unsafe {
            ptr::write(
                out_plan,
                MugenTurnPlanC {
                    n_reused_pages: mount_plan.reused_pages.len() as u32,
                    n_dma_pages: mount_plan.dma_load_pages.len() as u32,
                    prefill_slot_start,
                    n_prefill_tokens,
                },
            );
        }

        MugenStatus::Ok
    })
}

/// Copies out the Zone 1 `(page_id, slot_start, n_tokens, is_reused)` mount assignments from
/// the most recent `mugen_prepare_turn_or_stream` call using `ptr::copy_nonoverlapping` (`D11`, `D27`).
///
/// # Safety
/// `engine` and `out_count` must be non-null; if `max_mounts > 0`, `out_mounts` must be writable
/// for `max_mounts` elements (may be uninitialized).
#[no_mangle]
pub unsafe extern "C" fn mugen_get_turn_mounts(
    engine: *const MugenEngine,
    out_mounts: *mut MugenPageMountC,
    max_mounts: u32,
    out_count: *mut u32,
) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null() || out_count.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        if max_mounts > 0 && out_mounts.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let eng = unsafe { &*engine };
        let total = eng.last_turn_mounts.len();
        unsafe {
            ptr::write(out_count, total as u32);
        }
        if max_mounts == 0 {
            return MugenStatus::Ok;
        }
        if total > max_mounts as usize {
            return MugenStatus::ErrCapacity;
        }
        if total > 0 {
            unsafe {
                ptr::copy_nonoverlapping(eng.last_turn_mounts.as_ptr(), out_mounts, total);
            }
        }
        MugenStatus::Ok
    })
}

/// Copies out the packed Mode B synthetic token IDs to prefill into
/// `[prefill_slot_start, prefill_slot_start + n_prefill_tokens)` (`D11`, `D27`).
///
/// # Safety
/// `engine` and `out_count` must be non-null; if `max_tokens > 0`, `out_tokens` must be writable
/// for `max_tokens` elements (may be uninitialized).
#[no_mangle]
pub unsafe extern "C" fn mugen_get_turn_synth_tokens(
    engine: *const MugenEngine,
    out_tokens: *mut u32,
    max_tokens: u32,
    out_count: *mut u32,
) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null() || out_count.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        if max_tokens > 0 && out_tokens.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let eng = unsafe { &*engine };
        let total = eng.last_turn_synth_tokens.len();
        unsafe {
            ptr::write(out_count, total as u32);
        }
        if max_tokens == 0 {
            return MugenStatus::Ok;
        }
        if total > max_tokens as usize {
            return MugenStatus::ErrCapacity;
        }
        if total > 0 {
            unsafe {
                ptr::copy_nonoverlapping(eng.last_turn_synth_tokens.as_ptr(), out_tokens, total);
            }
        }
        MugenStatus::Ok
    })
}

/// Materializes a Zone 1 mounted page's `(K, V)` for `layer_idx` inside initialized scratch
/// buffers (verifying CRC32C, dequantizing stored `(K_pre, V)`, and applying vectorized
/// `Re-RoPE` at `slot_start`), then copies the result to raw C output pointers (`D11`, `D27`).
///
/// # Safety
/// `engine`, `out_k_rot`, and `out_v` must be valid writable pointers for `n_floats` elements
/// (may be uninitialized).
#[no_mangle]
pub unsafe extern "C" fn mugen_materialize_mounted_page_kv(
    engine: *mut MugenEngine,
    page_id: u64,
    layer_idx: u16,
    out_k_rot: *mut f32,
    out_v: *mut f32,
    n_floats: usize,
) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null() || out_k_rot.is_null() || out_v.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let eng = unsafe { &mut *engine };
        if layer_idx >= eng.config.geometry.n_layer {
            return MugenStatus::ErrInvalidConfig;
        }
        let page_tokens = eng.config.geometry.page_tokens;
        let per_tok = eng.config.geometry.elements_per_token_per_tensor();
        let expected_floats = usize::from(page_tokens) * per_tok;
        if n_floats != expected_floats {
            return MugenStatus::ErrInvalidConfig;
        }

        let Some(&(_, slot_start)) = eng
            .allocator
            .mounted_pages()
            .iter()
            .find(|&&(pid, _)| pid == page_id)
        else {
            return MugenStatus::ErrInvalidConfig;
        };

        let Some(stored) = eng.evicted_warm_kv.get(&(page_id, layer_idx)) else {
            return MugenStatus::ErrCorrupt;
        };
        if crc32c(&stored.k_pre_q) != stored.k_crc32c || crc32c(&stored.v_q) != stored.v_crc32c {
            return MugenStatus::ErrCorrupt;
        }

        let quant = eng.config.geometry.quant_type;
        let mut k_buf = vec![0.0_f32; n_floats];
        let mut v_buf = vec![0.0_f32; n_floats];

        if dequantize_tensor(&stored.k_pre_q, n_floats, quant, &mut k_buf).is_err() {
            return MugenStatus::ErrCorrupt;
        }
        if dequantize_tensor(&stored.v_q, n_floats, quant, &mut v_buf).is_err() {
            return MugenStatus::ErrCorrupt;
        }
        if eng
            .rope_table
            .apply_page_in_place(
                &mut k_buf,
                page_tokens,
                eng.config.geometry.n_head_kv,
                slot_start,
            )
            .is_err()
        {
            return MugenStatus::ErrInternal;
        }

        unsafe {
            ptr::copy_nonoverlapping(k_buf.as_ptr(), out_k_rot, n_floats);
            ptr::copy_nonoverlapping(v_buf.as_ptr(), out_v, n_floats);
        }

        MugenStatus::Ok
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mugen_core::quant::cosine_similarity;
    use std::mem::MaybeUninit;

    static SYNTH_SAMPLE: [u32; 4] = [9001, 9002, 9003, 9004];

    unsafe extern "C" fn mock_on_evict(
        user_ctx: *mut c_void,
        _page_id: u64,
        logical_pos_start: u64,
        _token_ids: *const u32,
        _n_tokens: u32,
        _utf8_text: *const c_char,
        _utf8_len: usize,
        _unix_ts: i64,
    ) -> i32 {
        if !user_ctx.is_null() {
            let state = unsafe { &mut *(user_ctx as *mut (u32, u64)) };
            state.0 += 1;
            state.1 = logical_pos_start;
        }
        0
    }

    unsafe extern "C" fn mock_select(
        _user_ctx: *mut c_void,
        _query_tokens: *const u32,
        _n_query_tokens: u32,
        _swap_budget_tokens: u32,
        out_candidates: *mut MugenMountCandidateC,
        max_candidates: u32,
        out_count: *mut u32,
    ) -> i32 {
        if max_candidates >= 2 {
            unsafe {
                ptr::write(
                    out_candidates.add(0),
                    MugenMountCandidateC {
                        kind: MugenCandidateKind::RawPage,
                        page_id: 0,
                        synth_tokens: ptr::null(),
                        n_tokens: 0,
                        score: 0.95,
                    },
                );
                ptr::write(
                    out_candidates.add(1),
                    MugenMountCandidateC {
                        kind: MugenCandidateKind::SynthSpan,
                        page_id: 0,
                        synth_tokens: SYNTH_SAMPLE.as_ptr(),
                        n_tokens: 4,
                        score: 0.85,
                    },
                );
                ptr::write(out_count, 2);
            }
        }
        0
    }

    #[test]
    fn staged_kv_uninit_outputs_shifts_and_remounts_with_rerope() {
        unsafe {
            assert_eq!(
                mugen_default_config(ptr::null_mut()),
                MugenStatus::ErrNullPtr
            );
            mugen_engine_destroy(ptr::null_mut());

            let mut cfg_uninit = MaybeUninit::<MugenConfigC>::uninit();
            assert_eq!(
                mugen_default_config(cfg_uninit.as_mut_ptr()),
                MugenStatus::Ok
            );
            let mut cfg = cfg_uninit.assume_init();
            cfg.n_layer = 2;
            cfg.n_head_kv = 2;
            cfg.head_dim = 32;
            cfg.page_tokens = 32;
            cfg.w_pin = 64;
            cfg.w_swap = 128;
            cfg.w_ring = 64;
            cfg.evict_batch_pages = 1;

            let per_tok = usize::from(cfg.n_head_kv) * usize::from(cfg.head_dim);
            let page_floats = usize::from(cfg.page_tokens) * per_tok;

            let mut eng: *mut MugenEngine = ptr::null_mut();
            assert_eq!(mugen_engine_create(&cfg, &mut eng), MugenStatus::Ok);
            assert!(!eng.is_null());

            let mut evict_state: (u32, u64) = (0, u64::MAX);
            let vtable = MugenSelectorVTable {
                user_ctx: (&mut evict_state as *mut (u32, u64)).cast::<c_void>(),
                on_page_evicted: Some(mock_on_evict),
                select_mounts: Some(mock_select),
            };
            assert_eq!(mugen_engine_register_selector(eng, vtable), MugenStatus::Ok);

            let mut ref_k_all = vec![0.0_f32; 96 * per_tok];
            let mut ref_v_all = vec![0.0_f32; 96 * per_tok];
            for i in 0..ref_k_all.len() {
                ref_k_all[i] = ((i * 7 + 3) as f32 * 0.031).sin();
                ref_v_all[i] = ((i * 11 + 5) as f32 * 0.029).cos();
            }

            let mut scratch_k = vec![0.0_f32; 32 * per_tok];
            let mut scratch_v = vec![0.0_f32; 32 * per_tok];
            for chunk_idx in 0..3usize {
                let start = chunk_idx * 32 * per_tok;
                let end = start + 32 * per_tok;
                scratch_k.copy_from_slice(&ref_k_all[start..end]);
                scratch_v.copy_from_slice(&ref_v_all[start..end]);
                assert_eq!(
                    mugen_tap_pre_rope(
                        eng,
                        0,
                        (chunk_idx * 32) as u64,
                        scratch_k.as_ptr(),
                        scratch_v.as_ptr(),
                        scratch_k.len(),
                    ),
                    MugenStatus::Ok
                );
                scratch_k.fill(f32::NAN);
                scratch_v.fill(f32::NAN);
            }

            let stream: Vec<u32> = (0..96).collect();
            let mut evicted = 0u32;
            let mut shifted = 0u32;
            assert_eq!(
                mugen_step_ring(
                    eng,
                    stream.as_ptr(),
                    stream.len() as u32,
                    &mut evicted,
                    &mut shifted
                ),
                MugenStatus::Ok
            );
            assert_eq!(evicted, 1);
            assert_eq!(evict_state, (1, 0));
            assert_eq!(shifted, 32);

            // D27 verification: pass genuinely uninitialized MaybeUninit buffers to every output API
            let mut actions_uninit = [MaybeUninit::<MugenRingActionC>::uninit(); 8];
            let mut act_count = 0u32;
            assert_eq!(
                mugen_get_last_ring_actions(
                    eng,
                    actions_uninit.as_mut_ptr().cast::<MugenRingActionC>(),
                    8,
                    &mut act_count
                ),
                MugenStatus::Ok
            );
            assert_eq!(act_count, 3);
            let a1 = actions_uninit[1].assume_init();
            assert_eq!(a1.kind, MugenRingActionKindC::EvictShift);
            assert_eq!(a1.shift_left_tokens, 32);
            assert_eq!(a1.remaining_dst_start, 192);

            let rope_ref = RopeTable::new(
                cfg.w_pin + cfg.w_swap + cfg.w_ring,
                cfg.head_dim,
                cfg.rope_freq_base,
                cfg.rope_freq_scale,
                RopeStyle::NeoXHalfSplit,
            )
            .unwrap();
            let mut expected_tok32_k = ref_k_all[32 * per_tok..33 * per_tok].to_vec();
            rope_ref
                .apply_in_place(&mut expected_tok32_k, cfg.n_head_kv, 192)
                .unwrap();

            let mut ring_k_uninit: Vec<MaybeUninit<f32>> = vec![MaybeUninit::uninit(); per_tok];
            let mut ring_v_uninit: Vec<MaybeUninit<f32>> = vec![MaybeUninit::uninit(); per_tok];
            assert_eq!(
                mugen_read_ring_kv(
                    eng,
                    0,
                    0,
                    ring_k_uninit.as_mut_ptr().cast::<f32>(),
                    ring_v_uninit.as_mut_ptr().cast::<f32>(),
                    per_tok
                ),
                MugenStatus::Ok
            );
            let ring_k: Vec<f32> = ring_k_uninit.into_iter().map(|x| x.assume_init()).collect();
            let ring_v: Vec<f32> = ring_v_uninit.into_iter().map(|x| x.assume_init()).collect();
            assert!(cosine_similarity(&ring_k, &expected_tok32_k) > 0.99);
            assert!(cosine_similarity(&ring_v, &ref_v_all[32 * per_tok..33 * per_tok]) > 0.99);

            let q = [10u32, 11, 12];
            let mut plan1 = MugenTurnPlanC::default();
            assert_eq!(
                mugen_prepare_turn_or_stream(eng, q.as_ptr(), q.len() as u32, &mut plan1),
                MugenStatus::Ok
            );
            assert_eq!(plan1.n_dma_pages, 1);

            let mut mounts_uninit = [MaybeUninit::<MugenPageMountC>::uninit(); 4];
            let mut mount_count = 0u32;
            assert_eq!(
                mugen_get_turn_mounts(
                    eng,
                    mounts_uninit.as_mut_ptr().cast::<MugenPageMountC>(),
                    4,
                    &mut mount_count
                ),
                MugenStatus::Ok
            );
            assert_eq!(mount_count, 1);
            let m0 = mounts_uninit[0].assume_init();
            assert_eq!(m0.page_id, 0);
            assert_eq!(m0.slot_start, 64);
            assert_eq!(m0.is_reused, 0);

            let mut synth_uninit = [MaybeUninit::<u32>::uninit(); 8];
            let mut synth_count = 0u32;
            assert_eq!(
                mugen_get_turn_synth_tokens(
                    eng,
                    synth_uninit.as_mut_ptr().cast::<u32>(),
                    8,
                    &mut synth_count
                ),
                MugenStatus::Ok
            );
            assert_eq!(synth_count, 4);

            let mut mat_k_uninit: Vec<MaybeUninit<f32>> = vec![MaybeUninit::uninit(); page_floats];
            let mut mat_v_uninit: Vec<MaybeUninit<f32>> = vec![MaybeUninit::uninit(); page_floats];
            assert_eq!(
                mugen_materialize_mounted_page_kv(
                    eng,
                    0,
                    0,
                    mat_k_uninit.as_mut_ptr().cast::<f32>(),
                    mat_v_uninit.as_mut_ptr().cast::<f32>(),
                    page_floats
                ),
                MugenStatus::Ok
            );
            let mat_k: Vec<f32> = mat_k_uninit.into_iter().map(|x| x.assume_init()).collect();
            let mut expected_page0_k = ref_k_all[..page_floats].to_vec();
            rope_ref
                .apply_page_in_place(&mut expected_page0_k, cfg.page_tokens, cfg.n_head_kv, 64)
                .unwrap();
            assert!(cosine_similarity(&mat_k, &expected_page0_k) > 0.99);

            mugen_engine_destroy(eng);
        }
    }

    #[test]
    fn pinned_prefix_alignment_transactional_quant_failure_and_bounded_warm_demotion() {
        unsafe {
            let mut cfg = std::mem::zeroed::<MugenConfigC>();
            assert_eq!(mugen_default_config(&mut cfg), MugenStatus::Ok);
            cfg.n_layer = 1;
            cfg.n_head_kv = 1;
            cfg.head_dim = 32;
            cfg.page_tokens = 32;
            cfg.quant_type = QuantType::Fp16 as u8;
            cfg.sink_tokens = 4;
            cfg.w_pin = 64;
            cfg.w_swap = 32;
            cfg.w_ring = 32;
            cfg.evict_batch_pages = 1;

            let mut eng: *mut MugenEngine = ptr::null_mut();
            assert_eq!(mugen_engine_create(&cfg, &mut eng), MugenStatus::Ok);

            let mut evict_state: (u32, u64) = (0, 0);
            assert_eq!(
                mugen_engine_register_selector(
                    eng,
                    MugenSelectorVTable {
                        user_ctx: (&mut evict_state as *mut (u32, u64)).cast::<c_void>(),
                        on_page_evicted: Some(mock_on_evict),
                        select_mounts: None,
                    }
                ),
                MugenStatus::Ok
            );

            // 1. Devin D24: Pin 12 more prefix tokens on top of 4 sink_tokens -> total pinned prefix = 16!
            let mut p0 = 0u32;
            let mut p1 = 0u32;
            assert_eq!(
                mugen_pin_anchor_tokens(eng, 12, &mut p0, &mut p1),
                MugenStatus::Ok
            );
            assert_eq!((p0, p1), (4, 16));
            assert_eq!((*eng).allocator.ring_logical_start(), 16);

            // 2. Devin D23: Partial-batch Fp16 overflow (token 0 valid 0.5, token 15 invalid 70_000.0)
            //    rejects transactionally at tap time with 0 leaked staged bytes!
            let mut bad_k = vec![0.5_f32; 32 * 32];
            bad_k[15 * 32] = 70_000.0_f32;
            let ok_v = vec![0.25_f32; 32 * 32];
            assert_eq!(
                mugen_tap_pre_rope(eng, 0, 16, bad_k.as_ptr(), ok_v.as_ptr(), bad_k.len()),
                MugenStatus::ErrCorrupt
            );
            assert_eq!((*eng).staged_ring_kv.len(), 0);
            assert_eq!((*eng).staged_kv_bytes, 0);

            // Tap valid 32 tokens starting at conversation logical position 16
            let good_k = vec![0.5_f32; 32 * 32];
            assert_eq!(
                mugen_tap_pre_rope(eng, 0, 16, good_k.as_ptr(), ok_v.as_ptr(), good_k.len()),
                MugenStatus::Ok
            );
            let first_batch: Vec<u32> = (16..48).collect();
            let mut ev = 0u32;
            let mut sh = 0u32;
            assert_eq!(
                mugen_step_ring(eng, first_batch.as_ptr(), 32, &mut ev, &mut sh),
                MugenStatus::Ok
            );
            assert_eq!(ev, 0);

            // Ring offset 0 reads logical_pos 16 cleanly!
            let mut rk = [0.0_f32; 32];
            let mut rv = [0.0_f32; 32];
            assert_eq!(
                mugen_read_ring_kv(eng, 0, 0, rk.as_mut_ptr(), rv.as_mut_ptr(), 32),
                MugenStatus::Ok
            );
            assert!((rv[0] - 0.25).abs() < 1e-3);

            // Evict page 0 -> callback receives logical_pos_start == 16!
            let next_batch: Vec<u32> = (48..80).collect();
            assert_eq!(
                mugen_tap_pre_rope(eng, 0, 48, good_k.as_ptr(), ok_v.as_ptr(), good_k.len()),
                MugenStatus::Ok
            );
            assert_eq!(
                mugen_step_ring(eng, next_batch.as_ptr(), 32, &mut ev, &mut sh),
                MugenStatus::Ok
            );
            assert_eq!(ev, 1);
            assert_eq!(evict_state, (1, 16));

            // 3. Devin D25 & D26: 1 page of Fp16 (32 * 32 * 2 tensors * 2 bytes) = 4096 bytes.
            //    Cap Warm KV to 4096 bytes (1 page max) and Host Staging to 32 KiB!
            assert_eq!(
                mugen_engine_set_memory_limits(eng, 4096, 32 * 1024),
                MugenStatus::Ok
            );
            assert!((*eng).warm_kv_bytes <= 4096);

            // Exceeding max_host_staging_bytes fails closed with ErrCapacity
            assert_eq!(
                mugen_engine_set_memory_limits(eng, 4096, 16),
                MugenStatus::ErrCapacity
            );

            // Evict 3 more pages -> warm_kv_bytes never exceeds 4096, and page 0 auto-demotes to Mode B ColdTok!
            for p in 2..5u64 {
                let l_start = 16 + p * 32;
                assert_eq!(
                    mugen_tap_pre_rope(
                        eng,
                        0,
                        l_start,
                        good_k.as_ptr(),
                        ok_v.as_ptr(),
                        good_k.len()
                    ),
                    MugenStatus::Ok
                );
                let toks: Vec<u32> = ((p as u32) * 100..(p as u32) * 100 + 32).collect();
                assert_eq!(
                    mugen_step_ring(eng, toks.as_ptr(), 32, &mut ev, &mut sh),
                    MugenStatus::Ok
                );
                assert!((*eng).warm_kv_bytes <= 4096);
            }

            // Query tokens from demoted page 0 (16..48) -> builtin selector returns Mode B SynthSpan!
            let q0: Vec<u32> = (16..24).collect();
            let mut plan = MugenTurnPlanC::default();
            assert_eq!(
                mugen_prepare_turn_or_stream(eng, q0.as_ptr(), q0.len() as u32, &mut plan),
                MugenStatus::Ok
            );
            assert_eq!(plan.n_dma_pages, 0);
            assert_eq!(plan.n_prefill_tokens, 32);
            let mut recovered_toks = [0u32; 32];
            let mut recovered_len = 0u32;
            assert_eq!(
                mugen_get_turn_synth_tokens(
                    eng,
                    recovered_toks.as_mut_ptr(),
                    32,
                    &mut recovered_len
                ),
                MugenStatus::Ok
            );
            assert_eq!(recovered_len, 32);
            let expected_p0: Vec<u32> = (16..48).collect();
            assert_eq!(&recovered_toks[..], expected_p0.as_slice());

            mugen_engine_destroy(eng);
        }
    }
}
