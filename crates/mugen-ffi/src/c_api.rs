//! C11 FFI entrypoints with `catch_unwind` panic guards, out-of-core SSD `DiskSessionStore`
//! persistence, bounded quantized `(K_pre, V)` staging, transactional eviction, streaming
//! `<think>` / delimiter repack triggers, and zero-UB raw pointer output writes.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::{c_char, c_void, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::ptr;
use std::slice;

use mugen_core::allocator::{ThreeZoneAllocator, Zone2StepAction};
use mugen_core::config::{Clock, FallbackPolicy, MugenConfig, SystemClock};
use mugen_core::error::MugenError;
use mugen_core::key_sketch::{
    compute_dual_pooled_page_sketch, compute_query_probe_sketch, select_retrieval_layers,
    RunningKeyCenter,
};
use mugen_core::manifest::crc32c;
use mugen_core::packer::{
    pack_hybrid_budget, pack_hybrid_budget_with_micro_anchors, sanitize_plugin_candidates,
    select_top_pages_with_supersession, MicroAnchorCandidate, RepackTriggerReason, SanitizeConfig,
    StreamRepackGate, DEFAULT_SUPERSESSION_TIE_EPS,
};
use mugen_core::quant::{dequantize_tensor, quantize_tensor};
use mugen_core::rollup_cow::{
    is_high_entropy_global_query, RollupEngine, SalientIdfRollupSummarizer,
};
use mugen_core::rope::LazyRopeRotator;
use mugen_core::selector::{BuiltinMinHashSelector, PageSelector, SelectorConfig};
use mugen_core::session::assemble_valid_utf8_with_carry;
use mugen_core::types::{
    ModelGeometry, MountCandidate, PageId, QuantType, RopeStyle, ShiftPolicy, TierState, TokenId,
    QUANT_GROUP_SIZE,
};

use crate::session::{DiskSessionStore, EvictedPageInput};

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
    /// Raw `u32` matching `mugen_candidate_kind_t` in `include/mugen.h` so an untrusted C plugin
    /// returning an out-of-range discriminant can never trigger Rust enum-discriminant UB.
    pub kind: u32,
    pub page_id: u64,
    pub synth_tokens: *const u32,
    pub n_tokens: u32,
    pub score: f32,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(
    std::mem::size_of::<MugenMountCandidateC>() == std::mem::size_of::<MugenCandidateKind>() + 28
);
#[cfg(target_pointer_width = "32")]
const _: () = assert!(
    std::mem::size_of::<MugenMountCandidateC>() >= std::mem::size_of::<MugenCandidateKind>() + 20
);

/// Validates an incoming FFI raw pointer and element count before constructing a Rust slice,
/// preventing null, misaligned, or `> isize::MAX` byte-length UB (#166).
#[inline]
unsafe fn ffi_try_slice<'a, T>(
    ptr: *const T,
    len: usize,
) -> std::result::Result<&'a [T], MugenStatus> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(MugenStatus::ErrNullPtr);
    }
    if !ptr.is_aligned() {
        return Err(MugenStatus::ErrInvalidConfig);
    }
    let Some(byte_len) = len.checked_mul(std::mem::size_of::<T>()) else {
        return Err(MugenStatus::ErrCapacity);
    };
    if byte_len > isize::MAX as usize {
        return Err(MugenStatus::ErrCapacity);
    }
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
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

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MugenRepackReasonC {
    None = 0,
    ThinkStart = 1,
    ThinkEnd = 2,
    Delimiter = 3,
    NovelIdentifier = 4,
}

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
    rope_table: LazyRopeRotator,
    builtin_selector: BuiltinMinHashSelector,
    repack_gate: StreamRepackGate,
    external_vtable: Option<MugenSelectorVTable>,
    ring_token_fifo: VecDeque<(TokenId, Vec<u8>)>,
    ring_utf8_carry: Vec<u8>,
    unreplayed_restored_tail: VecDeque<(TokenId, Vec<u8>)>,
    unreplayed_logical_start: u64,
    restored_tail_taken_by_caller: bool,
    stream_utf8_carry: Vec<u8>,
    tapped_layers: Vec<bool>,
    any_historical_warm_kv: bool,
    staged_ring_kv: HashMap<(u16, u64), StagedTokenLayerKv>,
    staged_kv_bytes: u64,
    evicted_warm_kv: HashMap<(PageId, u16), StoredLayerPageKv>,
    warm_pages_fifo: VecDeque<(PageId, u64)>,
    warm_page_set: HashSet<PageId>,
    warm_kv_bytes: u64,
    page_tokens_store: HashMap<PageId, Box<[TokenId]>>,
    selector_checkpoint_used: bool,
    selector_checkpoint_delta_pages: usize,
    disk_session: Option<DiskSessionStore>,
    preloaded_mounted_warm_pages: HashMap<PageId, Box<[u8]>>,
    ring_tail_dirty: bool,
    last_ring_actions: Vec<MugenRingActionC>,
    last_turn_mounts: Vec<MugenPageMountC>,
    last_turn_prefill_tokens: Vec<u32>,
    selected_builtin_pages: Vec<PageId>,
    selected_plugin_signature: Vec<(u8, u64, f32)>,
    rollup_engine: RollupEngine<SalientIdfRollupSummarizer>,
    vocab_piece_cache: HashMap<TokenId, Box<[u8]>>,
    key_center: RunningKeyCenter,
    active_query_key_sketch: Option<[u64; 2]>,
    tapped_tensors: u64,
    step_tick: u64,
}

impl MugenEngine {
    fn demote_oldest_in_memory_warm_until(&mut self, max_allowed_bytes: u64) {
        while self.warm_kv_bytes > max_allowed_bytes {
            let Some((old_pid, old_bytes)) = self.warm_pages_fifo.pop_front() else {
                self.warm_kv_bytes = 0;
                break;
            };
            self.warm_page_set.remove(&old_pid);
            self.preloaded_mounted_warm_pages.remove(&old_pid);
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

impl MugenEngine {
    fn reconstruct_query_utf8(&self, query: &[TokenId]) -> Option<String> {
        let mut raw = Vec::new();
        for t in query {
            if let Some(piece) = self.vocab_piece_cache.get(t) {
                raw.extend_from_slice(piece);
            }
        }
        if raw.is_empty() {
            None
        } else {
            Some(String::from_utf8_lossy(&raw).into_owned())
        }
    }

    fn combined_ring_tail_entries(&self) -> Vec<(TokenId, Vec<u8>)> {
        self.ring_token_fifo
            .iter()
            .cloned()
            .chain(self.unreplayed_restored_tail.iter().cloned())
            .collect()
    }

    #[must_use]
    pub fn selector_checkpoint_telemetry(&self) -> (bool, usize) {
        (
            self.selector_checkpoint_used,
            self.selector_checkpoint_delta_pages,
        )
    }

    fn flush_disk_session_internal(&mut self) -> std::result::Result<(), MugenError> {
        if self.disk_session.is_none() {
            return Ok(());
        }
        let entries = if self.ring_tail_dirty {
            Some(self.combined_ring_tail_entries())
        } else {
            None
        };
        let logical_start = self.allocator.ring_logical_start();
        let carry = self.ring_utf8_carry.clone();
        if let Some(ref mut ds) = self.disk_session {
            if let Some(ref ents) = entries {
                ds.write_ring_tail(logical_start, &carry, ents)?;
                self.ring_tail_dirty = false;
            }
            ds.flush()?;
            ds.write_selector_checkpoint(&self.builtin_selector)?;
        }
        Ok(())
    }
}

impl Drop for MugenEngine {
    fn drop(&mut self) {
        let _ = self.flush_disk_session_internal();
    }
}

fn fnv1a_tokens_64(tokens: &[TokenId]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn plugin_candidate_sig(c: &MountCandidate) -> (u8, u64, f32) {
    match c {
        MountCandidate::RawPage { page_id, score } => (0, *page_id, *score),
        MountCandidate::SynthSpan { tokens, score } => (1, fnv1a_tokens_64(tokens), *score),
    }
}

fn guard_ffi<F: FnOnce() -> MugenStatus>(f: F) -> MugenStatus {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(status) => status,
        Err(_) => MugenStatus::ErrPanic,
    }
}

fn build_rust_config(raw: MugenConfigC) -> Option<MugenConfig> {
    let quant_type = QuantType::from_u8(raw.quant_type)?;
    Some(MugenConfig {
        w_pin: raw.w_pin,
        w_swap: raw.w_swap,
        w_ring: raw.w_ring,
        sink_tokens: raw.sink_tokens,
        evict_batch_pages: raw.evict_batch_pages,
        max_warm_bytes: 16 << 30,
        max_host_staging_bytes: 1 << 30,
        shift_policy: ShiftPolicy::ShadowPreRopeRing,
        fallback_policy: FallbackPolicy::AutoDemoteModeB,
        defer_shadow_staging_check: true,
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
    })
}

fn map_core_error_to_status(err: &MugenError) -> MugenStatus {
    match err {
        MugenError::InvalidConfig(_)
        | MugenError::InvalidDimension(_)
        | MugenError::SignatureMismatch(_)
        | MugenError::PageNotFound(_) => MugenStatus::ErrInvalidConfig,
        MugenError::OutOfCapacity(_) => MugenStatus::ErrCapacity,
        MugenError::CorruptHeader(_)
        | MugenError::CorruptRecord(_)
        | MugenError::ChecksumMismatch { .. }
        | MugenError::PluginFault(_) => MugenStatus::ErrCorrupt,
        MugenError::IoError(_) => MugenStatus::ErrInternal,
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

/// Creates a new volatile (in-memory) `MugenEngine` instance.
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
        let Some(rust_cfg) = build_rust_config(unsafe { *cfg }) else {
            return MugenStatus::ErrInvalidConfig;
        };
        let Ok(allocator) = ThreeZoneAllocator::new(&rust_cfg) else {
            return MugenStatus::ErrInvalidConfig;
        };
        let Ok(rope_table) = LazyRopeRotator::new(
            allocator.total_window(),
            rust_cfg.geometry.head_dim,
            rust_cfg.geometry.rope_freq_base,
            rust_cfg.geometry.rope_freq_scale,
            rust_cfg.geometry.rope_style,
        ) else {
            return MugenStatus::ErrInvalidConfig;
        };
        let Ok(repack_gate) = StreamRepackGate::new(32, 0.15) else {
            return MugenStatus::ErrInternal;
        };

        let n_layer = usize::from(rust_cfg.geometry.n_layer);
        let total_window = rust_cfg.total_window();
        let engine = Box::new(MugenEngine {
            config: rust_cfg,
            allocator,
            rope_table,
            builtin_selector: BuiltinMinHashSelector::with_config(
                SelectorConfig::for_physical_window(total_window),
            ),
            repack_gate,
            external_vtable: None,
            ring_token_fifo: VecDeque::new(),
            ring_utf8_carry: Vec::new(),
            unreplayed_restored_tail: VecDeque::new(),
            unreplayed_logical_start: 0,
            restored_tail_taken_by_caller: false,
            stream_utf8_carry: Vec::new(),
            tapped_layers: vec![false; n_layer],
            any_historical_warm_kv: false,
            staged_ring_kv: HashMap::new(),
            staged_kv_bytes: 0,
            evicted_warm_kv: HashMap::new(),
            warm_pages_fifo: VecDeque::new(),
            warm_page_set: HashSet::new(),
            warm_kv_bytes: 0,
            page_tokens_store: HashMap::new(),
            selector_checkpoint_used: false,
            selector_checkpoint_delta_pages: 0,
            disk_session: None,
            preloaded_mounted_warm_pages: HashMap::new(),
            ring_tail_dirty: false,
            last_ring_actions: Vec::new(),
            last_turn_mounts: Vec::new(),
            last_turn_prefill_tokens: Vec::new(),
            selected_builtin_pages: Vec::new(),
            selected_plugin_signature: Vec::new(),
            rollup_engine: RollupEngine::new(8, SalientIdfRollupSummarizer::default())
                .expect("fanout 8 valid"),
            vocab_piece_cache: HashMap::new(),
            key_center: RunningKeyCenter::new(),
            active_query_key_sketch: None,
            tapped_tensors: 0,
            step_tick: 0,
        });

        unsafe {
            ptr::write(out_engine, Box::into_raw(engine));
        }
        MugenStatus::Ok
    })
}

/// Opens or initializes an out-of-core SSD-backed `MugenEngine` rooted at `session_dir_utf8`,
/// acquiring an OS kernel exclusive advisory file lock, recovering torn WAL frames, validating
/// `MugenModelSignature` compatibility (with automatic Mode B fallback when weights/quant differ),
/// and restoring all evicted Warm KV and Cold Token descriptors.
///
/// `model_weights_hash_16b` may be NULL (defaults to `[0u8; 16]`) or a valid 16-byte pointer.
///
/// # Safety
/// `cfg`, `session_dir_utf8`, and `out_engine` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn mugen_engine_open_session(
    cfg: *const MugenConfigC,
    session_dir_utf8: *const c_char,
    model_weights_hash_16b: *const u8,
    vocab_hash: u64,
    out_engine: *mut *mut MugenEngine,
) -> MugenStatus {
    guard_ffi(|| {
        if cfg.is_null() || session_dir_utf8.is_null() || out_engine.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let Ok(dir_str) = unsafe { CStr::from_ptr(session_dir_utf8) }.to_str() else {
            return MugenStatus::ErrInvalidConfig;
        };
        if dir_str.trim().is_empty() {
            return MugenStatus::ErrInvalidConfig;
        }
        let session_dir = Path::new(dir_str);

        let mut weights_hash = [0u8; 16];
        if !model_weights_hash_16b.is_null() {
            let raw_h = unsafe { slice::from_raw_parts(model_weights_hash_16b, 16) };
            weights_hash.copy_from_slice(raw_h);
        }

        let Some(rust_cfg) = build_rust_config(unsafe { *cfg }) else {
            return MugenStatus::ErrInvalidConfig;
        };
        let mut allocator = match ThreeZoneAllocator::new(&rust_cfg) {
            Ok(a) => a,
            Err(_) => return MugenStatus::ErrInvalidConfig,
        };
        let Ok(rope_table) = LazyRopeRotator::new(
            allocator.total_window(),
            rust_cfg.geometry.head_dim,
            rust_cfg.geometry.rope_freq_base,
            rust_cfg.geometry.rope_freq_scale,
            rust_cfg.geometry.rope_style,
        ) else {
            return MugenStatus::ErrInvalidConfig;
        };
        let Ok(repack_gate) = StreamRepackGate::new(32, 0.15) else {
            return MugenStatus::ErrInternal;
        };

        let mut rust_cfg = rust_cfg;
        let mut store = match DiskSessionStore::open_or_create(
            session_dir,
            &rust_cfg,
            weights_hash,
            vocab_hash,
        ) {
            Ok(s) => s,
            Err(ref e) => return map_core_error_to_status(e),
        };
        rust_cfg.max_warm_bytes = store.max_warm_bytes();
        let resume_logical_start = store.resume_ring_logical_start();
        let initial_tick = store.initial_step_tick();

        if allocator
            .set_resume_cursor(store.next_page_id(), resume_logical_start)
            .is_err()
        {
            return MugenStatus::ErrInternal;
        }

        let (restored_carry, unreplayed_tail, unreplayed_start) =
            match store.take_restored_ring_tail() {
                Some(t) => (
                    t.utf8_carry,
                    t.entries.into_iter().collect(),
                    t.logical_start,
                ),
                None => (Vec::new(), VecDeque::new(), resume_logical_start),
            };

        let sel_cfg = SelectorConfig::for_physical_window(rust_cfg.total_window());
        let (mut builtin_selector, ckpt_wal_offset_opt) =
            match store.try_load_selector_checkpoint(sel_cfg.clone()) {
                Some((mut sel, off)) => {
                    sel.set_on_disk_backed(true);
                    (sel, Some(off))
                }
                None => {
                    let mut sel = BuiltinMinHashSelector::with_config(sel_cfg);
                    sel.set_on_disk_backed(true);
                    (sel, None)
                }
            };
        let selector_checkpoint_used = ckpt_wal_offset_opt.is_some();
        let mut selector_checkpoint_delta_pages = 0usize;
        let mut rollup_engine =
            RollupEngine::new(8, SalientIdfRollupSummarizer::default()).expect("fanout 8 valid");
        let mut warm_page_set = HashSet::new();
        let mut warm_sketch_pids: Vec<PageId> = Vec::new();
        let page_tokens_store: HashMap<PageId, Box<[TokenId]>> = HashMap::new();
        let mut any_warm = false;

        let mut vocab_piece_cache: HashMap<TokenId, Box<[u8]>> = HashMap::new();
        for (tok, piece) in &unreplayed_tail {
            if !piece.is_empty() {
                vocab_piece_cache
                    .entry(*tok)
                    .or_insert_with(|| piece.clone().into_boxed_slice());
            }
        }

        for rp in store.restored_pages() {
            if rp.tier == TierState::WarmKv {
                warm_page_set.insert(rp.page_id);
                any_warm = true;
            }
            if rp.key_sketch.is_some() && rp.tier == TierState::WarmKv {
                warm_sketch_pids.push(rp.page_id);
            }
            let wal_loc = store.wal_location_of(rp.page_id);
            let needs_selector_replay = match ckpt_wal_offset_opt {
                Some(ckpt_off) => wal_loc.map(|(off, _)| off >= ckpt_off).unwrap_or(true),
                None => true,
            };
            if needs_selector_replay {
                if selector_checkpoint_used {
                    selector_checkpoint_delta_pages += 1;
                }
                let text_opt = if rp.utf8_text.is_empty() {
                    None
                } else {
                    Some(rp.utf8_text.as_str())
                };
                builtin_selector.on_page_evicted_with_text(
                    rp.page_id, &rp.tokens, text_opt, 1.0, rp.tier, rp.unix_ts,
                );
                if let Some((off, flen)) = wal_loc {
                    builtin_selector.set_wal_location(rp.page_id, off, flen);
                }
                if let Some(sk) = rp.key_sketch {
                    builtin_selector.attach_key_sketch(rp.page_id, sk);
                }
            } else {
                builtin_selector.update_tier(rp.page_id, rp.tier);
            }
            rollup_engine.ingest_evicted_page(rp.page_id, rp.tokens.clone());
        }

        let mut restored_key_center = RunningKeyCenter::new();
        {
            let per_tok = rust_cfg.geometry.elements_per_token_per_tensor();
            let page_toks = usize::from(rust_cfg.geometry.page_tokens);
            let page_elems = per_tok * page_toks;
            let band = select_retrieval_layers(rust_cfg.geometry.n_layer);
            if !warm_sketch_pids.is_empty() && !band.is_empty() && page_elems > 0 {
                let sample_n = warm_sketch_pids.len().min(16);
                let stride = (warm_sketch_pids.len() / sample_n).max(1);
                let sampled_pids: Vec<PageId> = (0..sample_n)
                    .map(|s_i| warm_sketch_pids[(s_i * stride).min(warm_sketch_pids.len() - 1)])
                    .collect();
                let lt_q_bytes = store.layer_tensor_q_bytes();
                if let Ok((preloaded_samples, _)) = store.peek_warm_pages_coalesced(&sampled_pids) {
                    let mut dq_buf = vec![0.0_f32; page_elems];
                    for (_, full_page) in preloaded_samples {
                        let mut pooled = vec![0.0_f32; page_elems];
                        let mut hit_layers = 0u32;
                        for &sl in &band {
                            let k_start = usize::from(sl) * (lt_q_bytes * 2);
                            let k_end = k_start + lt_q_bytes;
                            if k_end <= full_page.len()
                                && dequantize_tensor(
                                    &full_page[k_start..k_end],
                                    page_elems,
                                    rust_cfg.geometry.quant_type,
                                    &mut dq_buf,
                                )
                                .is_ok()
                            {
                                for (dst, &src) in pooled.iter_mut().zip(dq_buf.iter()) {
                                    *dst += src;
                                }
                                hit_layers += 1;
                            }
                        }
                        if hit_layers > 0 {
                            let inv = 1.0 / (hit_layers as f32);
                            for x in &mut pooled {
                                *x *= inv;
                            }
                            for tok_vec in pooled.chunks_exact(per_tok) {
                                restored_key_center.observe(tok_vec);
                            }
                        }
                    }
                }
            }
        }

        let n_layer = usize::from(rust_cfg.geometry.n_layer);
        let engine = Box::new(MugenEngine {
            config: rust_cfg,
            allocator,
            rope_table,
            builtin_selector,
            repack_gate,
            external_vtable: None,
            ring_token_fifo: VecDeque::new(),
            ring_utf8_carry: restored_carry,
            unreplayed_restored_tail: unreplayed_tail,
            unreplayed_logical_start: unreplayed_start,
            restored_tail_taken_by_caller: false,
            stream_utf8_carry: Vec::new(),
            tapped_layers: vec![false; n_layer],
            any_historical_warm_kv: any_warm,
            staged_ring_kv: HashMap::new(),
            staged_kv_bytes: 0,
            evicted_warm_kv: HashMap::new(),
            warm_pages_fifo: VecDeque::new(),
            warm_page_set,
            warm_kv_bytes: 0,
            page_tokens_store,
            selector_checkpoint_used,
            selector_checkpoint_delta_pages,
            disk_session: Some(store),
            preloaded_mounted_warm_pages: HashMap::new(),
            ring_tail_dirty: false,
            last_ring_actions: Vec::new(),
            last_turn_mounts: Vec::new(),
            last_turn_prefill_tokens: Vec::new(),
            selected_builtin_pages: Vec::new(),
            selected_plugin_signature: Vec::new(),
            rollup_engine,
            vocab_piece_cache,
            key_center: restored_key_center,
            active_query_key_sketch: None,
            tapped_tensors: 0,
            step_tick: initial_tick,
        });

        unsafe {
            ptr::write(out_engine, Box::into_raw(engine));
        }
        MugenStatus::Ok
    })
}

/// Flushes pending on-disk session files (`tokens.mgtok`, `pages.mgpage`, `manifest.mgidx`).
/// No-op (`MUGEN_OK`) when running in volatile in-memory mode.
///
/// # Safety
/// `engine` must be a valid non-null `MugenEngine` pointer.
#[no_mangle]
pub unsafe extern "C" fn mugen_engine_flush_session(engine: *mut MugenEngine) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let eng = unsafe { &mut *engine };
        if let Err(ref e) = eng.flush_disk_session_internal() {
            return map_core_error_to_status(e);
        }
        MugenStatus::Ok
    })
}

/// Queries the current evicted page count (`next_page_id`) and next logical position cursor
/// (`ring_logical_start + ring_used`), allowing resumed sessions to continue conversation positions.
///
/// # Safety
/// `engine` must be non-null; `out_evicted_pages` and `out_next_logical_pos` may be null or writable pointers.
#[no_mangle]
pub unsafe extern "C" fn mugen_get_restored_session_info(
    engine: *const MugenEngine,
    out_evicted_pages: *mut u64,
    out_next_logical_pos: *mut u64,
) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let eng = unsafe { &*engine };
        let pages = eng.allocator.next_page_id();
        let next_pos = eng
            .allocator
            .ring_logical_start()
            .saturating_add(u64::from(eng.allocator.ring_used()));
        if !out_evicted_pages.is_null() {
            unsafe {
                ptr::write(out_evicted_pages, pages);
            }
        }
        if !out_next_logical_pos.is_null() {
            unsafe {
                ptr::write(out_next_logical_pos, next_pos);
            }
        }
        MugenStatus::Ok
    })
}

/// Peeks (`out_tokens == NULL && max_tokens == 0`) or consumes and copies out any un-evicted
/// Zone 2 sliding-ring tail tokens restored from `ring_tail.mgring` on session reopen.
///
/// # Safety
/// `engine` and `out_token_count` must be non-null; output buffers must be valid for their declared capacities.
#[no_mangle]
pub unsafe extern "C" fn mugen_take_restored_ring_tail(
    engine: *mut MugenEngine,
    out_logical_start: *mut u64,
    out_tokens: *mut u32,
    out_token_utf8_lens: *mut u32,
    max_tokens: u32,
    out_token_count: *mut u32,
    out_utf8: *mut c_char,
    max_utf8_bytes: usize,
    out_utf8_len: *mut usize,
) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null()
            || out_token_count.is_null()
            || (max_tokens > 0 && out_tokens.is_null())
            || (max_utf8_bytes > 0 && out_utf8.is_null())
        {
            return MugenStatus::ErrNullPtr;
        }
        if max_tokens == 0
            && out_tokens.is_null()
            && out_token_utf8_lens.is_null()
            && (!out_utf8.is_null() || max_utf8_bytes > 0)
        {
            return MugenStatus::ErrInvalidConfig;
        }
        let eng = unsafe { &mut *engine };
        if eng.restored_tail_taken_by_caller || eng.unreplayed_restored_tail.is_empty() {
            unsafe {
                if !out_logical_start.is_null() {
                    ptr::write(out_logical_start, 0);
                }
                ptr::write(out_token_count, 0);
                if !out_utf8_len.is_null() {
                    ptr::write(out_utf8_len, 0);
                }
            }
            return MugenStatus::Ok;
        }

        let Ok(tok_count_u32) = u32::try_from(eng.unreplayed_restored_tail.len()) else {
            return MugenStatus::ErrCapacity;
        };
        let utf8_total: usize = eng
            .unreplayed_restored_tail
            .iter()
            .map(|(_, b)| b.len())
            .sum();
        let logical_start = eng.unreplayed_logical_start;

        unsafe {
            if !out_logical_start.is_null() {
                ptr::write(out_logical_start, logical_start);
            }
            ptr::write(out_token_count, tok_count_u32);
            if !out_utf8_len.is_null() {
                ptr::write(out_utf8_len, utf8_total);
            }
        }

        if max_tokens == 0
            && out_tokens.is_null()
            && out_token_utf8_lens.is_null()
            && out_utf8.is_null()
            && max_utf8_bytes == 0
        {
            return MugenStatus::Ok;
        }
        if max_tokens == 0 && (!out_utf8.is_null() || max_utf8_bytes > 0) && out_tokens.is_null() {
            return MugenStatus::ErrInvalidConfig;
        }
        if tok_count_u32 > 0 && out_tokens.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        if tok_count_u32 > max_tokens {
            return MugenStatus::ErrCapacity;
        }
        if max_utf8_bytes > 0 && out_utf8.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        if !out_utf8.is_null() && utf8_total > max_utf8_bytes {
            return MugenStatus::ErrCapacity;
        }

        for (i, (tok, b)) in eng.unreplayed_restored_tail.iter().enumerate() {
            let Ok(blen_u32) = u32::try_from(b.len()) else {
                return MugenStatus::ErrCapacity;
            };
            unsafe {
                ptr::write(out_tokens.add(i), *tok);
                if !out_token_utf8_lens.is_null() {
                    ptr::write(out_token_utf8_lens.add(i), blen_u32);
                }
            }
        }
        if !out_utf8.is_null() && utf8_total > 0 {
            let mut cursor = 0usize;
            for (_, b) in &eng.unreplayed_restored_tail {
                if !b.is_empty() {
                    unsafe {
                        ptr::copy_nonoverlapping(
                            b.as_ptr(),
                            out_utf8.cast::<u8>().add(cursor),
                            b.len(),
                        );
                    }
                    cursor += b.len();
                }
            }
        }
        eng.restored_tail_taken_by_caller = true;
        MugenStatus::Ok
    })
}

/// Copies out the stored token IDs for an evicted `page_id` (enabling Mode B token re-hydration
/// even when a `WarmKv` page is mounted in a Zero-Patch `llama.cpp` runtime without raw KV DMA hooks).
///
/// # Safety
/// `engine` and `out_count` must be non-null; if `max_tokens > 0`, `out_tokens` must be writable.
#[no_mangle]
pub unsafe extern "C" fn mugen_get_page_tokens(
    engine: *const MugenEngine,
    page_id: u64,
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
        let owned_toks: Vec<TokenId>;
        let toks: &[TokenId] = if let Some(mem_toks) = eng.page_tokens_store.get(&page_id) {
            mem_toks
        } else if let Some(ref ds) = eng.disk_session {
            let Ok(fetched) = ds.get_page_tokens_cached(page_id) else {
                return MugenStatus::ErrInvalidConfig;
            };
            owned_toks = fetched;
            &owned_toks
        } else {
            return MugenStatus::ErrInvalidConfig;
        };
        let Ok(total_u32) = u32::try_from(toks.len()) else {
            return MugenStatus::ErrCapacity;
        };
        unsafe {
            ptr::write(out_count, total_u32);
        }
        if max_tokens == 0 && out_tokens.is_null() {
            return MugenStatus::Ok;
        }
        if total_u32 > max_tokens {
            return MugenStatus::ErrCapacity;
        }
        if total_u32 > 0 {
            unsafe {
                ptr::copy_nonoverlapping(toks.as_ptr(), out_tokens, toks.len());
            }
        }
        MugenStatus::Ok
    })
}

/// Destroys a `MugenEngine` instance (flushing any active SSD session); safe no-op on null pointer.
///
/// # Safety
/// `engine` must be null or a pointer previously allocated by `mugen_engine_create` / `mugen_engine_open_session`.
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
/// oldest Warm KV pages to Cold Token Mode B if current usage exceeds `max_warm_bytes`.
///
/// # Safety
/// `engine` must be a valid pointer returned by `mugen_engine_create` / `mugen_engine_open_session`.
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
        let any_tapped = eng.tapped_tensors > 0
            || !eng.staged_ring_kv.is_empty()
            || eng.tapped_layers.iter().any(|&b| b);
        if any_tapped {
            if let Ok(req_shadow) = eng.config.required_shadow_ring_bytes() {
                if max_host_staging_bytes < req_shadow {
                    return MugenStatus::ErrCapacity;
                }
            }
        }

        if let Some(ref mut ds) = eng.disk_session {
            let demoted = match ds.set_max_warm_bytes(max_warm_bytes) {
                Ok(d) => d,
                Err(ref e) => return map_core_error_to_status(e),
            };
            for pid in demoted {
                eng.warm_page_set.remove(&pid);
                eng.preloaded_mounted_warm_pages.remove(&pid);
                if let Some(toks) = eng.page_tokens_store.get(&pid) {
                    eng.builtin_selector.attach_cold_tokens(pid, toks.to_vec());
                }
                eng.builtin_selector.update_tier(pid, TierState::ColdTok);
            }
        } else {
            eng.demote_oldest_in_memory_warm_until(max_warm_bytes);
        }

        eng.config.max_warm_bytes = max_warm_bytes;
        eng.config.max_host_staging_bytes = max_host_staging_bytes;
        MugenStatus::Ok
    })
}

/// Sets Zone 2's initial conversation logical position offset before streaming tokens into Zone 2.
///
/// # Safety
/// `engine` must be a valid pointer.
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

/// Pins `n_extra_tokens` into Zone 0 (on top of `sink_tokens`) and, on a fresh session
/// (`ring_used == 0 && next_page_id == 0`), aligns Zone 2's logical start to `anchor_used`.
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
            && eng.allocator.ring_logical_start() < u64::from(end)
        {
            let _ = eng.allocator.set_ring_logical_start(u64::from(end));
            if !eng.unreplayed_restored_tail.is_empty() {
                eng.unreplayed_logical_start = u64::from(end);
                eng.ring_tail_dirty = true;
            }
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

/// Registers an external C-ABI selector vtable on `engine`, replaying any restored disk pages
/// to `vtable.on_page_evicted` so external plugins synchronize immediately on session reopen.
///
/// # Safety
/// `engine` must be a valid pointer.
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

        if let Some(cb) = vtable.on_page_evicted {
            if let Some(ref ds) = eng.disk_session {
                for rp in ds.restored_pages() {
                    let utf8_bytes = rp.utf8_text.as_bytes();
                    let text_ptr = if utf8_bytes.is_empty() {
                        ptr::null()
                    } else {
                        utf8_bytes.as_ptr().cast::<c_char>()
                    };
                    let _ = unsafe {
                        cb(
                            vtable.user_ctx,
                            rp.page_id,
                            rp.logical_pos_start,
                            rp.tokens.as_ptr(),
                            rp.tokens.len() as u32,
                            text_ptr,
                            utf8_bytes.len(),
                            rp.unix_ts,
                        )
                    };
                }
            }
        }
        MugenStatus::Ok
    })
}

/// Hook 1: Captures and quantizes/stages Pre-RoPE `(K_pre, V)` into engine-owned buffers
/// within `max_host_staging_bytes`.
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
        if eng.config.validate_mode_a_shadow_staging().is_err() {
            return MugenStatus::ErrCapacity;
        }

        let batch_tokens = n_floats / per_tok;
        let max_stage_ahead = u64::from(eng.allocator.ring_used())
            + u64::from(eng.allocator.effective_ring_capacity()).saturating_mul(2);
        let Some(end_logical) = logical_pos.checked_add(batch_tokens as u64) else {
            return MugenStatus::ErrCapacity;
        };
        if end_logical.saturating_sub(ring_start) > max_stage_ahead {
            return MugenStatus::ErrCapacity;
        }

        let k_slice = match unsafe { ffi_try_slice(k_pre_ptr, n_floats) } {
            Ok(s) => s,
            Err(st) => return st,
        };
        let v_slice = match unsafe { ffi_try_slice(v_ptr, n_floats) } {
            Ok(s) => s,
            Err(st) => return st,
        };
        if k_slice.iter().any(|x| !x.is_finite()) || v_slice.iter().any(|x| !x.is_finite()) {
            return MugenStatus::ErrCorrupt;
        }

        let quant = eng.config.geometry.quant_type;
        let quantize_per_token = per_tok % QUANT_GROUP_SIZE == 0;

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

/// Hook 2: Steps Zone 2 Sliding Ring with `n_new_tokens` (no UTF-8 text span).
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
    unsafe {
        mugen_step_ring_with_text(
            engine,
            new_tokens,
            n_new_tokens,
            ptr::null(),
            0,
            out_evicted_pages,
            out_shifted_tokens,
        )
    }
}

/// Hook 2 (Single-Token / No-Text Convenience): Steps Zone 2 Sliding Ring.
///
/// When `n_new_tokens > 1 && utf8_len > 0`, rejects heuristic splitting with `ErrInvalidConfig`
/// (`D52-6`); callers passing multi-token batches with text must use `mugen_step_ring_with_token_texts`
/// to supply exact per-token byte lengths.
///
/// # Safety
/// `engine`, `new_tokens` (when `n_new_tokens > 0`), and `utf8_text` (when `utf8_len > 0`) must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn mugen_step_ring_with_text(
    engine: *mut MugenEngine,
    new_tokens: *const u32,
    n_new_tokens: u32,
    utf8_text: *const c_char,
    utf8_len: usize,
    out_evicted_pages: *mut u32,
    out_shifted_tokens: *mut u32,
) -> MugenStatus {
    if utf8_len == 0 {
        return unsafe {
            mugen_step_ring_with_token_texts(
                engine,
                new_tokens,
                ptr::null(),
                n_new_tokens,
                ptr::null(),
                0,
                out_evicted_pages,
                out_shifted_tokens,
            )
        };
    }
    if utf8_text.is_null() {
        return MugenStatus::ErrNullPtr;
    }
    if n_new_tokens != 1 {
        return MugenStatus::ErrInvalidConfig;
    }
    let Ok(single_len) = u32::try_from(utf8_len) else {
        return MugenStatus::ErrCapacity;
    };
    unsafe {
        mugen_step_ring_with_token_texts(
            engine,
            new_tokens,
            &single_len,
            1,
            utf8_text,
            utf8_len,
            out_evicted_pages,
            out_shifted_tokens,
        )
    }
}

/// Hook 2 (Exact Token-Boundary Batch): Transactionally steps Zone 2 Sliding Ring with `n_new_tokens`
/// and optional exact per-token byte lengths `token_utf8_lens[0..n_new_tokens]` summing to `utf8_len`
/// (`D52-6`, `D53-1`, `D53-4`), committing all evicted pages in a single atomic SSD batch (`D52-3`).
///
/// # Safety
/// `engine`, `new_tokens` (when `n_new_tokens > 0`), `token_utf8_lens` (when non-null), and
/// `utf8_bytes` (when `utf8_len > 0`) must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn mugen_step_ring_with_token_texts(
    engine: *mut MugenEngine,
    new_tokens: *const u32,
    token_utf8_lens: *const u32,
    n_new_tokens: u32,
    utf8_bytes: *const c_char,
    utf8_len: usize,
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
        if utf8_len > 0 && (utf8_bytes.is_null() || token_utf8_lens.is_null() || n_new_tokens == 0)
        {
            return if utf8_bytes.is_null() || (token_utf8_lens.is_null() && n_new_tokens > 0) {
                MugenStatus::ErrNullPtr
            } else {
                MugenStatus::ErrInvalidConfig
            };
        }

        let toks = match unsafe { ffi_try_slice(new_tokens, n_new_tokens as usize) } {
            Ok(s) => s,
            Err(st) => return st,
        };

        let mut per_tok_bytes: Vec<Vec<u8>> = Vec::with_capacity(toks.len());
        if !token_utf8_lens.is_null() && n_new_tokens > 0 {
            let lens = match unsafe { ffi_try_slice(token_utf8_lens, toks.len()) } {
                Ok(s) => s,
                Err(st) => return st,
            };
            let mut sum_bytes = 0usize;
            for &l in lens {
                let Some(ns) = sum_bytes.checked_add(l as usize) else {
                    return MugenStatus::ErrCapacity;
                };
                sum_bytes = ns;
            }
            if sum_bytes != utf8_len {
                return MugenStatus::ErrInvalidConfig;
            }
            let raw_u8 = match unsafe { ffi_try_slice(utf8_bytes.cast::<u8>(), utf8_len) } {
                Ok(s) => s,
                Err(st) => return st,
            };
            let mut off = 0usize;
            for &l in lens {
                let end = off + (l as usize);
                per_tok_bytes.push(raw_u8[off..end].to_vec());
                off = end;
            }
        } else {
            per_tok_bytes.resize(toks.len(), Vec::new());
        }

        let eng = unsafe { &mut *engine };

        // Phase 1: Simulate allocator step & commit transactionally
        let mut next_allocator = eng.allocator.clone();
        let Ok(actions) = next_allocator.append_ring_tokens(n_new_tokens) else {
            return MugenStatus::ErrCapacity;
        };
        let has_explicit_token_texts = !token_utf8_lens.is_null();
        let (total_evicted, total_shifted) = match commit_ring_actions_transactional(
            eng,
            next_allocator,
            actions,
            toks,
            &per_tok_bytes,
            has_explicit_token_texts,
        ) {
            Ok(pair) => pair,
            Err(st) => return st,
        };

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

fn commit_ring_actions_transactional(
    eng: &mut MugenEngine,
    next_allocator: ThreeZoneAllocator,
    actions: Vec<Zone2StepAction>,
    toks: &[u32],
    per_tok_bytes: &[Vec<u8>],
    has_explicit_token_texts: bool,
) -> std::result::Result<(u32, u32), MugenStatus> {
    let n_new_tokens = toks.len() as u32;
    {
        let page_len = usize::from(eng.config.geometry.page_tokens);
        let per_tok = eng.config.geometry.elements_per_token_per_tensor();
        let quant = eng.config.geometry.quant_type;
        let quantize_per_token = per_tok % QUANT_GROUP_SIZE == 0;
        let tok_q_bytes = if quantize_per_token {
            (per_tok / QUANT_GROUP_SIZE) * quant.bytes_per_group32()
        } else {
            0
        };
        let zero_tok_q = if quantize_per_token {
            quantize_tensor(&vec![0.0_f32; per_tok], quant).unwrap_or_default()
        } else {
            Vec::new()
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
                                let dst = tok_off * tok_q_bytes..(tok_off + 1) * tok_q_bytes;
                                if let Some(staged) = eng.staged_ring_kv.get(&(layer_idx, pos)) {
                                    if let (
                                        StagedTensorPayload::Quantized(kb),
                                        StagedTensorPayload::Quantized(vb),
                                    ) = (&staged.k_pre, &staged.v)
                                    {
                                        k_buf[dst.clone()].copy_from_slice(kb);
                                        v_buf[dst].copy_from_slice(vb);
                                    }
                                } else {
                                    k_buf[dst.clone()].copy_from_slice(&zero_tok_q);
                                    v_buf[dst].copy_from_slice(&zero_tok_q);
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
                                return Err(MugenStatus::ErrCorrupt);
                            };
                            let Ok(vq) = quantize_tensor(&page_v, quant) else {
                                return Err(MugenStatus::ErrCorrupt);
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

        // Phase 2: Simulate FIFO pops/pushes & UTF-8 carryover, then persist ALL evicted pages
        // in ONE single batch-atomic SSD transaction (`D52-3`)!
        let now_ts = SystemClock.now_unix_secs();
        let start_step_tick = eng.step_tick.saturating_add(1);

        let mut next_fifo = eng.ring_token_fifo.clone();
        let mut next_utf8_carry = eng.ring_utf8_carry.clone();
        let mut next_unreplayed = eng.unreplayed_restored_tail.clone();
        let mut next_unreplayed_start = eng.unreplayed_logical_start;
        let mut tok_cursor = 0usize;
        let mut built_actions = Vec::with_capacity(actions.len());
        let mut total_evicted = 0u32;
        let mut total_shifted = 0u32;
        let z2_start = next_allocator.active_zone2_start();

        struct StagedBatchPage {
            page_id: PageId,
            logical_start: u64,
            toks: Vec<TokenId>,
            utf8: String,
            full_disk_q: Option<Vec<u8>>,
            mem_layers: Vec<(u16, StoredLayerPageKv)>,
            key_sketch: Option<[u64; 2]>,
        }
        let mut next_key_center = eng.key_center.clone();
        let preferred_band = select_retrieval_layers(eng.config.geometry.n_layer);
        let sketch_layers: Vec<u16> = {
            let inter: Vec<u16> = active_layers
                .iter()
                .copied()
                .filter(|l| preferred_band.contains(l))
                .collect();
            if inter.is_empty() {
                active_layers.clone()
            } else {
                inter
            }
        };
        let mut staged_pages: Vec<StagedBatchPage> = Vec::new();

        let disk_geom = eng
            .disk_session
            .as_ref()
            .map(|ds| (ds.quantized_page_bytes(), ds.layer_tensor_q_bytes()));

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

                    built_actions.push(MugenRingActionC {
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
                        let mut page_toks = Vec::with_capacity(page_len);
                        let mut page_pieces = Vec::with_capacity(page_len);
                        for _ in 0..page_len {
                            if let Some((t, b)) = next_fifo.pop_front() {
                                page_toks.push(t);
                                page_pieces.push(b);
                            }
                        }
                        let page_utf8 =
                            assemble_valid_utf8_with_carry(&page_pieces, &mut next_utf8_carry);

                        let layer_artifacts =
                            prepared_evictions.remove(&ev.page_id).unwrap_or_default();

                        let page_key_sketch = if !sketch_layers.is_empty() && per_tok > 0 {
                            let mut pooled_tokens = vec![vec![0.0_f32; per_tok]; page_len];
                            let mut counts = vec![0u32; page_len];
                            let mut tmp_dq = vec![0.0_f32; per_tok];
                            for &sl in &sketch_layers {
                                for tok_off in 0..page_len {
                                    let pos = ev.logical_start + (tok_off as u64);
                                    if let Some(staged) = eng.staged_ring_kv.get(&(sl, pos)) {
                                        let ok = match &staged.k_pre {
                                            StagedTensorPayload::Quantized(qb) => {
                                                dequantize_tensor(qb, per_tok, quant, &mut tmp_dq)
                                                    .is_ok()
                                            }
                                            StagedTensorPayload::Fp32(fb) => {
                                                tmp_dq.copy_from_slice(fb);
                                                true
                                            }
                                        };
                                        if ok {
                                            for d in 0..per_tok {
                                                pooled_tokens[tok_off][d] += tmp_dq[d];
                                            }
                                            counts[tok_off] += 1;
                                        }
                                    }
                                }
                            }
                            let mut valid_toks: Vec<Vec<f32>> = Vec::with_capacity(page_len);
                            for (tok_off, mut v) in pooled_tokens.into_iter().enumerate() {
                                let c = counts[tok_off];
                                if c > 0 {
                                    let inv = 1.0 / (c as f32);
                                    for x in &mut v {
                                        *x *= inv;
                                    }
                                    next_key_center.observe(&v);
                                    valid_toks.push(v);
                                }
                            }
                            let refs: Vec<&[f32]> = valid_toks.iter().map(Vec::as_slice).collect();
                            compute_dual_pooled_page_sketch(&refs, next_key_center.mean())
                                .map(|sk| sk.0)
                        } else {
                            None
                        };

                        if let Some((q_page_bytes, lt_bytes)) = disk_geom {
                            let full_disk_q = if layer_artifacts.is_empty() {
                                None
                            } else {
                                let mut full_q = vec![0xFFu8; q_page_bytes];
                                for (l_idx, stored) in &layer_artifacts {
                                    let base = usize::from(*l_idx) * 2 * lt_bytes;
                                    full_q[base..base + lt_bytes].copy_from_slice(&stored.k_pre_q);
                                    full_q[base + lt_bytes..base + 2 * lt_bytes]
                                        .copy_from_slice(&stored.v_q);
                                }
                                Some(full_q)
                            };
                            staged_pages.push(StagedBatchPage {
                                page_id: ev.page_id,
                                logical_start: ev.logical_start,
                                toks: page_toks,
                                utf8: page_utf8,
                                full_disk_q,
                                mem_layers: Vec::new(),
                                key_sketch: page_key_sketch,
                            });
                        } else {
                            staged_pages.push(StagedBatchPage {
                                page_id: ev.page_id,
                                logical_start: ev.logical_start,
                                toks: page_toks,
                                utf8: page_utf8,
                                full_disk_q: None,
                                mem_layers: layer_artifacts,
                                key_sketch: page_key_sketch,
                            });
                        }
                    }
                }
                Zone2StepAction::WriteSlots {
                    slot_start,
                    n_tokens,
                    logical_start,
                } => {
                    built_actions.push(MugenRingActionC {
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
                    for idx in tok_cursor..end {
                        let t = toks[idx];
                        // Devin D52-R2-4: Distinguish omitted text (`token_utf8_lens == NULL`, e.g. `mugen_step_ring`)
                        // from explicit empty text! When text is omitted and token ID matches, reuse saved bytes!
                        let final_piece = if !has_explicit_token_texts {
                            if next_unreplayed.front().is_some_and(|(rt, _)| *rt == t) {
                                let (_, saved_b) = next_unreplayed.pop_front().unwrap();
                                next_unreplayed_start = next_unreplayed_start.saturating_add(1);
                                saved_b
                            } else {
                                if !next_unreplayed.is_empty() {
                                    next_unreplayed.clear();
                                }
                                Vec::new()
                            }
                        } else {
                            let piece = per_tok_bytes[idx].clone();
                            if next_unreplayed.front().is_some_and(|(rt, rb)| {
                                *rt == t && rb.as_slice() == piece.as_slice()
                            }) {
                                next_unreplayed.pop_front();
                                next_unreplayed_start = next_unreplayed_start.saturating_add(1);
                            } else if !next_unreplayed.is_empty() {
                                next_unreplayed.clear();
                            }
                            piece
                        };
                        if !final_piece.is_empty() && eng.vocab_piece_cache.len() < 262_144 {
                            eng.vocab_piece_cache
                                .entry(t)
                                .or_insert_with(|| final_piece.clone().into_boxed_slice());
                        }
                        next_fifo.push_back((t, final_piece));
                    }
                    tok_cursor = end;
                }
            }
        }

        let batch_tick_span = (staged_pages.len().max(1)) as u64;
        let disk_report = if let Some(ref mut ds) = eng.disk_session {
            if !staged_pages.is_empty() {
                let batch_inputs: Vec<EvictedPageInput<'_>> = staged_pages
                    .iter()
                    .map(|sp| EvictedPageInput {
                        page_id: sp.page_id,
                        logical_pos_start: sp.logical_start,
                        tokens: &sp.toks,
                        utf8_text: &sp.utf8,
                        quantized_full_page: sp.full_disk_q.as_deref(),
                        importance_score: 1.0,
                        key_sketch: sp.key_sketch,
                    })
                    .collect();
                let combined_tail: Vec<(TokenId, Vec<u8>)> = next_fifo
                    .iter()
                    .cloned()
                    .chain(next_unreplayed.iter().cloned())
                    .collect();
                match ds.persist_evicted_batch(
                    &batch_inputs,
                    Some((
                        next_allocator.ring_logical_start(),
                        &next_utf8_carry,
                        &combined_tail,
                    )),
                    start_step_tick,
                    now_ts,
                ) {
                    Ok(rep) => Some(rep),
                    Err(ref e) => return Err(map_core_error_to_status(e)),
                }
            } else {
                None
            }
        } else {
            None
        };

        // Phase 3: Commit in-memory state infallibly (`D52-R2-2`, `D52-R2-7`, `D52-R2-8`)
        eng.step_tick = eng.step_tick.saturating_add(batch_tick_span);
        eng.allocator = next_allocator;
        eng.ring_token_fifo = next_fifo;
        eng.ring_utf8_carry = next_utf8_carry;
        eng.unreplayed_restored_tail = next_unreplayed;
        eng.unreplayed_logical_start = next_unreplayed_start;
        eng.last_ring_actions = built_actions;
        eng.key_center = next_key_center;

        if let Some(ref rep) = disk_report {
            eng.ring_tail_dirty = !rep.ring_tail_persisted;
        } else if eng.disk_session.is_some() && n_new_tokens > 0 {
            eng.ring_tail_dirty = true;
        }
        let disk_outcomes = disk_report.map(|r| r.pages);

        for (idx, sp) in staged_pages.into_iter().enumerate() {
            for &layer_idx in &active_layers {
                for tok_off in 0..page_len {
                    let pos = sp.logical_start + (tok_off as u64);
                    if let Some(removed) = eng.staged_ring_kv.remove(&(layer_idx, pos)) {
                        eng.staged_kv_bytes =
                            eng.staged_kv_bytes.saturating_sub(removed.resident_bytes());
                    }
                }
            }

            if eng.disk_session.is_none() {
                eng.page_tokens_store
                    .insert(sp.page_id, sp.toks.clone().into_boxed_slice());
            }

            let tier = if let Some(ref outs) = disk_outcomes {
                let outcome = &outs[idx];
                for &old_pid in &outcome.demoted_warm_page_ids {
                    eng.warm_page_set.remove(&old_pid);
                    eng.preloaded_mounted_warm_pages.remove(&old_pid);
                    if let Some(toks) = eng.page_tokens_store.get(&old_pid) {
                        eng.builtin_selector
                            .attach_cold_tokens(old_pid, toks.to_vec());
                    }
                    eng.builtin_selector
                        .update_tier(old_pid, TierState::ColdTok);
                }
                if outcome.tier == TierState::WarmKv {
                    eng.warm_page_set.insert(sp.page_id);
                    eng.any_historical_warm_kv = true;
                }
                outcome.tier
            } else {
                let page_warm_bytes: u64 =
                    sp.mem_layers.iter().map(|(_, s)| s.payload_bytes()).sum();
                let t = if page_warm_bytes == 0 || page_warm_bytes > eng.config.max_warm_bytes {
                    TierState::ColdTok
                } else {
                    TierState::WarmKv
                };
                if t == TierState::WarmKv {
                    let target = eng.config.max_warm_bytes.saturating_sub(page_warm_bytes);
                    eng.demote_oldest_in_memory_warm_until(target);
                    for (layer_idx, stored) in sp.mem_layers {
                        eng.evicted_warm_kv.insert((sp.page_id, layer_idx), stored);
                    }
                    eng.warm_kv_bytes = eng.warm_kv_bytes.saturating_add(page_warm_bytes);
                    eng.warm_pages_fifo.push_back((sp.page_id, page_warm_bytes));
                    eng.warm_page_set.insert(sp.page_id);
                    eng.any_historical_warm_kv = true;
                }
                t
            };

            let ev_text = if sp.utf8.is_empty() {
                None
            } else {
                Some(sp.utf8.as_str())
            };
            eng.builtin_selector
                .on_page_evicted_with_text(sp.page_id, &sp.toks, ev_text, 1.0, tier, now_ts);
            if let Some(ref ds) = eng.disk_session {
                if let Some((off, flen)) = ds.wal_location_of(sp.page_id) {
                    eng.builtin_selector.set_wal_location(sp.page_id, off, flen);
                }
            }
            if let Some(sk) = sp.key_sketch {
                eng.builtin_selector.attach_key_sketch(sp.page_id, sk);
            }
            eng.rollup_engine
                .ingest_evicted_page(sp.page_id, sp.toks.clone());
            if tier == TierState::ColdTok {
                eng.builtin_selector
                    .attach_cold_tokens(sp.page_id, sp.toks.clone());
            }

            if let Some(vt) = eng.external_vtable {
                if let Some(cb) = vt.on_page_evicted {
                    let utf8_b = sp.utf8.as_bytes();
                    let text_ptr = if utf8_b.is_empty() {
                        ptr::null()
                    } else {
                        utf8_b.as_ptr().cast::<c_char>()
                    };
                    let _ = unsafe {
                        cb(
                            vt.user_ctx,
                            sp.page_id,
                            sp.logical_start,
                            sp.toks.as_ptr(),
                            sp.toks.len() as u32,
                            text_ptr,
                            utf8_b.len(),
                            now_ts,
                        )
                    };
                }
            }
        }

        Ok((total_evicted, total_shifted))
    }
}

/// Copies out the ordered sequence of `EvictShift` and `WriteSlots` actions emitted by the
/// most recent `mugen_step_ring` / `mugen_step_ring_with_text` call.
///
/// # Safety
/// `engine` and `out_count` must be non-null; if `max_actions > 0`, `out_actions` must be writable.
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

/// Derives and copies out the active Zone 2 token's RoPE-rotated `K` and `V` for `layer_idx`.
///
/// # Safety
/// `engine`, `out_k_rot`, and `out_v` must be valid writable pointers for `n_floats` elements.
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

        let z2_start = eng.allocator.active_zone2_start();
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

/// Hook 3: Selects & packs Mode A (Direct KV) + Mode B (Token Mini-Prefill) into Zone 1.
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
    // Preserve unconditional selection for existing callers.
    unsafe { prepare_zone1(engine, latest_tokens, n_tokens, out_plan, None) }
}

/// Select at the start of a turn or request a conditional mid-stream change.
/// A skipped change leaves both the allocator and the published plan intact.
///
/// # Safety
/// Same requirements as `mugen_prepare_turn_or_stream`. `out_applied` must be writable.
#[no_mangle]
pub unsafe extern "C" fn mugen_prepare_zone1(
    engine: *mut MugenEngine,
    latest_tokens: *const u32,
    n_tokens: u32,
    stream: u8,
    out_plan: *mut MugenTurnPlanC,
    out_applied: *mut u8,
) -> MugenStatus {
    if out_applied.is_null() {
        return MugenStatus::ErrNullPtr;
    }
    unsafe {
        ptr::write(out_applied, 0);
        prepare_zone1(
            engine,
            latest_tokens,
            n_tokens,
            out_plan,
            Some((stream != 0, out_applied)),
        )
    }
}

unsafe fn prepare_zone1(
    engine: *mut MugenEngine,
    latest_tokens: *const u32,
    n_tokens: u32,
    out_plan: *mut MugenTurnPlanC,
    request: Option<(bool, *mut u8)>,
) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null() || out_plan.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        if n_tokens > 0 && latest_tokens.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let eng = unsafe { &mut *engine };
        let query = match unsafe { ffi_try_slice(latest_tokens, n_tokens as usize) } {
            Ok(s) => s,
            Err(st) => return st,
        };

        let stream = matches!(request, Some((true, _)));
        if stream && !eng.repack_gate.can_repack_thinking() {
            eng.repack_gate.cancel_pre_think_cooldown();
            return MugenStatus::Ok;
        }
        if matches!(request, Some((false, _))) {
            eng.repack_gate.reset_session();
            eng.stream_utf8_carry.clear();
            eng.selected_plugin_signature.clear();
        }
        eng.step_tick = eng.step_tick.saturating_add(1);
        let now_ts = SystemClock.now_unix_secs();
        let max_cands = 64usize;

        let plugin_candidates = eng.external_vtable.and_then(|vt| {
            let sel_cb = vt.select_mounts?;
            let mut raw_buf = vec![
                MugenMountCandidateC {
                    kind: MugenCandidateKind::RawPage as u32,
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
                    if item.kind == MugenCandidateKind::RawPage as u32 {
                        parsed.push(MountCandidate::RawPage {
                            page_id: item.page_id,
                            score: item.score,
                        });
                    } else if item.kind == MugenCandidateKind::SynthSpan as u32
                        && !item.synth_tokens.is_null()
                        && item.n_tokens > 0
                    {
                        if let Ok(span) =
                            unsafe { ffi_try_slice(item.synth_tokens, item.n_tokens as usize) }
                        {
                            parsed.push(MountCandidate::SynthSpan {
                                tokens: span.to_vec(),
                                score: item.score,
                            });
                        }
                    }
                }
                let max_known = eng.allocator.next_page_id().checked_sub(1);
                Some(
                    sanitize_plugin_candidates(
                        parsed,
                        SanitizeConfig {
                            max_candidates: max_cands,
                            known_max_page_id: max_known,
                            strict_plugin_mode: false,
                        },
                    )
                    .unwrap_or_default(),
                )
            } else {
                None
            }
        });

        let check_warm_availability = eng.disk_session.is_some()
            || eng.any_historical_warm_kv
            || eng.tapped_layers.iter().any(|&b| b);

        let mut selected = Vec::new();
        let mut next_plugin_sig = eng.selected_plugin_signature.clone();

        let packed = if let Some(candidates) = plugin_candidates {
            let page_cost = u32::from(eng.config.geometry.page_tokens);
            let mut sorted_cands = candidates.clone();
            sorted_cands.sort_by(|a, b| {
                let sa = plugin_candidate_sig(a).2;
                let sb = plugin_candidate_sig(b).2;
                sb.total_cmp(&sa)
            });
            let mut proposed_sig: Vec<(u8, u64, f32)> = Vec::new();
            let mut rem_budget = eng.config.w_swap;
            for c in &sorted_cands {
                let cost = match c {
                    MountCandidate::RawPage { .. } => page_cost,
                    MountCandidate::SynthSpan { tokens, .. } => {
                        u32::try_from(tokens.len()).unwrap_or(u32::MAX)
                    }
                };
                if cost <= rem_budget {
                    rem_budget -= cost;
                    proposed_sig.push(plugin_candidate_sig(c));
                }
            }

            if stream && !eng.selected_plugin_signature.is_empty() {
                let mut cur_ids: Vec<(u8, u64)> = eng
                    .selected_plugin_signature
                    .iter()
                    .map(|&(k, id, _)| (k, id))
                    .collect();
                let mut prop_ids: Vec<(u8, u64)> =
                    proposed_sig.iter().map(|&(k, id, _)| (k, id)).collect();
                cur_ids.sort_unstable();
                prop_ids.sort_unstable();
                if cur_ids == prop_ids {
                    return MugenStatus::Ok;
                }
                let latest_scores: HashMap<(u8, u64), f32> = candidates
                    .iter()
                    .map(|c| {
                        let (k, id, s) = plugin_candidate_sig(c);
                        ((k, id), s)
                    })
                    .collect();
                let current_score: f32 = eng
                    .selected_plugin_signature
                    .iter()
                    .map(|&(k, id, prev_s)| latest_scores.get(&(k, id)).copied().unwrap_or(prev_s))
                    .sum();
                let proposed_score: f32 = proposed_sig.iter().map(|&(_, _, s)| s).sum();
                if !eng.repack_gate.should_swap(current_score, proposed_score) {
                    return MugenStatus::Ok;
                }
            }
            next_plugin_sig = proposed_sig;

            let demoted_cands: Vec<MountCandidate> = candidates
                .into_iter()
                .filter_map(|c| match c {
                    MountCandidate::RawPage { page_id, score }
                        if check_warm_availability && !eng.warm_page_set.contains(&page_id) =>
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

            let Ok(p) = pack_hybrid_budget(
                &demoted_cands,
                eng.config.w_swap,
                eng.config.geometry.page_tokens,
            ) else {
                return MugenStatus::ErrInternal;
            };
            p
        } else {
            next_plugin_sig.clear();
            let query_utf8 = eng.reconstruct_query_utf8(query);
            let mut ranked = eng.builtin_selector.rank_pages_hybrid(
                query,
                query_utf8.as_deref(),
                eng.active_query_key_sketch,
                now_ts,
            );
            if eng.builtin_selector.is_on_disk_backed() && !ranked.is_empty() {
                if let Some(ref ds) = eng.disk_session {
                    let rescore_cap = ranked.len().min(64);
                    let cand_ids: Vec<PageId> =
                        ranked.iter().take(rescore_cap).map(|&(id, _)| id).collect();
                    if let Ok(records) = ds.read_wal_records_cached(&cand_ids) {
                        let cand_refs: Vec<(PageId, &[TokenId], Option<&str>)> = records
                            .iter()
                            .map(|r| {
                                let txt = if r.utf8_text.is_empty() {
                                    None
                                } else {
                                    Some(r.utf8_text.as_str())
                                };
                                (r.page_id, r.tokens.as_slice(), txt)
                            })
                            .collect();
                        ranked = eng.builtin_selector.rescore_candidates_with_records(
                            &cand_refs,
                            query,
                            query_utf8.as_deref(),
                            eng.active_query_key_sketch,
                            now_ts,
                        );
                    }
                }
            }
            let limit = (eng.config.swap_capacity_pages() as usize).min(16);
            let has_overflow_scatter =
                ranked.len() > limit && limit >= 4 && ranked[limit].1 >= 0.12;
            let full_page_cap = if has_overflow_scatter {
                limit - 1
            } else {
                limit
            };
            let winners = select_top_pages_with_supersession(
                &ranked,
                full_page_cap,
                DEFAULT_SUPERSESSION_TIE_EPS,
            );

            if stream && !eng.selected_builtin_pages.is_empty() {
                let mut cur_ids = eng.selected_builtin_pages.clone();
                let mut prop_ids: Vec<PageId> = winners.iter().map(|(id, _)| *id).collect();
                cur_ids.sort_unstable();
                prop_ids.sort_unstable();
                if cur_ids == prop_ids {
                    return MugenStatus::Ok;
                }
                let current: f32 = ranked
                    .iter()
                    .filter(|(id, _)| eng.selected_builtin_pages.contains(id))
                    .map(|(_, score)| *score)
                    .sum();
                let proposed: f32 = winners.iter().map(|(_, score)| *score).sum();
                if !eng.repack_gate.should_swap(current, proposed) {
                    return MugenStatus::Ok;
                }
            }

            selected.extend(winners.iter().map(|(id, _)| *id));
            let selected_set: HashSet<PageId> = selected.iter().copied().collect();

            let mut base_candidates: Vec<MountCandidate> = winners
                .iter()
                .filter_map(|&(id, score)| eng.builtin_selector.page_candidate(id, score))
                .map(|c| match c {
                    MountCandidate::RawPage { page_id, score }
                        if check_warm_availability && !eng.warm_page_set.contains(&page_id) =>
                    {
                        let fallback_toks: Option<Vec<TokenId>> = eng
                            .page_tokens_store
                            .get(&page_id)
                            .map(|t| t.to_vec())
                            .or_else(|| {
                                eng.disk_session
                                    .as_ref()
                                    .and_then(|ds| ds.get_page_tokens_cached(page_id).ok())
                            });
                        fallback_toks
                            .filter(|toks| !toks.is_empty())
                            .map_or(MountCandidate::RawPage { page_id, score }, |tokens| {
                                MountCandidate::SynthSpan { tokens, score }
                            })
                    }
                    other => other,
                })
                .collect();

            let mut anchor_storage: Vec<(PageId, f32, Vec<TokenId>)> = Vec::new();
            if has_overflow_scatter {
                if is_high_entropy_global_query(&ranked) {
                    let rollup_hits = eng.rollup_engine.route_query(query, true, 2);
                    for hit in rollup_hits {
                        if !hit.tokens.is_empty() && hit.level > 0 {
                            base_candidates.push(MountCandidate::SynthSpan {
                                tokens: hit.tokens.into_iter().take(12).collect(),
                                score: 0.25 + f32::from(hit.level) * 0.05,
                            });
                        }
                    }
                }
                for &(pid, score) in &ranked {
                    if anchor_storage.len() >= 16 || score < 0.12 {
                        break;
                    }
                    if !selected_set.contains(&pid) {
                        let anchor_toks = if eng.builtin_selector.is_on_disk_backed() {
                            eng.disk_session
                                .as_ref()
                                .and_then(|ds| ds.get_page_tokens_cached(pid).ok())
                                .and_then(|raw| {
                                    eng.builtin_selector
                                        .extract_micro_anchor_from_tokens(&raw, 8)
                                })
                        } else {
                            eng.builtin_selector.extract_micro_anchor(pid, 8)
                        };
                        if let Some(toks) = anchor_toks {
                            if !toks.is_empty() {
                                anchor_storage.push((pid, score, toks));
                            }
                        }
                    }
                }
            }
            let micro_refs: Vec<MicroAnchorCandidate<'_>> = anchor_storage
                .iter()
                .map(|(pid, s, t)| MicroAnchorCandidate {
                    page_id: *pid,
                    tokens: t.as_slice(),
                    score: *s,
                })
                .collect();
            let page_tok_u32 = u32::from(eng.config.geometry.page_tokens);
            let reserve = if micro_refs.is_empty() {
                0
            } else {
                page_tok_u32
            };
            let effective_swap_budget = (limit as u32)
                .saturating_mul(page_tok_u32)
                .min(eng.config.w_swap);

            let Ok(p) = pack_hybrid_budget_with_micro_anchors(
                &base_candidates,
                &micro_refs,
                effective_swap_budget,
                eng.config.geometry.page_tokens,
                reserve,
                DEFAULT_SUPERSESSION_TIE_EPS,
            ) else {
                return MugenStatus::ErrInternal;
            };
            p
        };

        let synth_len = packed.synth_tokens.len() as u32;
        if eng.allocator.elastic_direct_borrow() {
            let mut dedup_raw = packed.raw_pages.clone();
            dedup_raw.sort_unstable();
            dedup_raw.dedup();
            let raw_toks =
                (dedup_raw.len() as u32).saturating_mul(u32::from(eng.config.geometry.page_tokens));
            let needed_z1 = raw_toks.saturating_add(synth_len);
            if needed_z1 > eng.config.w_swap {
                return MugenStatus::ErrCapacity;
            }
            let max_ring_for_mount = eng
                .allocator
                .total_window()
                .saturating_sub(eng.allocator.anchor_used())
                .saturating_sub(needed_z1);
            if eng.allocator.ring_used() > max_ring_for_mount {
                let mut reclaim_alloc = eng.allocator.clone();
                let Ok(reclaim_actions) =
                    reclaim_alloc.reclaim_borrowed_ring_to_capacity(max_ring_for_mount)
                else {
                    return MugenStatus::ErrCapacity;
                };
                if let Err(st) = commit_ring_actions_transactional(
                    eng,
                    reclaim_alloc,
                    reclaim_actions,
                    &[],
                    &[],
                    false,
                ) {
                    return st;
                }
            }
        }
        let Ok(mount_plan) =
            eng.allocator
                .plan_zone1_mount(&packed.raw_pages, synth_len, eng.step_tick)
        else {
            return MugenStatus::ErrCapacity;
        };

        // Retain already-preloaded WarmKv pages that stay mounted across turns (avoiding SSD re-reads
        // even if slot_start shifted and Re-RoPE is re-run) and batch-preload newly mounted WarmKv
        // pages from SSD in a single coalesced I/O pass (#111, F-D23).
        eng.preloaded_mounted_warm_pages.retain(|pid, _| {
            eng.warm_page_set.contains(pid)
                && mount_plan
                    .mounted_pages
                    .iter()
                    .any(|&(mpid, _)| mpid == *pid)
        });
        if let Some(ref mut ds) = eng.disk_session {
            let retained_pids: Vec<PageId> =
                eng.preloaded_mounted_warm_pages.keys().copied().collect();
            if !retained_pids.is_empty() {
                ds.touch_warm_pages(&retained_pids, eng.step_tick);
            }
            let dma_warm_pids: Vec<PageId> = mount_plan
                .mounted_pages
                .iter()
                .map(|&(pid, _)| pid)
                .filter(|pid| {
                    eng.warm_page_set.contains(pid)
                        && !eng.preloaded_mounted_warm_pages.contains_key(pid)
                })
                .collect();
            if !dma_warm_pids.is_empty() {
                if let Ok((pages, _)) = ds.read_warm_pages_coalesced(&dma_warm_pids, eng.step_tick)
                {
                    for (pid, full_page) in pages {
                        eng.preloaded_mounted_warm_pages.insert(pid, full_page);
                    }
                }
            }
        }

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
        eng.last_turn_prefill_tokens = packed.synth_tokens;
        eng.selected_builtin_pages = selected;
        eng.selected_plugin_signature = next_plugin_sig;
        if let Some((_, applied)) = request {
            unsafe { ptr::write(applied, 1) };
        }

        let z1_base = if eng.allocator.elastic_direct_borrow() {
            eng.allocator.anchor_used()
        } else {
            eng.config.w_pin
        };
        let (prefill_slot_start, n_prefill_tokens) = match mount_plan.synth_slot_range {
            Some((s, e)) => (s, e - s),
            None => (z1_base + mount_plan.zone1_used, 0),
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

/// Observes a newly generated streaming token (`token_id` + decoded `utf8_fragment`) through
/// `StreamRepackGate`, signaling when `<think>` / `</think>`, a sentence/line delimiter, or a
/// novel identifier warrants repacking Zone 1 (`mugen_prepare_turn_or_stream`).
///
/// # Safety
/// `engine` and `out_should_repack` must be non-null; `utf8_fragment` must be non-null if `utf8_len > 0`;
/// `out_reason` may be null or a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn mugen_observe_stream_token(
    engine: *mut MugenEngine,
    token_id: u32,
    utf8_fragment: *const c_char,
    utf8_len: usize,
    is_novel_token: u8,
    out_should_repack: *mut u8,
    out_reason: *mut MugenRepackReasonC,
) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null() || out_should_repack.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        if utf8_len > 0 && utf8_fragment.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let eng = unsafe { &mut *engine };
        let frag_owned = if utf8_len > 0 {
            let raw = match unsafe { ffi_try_slice(utf8_fragment.cast::<u8>(), utf8_len) } {
                Ok(s) => s,
                Err(st) => return st,
            };
            assemble_valid_utf8_with_carry(&[raw.to_vec()], &mut eng.stream_utf8_carry)
        } else {
            String::new()
        };
        let trigger = eng
            .repack_gate
            .observe_filtered(token_id, &frag_owned, is_novel_token != 0);

        let (flag, reason) = match trigger {
            Some(RepackTriggerReason::ThinkStart) => (1u8, MugenRepackReasonC::ThinkStart),
            Some(RepackTriggerReason::ThinkEnd) => (1u8, MugenRepackReasonC::ThinkEnd),
            Some(RepackTriggerReason::Delimiter) => (1u8, MugenRepackReasonC::Delimiter),
            Some(RepackTriggerReason::NovelIdentifier) => {
                (1u8, MugenRepackReasonC::NovelIdentifier)
            }
            None => (0u8, MugenRepackReasonC::None),
        };

        unsafe {
            ptr::write(out_should_repack, flag);
            if !out_reason.is_null() {
                ptr::write(out_reason, reason);
            }
        }
        MugenStatus::Ok
    })
}

/// Copies out the Zone 1 `(page_id, slot_start, n_tokens, is_reused)` mount assignments.
///
/// # Safety
/// `engine` and `out_count` must be non-null; if `max_mounts > 0`, `out_mounts` must be writable.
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
/// `[prefill_slot_start, prefill_slot_start + n_prefill_tokens)`.
///
/// # Safety
/// `engine` and `out_count` must be non-null; if `max_tokens > 0`, `out_tokens` must be writable.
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
        let total = eng.last_turn_prefill_tokens.len();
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
                ptr::copy_nonoverlapping(eng.last_turn_prefill_tokens.as_ptr(), out_tokens, total);
            }
        }
        MugenStatus::Ok
    })
}

/// Materializes a Zone 1 mounted page's `(K, V)` for `layer_idx` (reading from `DiskSessionStore`
/// on SSD when active, or from in-memory Warm store otherwise), verifying CRC32C, dequantizing
/// `(K_pre, V)`, and applying vectorized `Re-RoPE` at `slot_start`.
///
/// # Safety
/// `engine`, `out_k_rot`, and `out_v` must be valid writable pointers for `n_floats` elements.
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

        let quant = eng.config.geometry.quant_type;
        let mut k_buf = vec![0.0_f32; n_floats];
        let mut v_buf = vec![0.0_f32; n_floats];

        if let Some(full_page) = eng.preloaded_mounted_warm_pages.get(&page_id) {
            let Some(ref ds) = eng.disk_session else {
                return MugenStatus::ErrInternal;
            };
            let lt_bytes = ds.layer_tensor_q_bytes();
            let k_start = usize::from(layer_idx) * (lt_bytes * 2);
            let k_end = k_start + lt_bytes;
            let v_end = k_end + lt_bytes;
            if v_end > full_page.len() {
                return MugenStatus::ErrCorrupt;
            }
            if dequantize_tensor(&full_page[k_start..k_end], n_floats, quant, &mut k_buf).is_err() {
                return MugenStatus::ErrCorrupt;
            }
            if dequantize_tensor(&full_page[k_end..v_end], n_floats, quant, &mut v_buf).is_err() {
                return MugenStatus::ErrCorrupt;
            }
        } else if let Some(ref mut ds) = eng.disk_session {
            let Ok((kq, vq)) = ds.read_warm_layer_kv(page_id, layer_idx, eng.step_tick) else {
                return MugenStatus::ErrCorrupt;
            };
            if dequantize_tensor(&kq, n_floats, quant, &mut k_buf).is_err() {
                return MugenStatus::ErrCorrupt;
            }
            if dequantize_tensor(&vq, n_floats, quant, &mut v_buf).is_err() {
                return MugenStatus::ErrCorrupt;
            }
        } else {
            let Some(stored) = eng.evicted_warm_kv.get(&(page_id, layer_idx)) else {
                return MugenStatus::ErrCorrupt;
            };
            if crc32c(&stored.k_pre_q) != stored.k_crc32c || crc32c(&stored.v_q) != stored.v_crc32c
            {
                return MugenStatus::ErrCorrupt;
            }
            if dequantize_tensor(&stored.k_pre_q, n_floats, quant, &mut k_buf).is_err() {
                return MugenStatus::ErrCorrupt;
            }
            if dequantize_tensor(&stored.v_q, n_floats, quant, &mut v_buf).is_err() {
                return MugenStatus::ErrCorrupt;
            }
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

/// Computes and activates a Dual-Pooled 128-bit `KeySimHash128` probe from Pre-RoPE query/key
/// floats `k_or_q_pre_ptr[0..n_floats]` (`n_floats` must be a positive multiple of `n_head_kv * head_dim`)
/// for hybrid lexical + semantic Zone 1 retrieval (`#72`).
///
/// # Safety
/// `engine` and `k_or_q_pre_ptr` must be valid non-null pointers for `n_floats` elements.
#[no_mangle]
pub unsafe extern "C" fn mugen_set_query_key_probe(
    engine: *mut MugenEngine,
    layer_idx: u16,
    k_or_q_pre_ptr: *const f32,
    n_floats: usize,
) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null() || k_or_q_pre_ptr.is_null() {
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
        let slice = match unsafe { ffi_try_slice(k_or_q_pre_ptr, n_floats) } {
            Ok(s) => s,
            Err(st) => return st,
        };
        if slice.iter().any(|x| !x.is_finite()) {
            return MugenStatus::ErrCorrupt;
        }
        eng.active_query_key_sketch =
            compute_query_probe_sketch(slice, per_tok, eng.key_center.mean()).map(|sk| sk.0);
        MugenStatus::Ok
    })
}

/// Clears any active query Pre-RoPE Key probe sketch on `engine` (`#72`).
///
/// # Safety
/// `engine` must be a valid non-null `MugenEngine` pointer.
#[no_mangle]
pub unsafe extern "C" fn mugen_clear_query_key_probe(engine: *mut MugenEngine) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let eng = unsafe { &mut *engine };
        eng.active_query_key_sketch = None;
        MugenStatus::Ok
    })
}

/// Enables (`enabled != 0`) or disables (`enabled == 0`) elastic direct-first Zone 2 borrowing
/// of unused Zone 0 / Zone 1 slots (`#98`–`#100`). When disabling while borrowed slots are in use,
/// excess ring tokens are reclaimed transactionally down to `w_ring`.
///
/// # Safety
/// `engine` must be a valid non-null `MugenEngine` pointer.
#[no_mangle]
pub unsafe extern "C" fn mugen_engine_set_elastic_direct(
    engine: *mut MugenEngine,
    enabled: u8,
) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let eng = unsafe { &mut *engine };
        let want = enabled != 0;
        if !want && eng.allocator.ring_used() > eng.config.w_ring {
            let mut reclaim_alloc = eng.allocator.clone();
            let Ok(reclaim_actions) =
                reclaim_alloc.reclaim_borrowed_ring_to_capacity(eng.config.w_ring)
            else {
                return MugenStatus::ErrCapacity;
            };
            reclaim_alloc.set_elastic_direct_borrow(false);
            if let Err(st) = commit_ring_actions_transactional(
                eng,
                reclaim_alloc,
                reclaim_actions,
                &[],
                &[],
                false,
            ) {
                return st;
            }
            return MugenStatus::Ok;
        }
        eng.allocator.set_elastic_direct_borrow(want);
        MugenStatus::Ok
    })
}

/// Queries whether elastic direct-first slot borrowing is enabled (`1` or `0`).
///
/// # Safety
/// `engine` and `out_enabled` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn mugen_engine_get_elastic_direct(
    engine: *const MugenEngine,
    out_enabled: *mut u8,
) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null() || out_enabled.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let eng = unsafe { &*engine };
        unsafe {
            ptr::write(out_enabled, u8::from(eng.allocator.elastic_direct_borrow()));
        }
        MugenStatus::Ok
    })
}

/// Queries the current live Zone 2 `ring_used` token count from the engine allocator.
///
/// # Safety
/// `engine` and `out_ring_used` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn mugen_engine_ring_used(
    engine: *const MugenEngine,
    out_ring_used: *mut u32,
) -> MugenStatus {
    guard_ffi(|| {
        if engine.is_null() || out_ring_used.is_null() {
            return MugenStatus::ErrNullPtr;
        }
        let eng = unsafe { &*engine };
        unsafe {
            ptr::write(out_ring_used, eng.allocator.ring_used());
        }
        MugenStatus::Ok
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mugen_core::rope::RopeTable;

    #[test]
    fn f_d23_coalesced_warm_kv_batch_preload_matches_per_layer_reads_in_single_span() {
        unsafe {
            let mut cfg_uninit = std::mem::MaybeUninit::<MugenConfigC>::uninit();
            assert_eq!(
                mugen_default_config(cfg_uninit.as_mut_ptr()),
                MugenStatus::Ok
            );
            let mut cfg = cfg_uninit.assume_init();
            cfg.n_layer = 4;
            cfg.n_head_kv = 2;
            cfg.head_dim = 32;
            cfg.page_tokens = 32;
            cfg.w_pin = 32;
            cfg.w_swap = 256; // 8 pages
            cfg.w_ring = 32;
            cfg.evict_batch_pages = 1;

            let dir = std::env::temp_dir().join(format!("mugen_fd23_sess_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let c_dir = std::ffi::CString::new(dir.to_str().unwrap()).unwrap();
            let weights = [0x77_u8; 16];

            let mut eng: *mut MugenEngine = ptr::null_mut();
            assert_eq!(
                mugen_engine_open_session(&cfg, c_dir.as_ptr(), weights.as_ptr(), 1234, &mut eng),
                MugenStatus::Ok
            );

            let per_tok = usize::from(cfg.n_head_kv) * usize::from(cfg.head_dim);
            let page_floats = usize::from(cfg.page_tokens) * per_tok;
            let needle_tok = 99123_u32;

            // Stream 9 pages (288 tokens) with tapped Pre-RoPE KV -> evicts 8 contiguous WarmKv pages (0..8)
            for p in 0..9u32 {
                let mut toks = [10_000 + p * 100; 32];
                toks[0] = needle_tok;
                let logical_base = u64::from(p) * 32;
                for l in 0..cfg.n_layer {
                    let k_pre: Vec<f32> = (0..page_floats)
                        .map(|i| ((p as usize * 13 + usize::from(l) * 7 + i) as f32 * 0.017).sin())
                        .collect();
                    let v_raw: Vec<f32> = (0..page_floats)
                        .map(|i| ((p as usize * 19 + usize::from(l) * 5 + i) as f32 * 0.013).cos())
                        .collect();
                    assert_eq!(
                        mugen_tap_pre_rope(
                            eng,
                            l,
                            logical_base,
                            k_pre.as_ptr(),
                            v_raw.as_ptr(),
                            page_floats,
                        ),
                        MugenStatus::Ok
                    );
                }
                let mut ev = 0u32;
                let mut sh = 0u32;
                assert_eq!(
                    mugen_step_ring(eng, toks.as_ptr(), 32, &mut ev, &mut sh),
                    MugenStatus::Ok
                );
            }

            // Verify DiskSessionStore::read_warm_pages_coalesced reads all 8 contiguous pages in 1 I/O span
            let pids: Vec<PageId> = (0..8).collect();
            let (_, stats) = (*eng)
                .disk_session
                .as_mut()
                .unwrap()
                .read_warm_pages_coalesced(&pids, 100)
                .unwrap();
            assert_eq!(stats.requested_slots, 8);
            assert_eq!(
                stats.io_spans_issued, 1,
                "F-D23: 8 WarmKv pages coalesced into 1 SSD read"
            );

            // Mount into Zone 1 via mugen_prepare_zone1 -> populates preloaded_mounted_warm_pages
            let q = [needle_tok];
            let mut plan = MugenTurnPlanC::default();
            let mut applied = 0u8;
            assert_eq!(
                mugen_prepare_zone1(eng, q.as_ptr(), 1, 0, &mut plan, &mut applied),
                MugenStatus::Ok
            );
            assert_eq!(applied, 1);
            assert_eq!(plan.n_dma_pages, 8);
            assert_eq!((*eng).preloaded_mounted_warm_pages.len(), 8);

            // Compare preloaded materialize against fallback non-preloaded materialize bit-for-bit
            for pid in 0..8u64 {
                for l in 0..cfg.n_layer {
                    let mut k_fast = vec![0.0_f32; page_floats];
                    let mut v_fast = vec![0.0_f32; page_floats];
                    assert_eq!(
                        mugen_materialize_mounted_page_kv(
                            eng,
                            pid,
                            l,
                            k_fast.as_mut_ptr(),
                            v_fast.as_mut_ptr(),
                            page_floats,
                        ),
                        MugenStatus::Ok
                    );
                    let saved = (*eng).preloaded_mounted_warm_pages.remove(&pid).unwrap();
                    let mut k_slow = vec![0.0_f32; page_floats];
                    let mut v_slow = vec![0.0_f32; page_floats];
                    assert_eq!(
                        mugen_materialize_mounted_page_kv(
                            eng,
                            pid,
                            l,
                            k_slow.as_mut_ptr(),
                            v_slow.as_mut_ptr(),
                            page_floats,
                        ),
                        MugenStatus::Ok
                    );
                    (*eng).preloaded_mounted_warm_pages.insert(pid, saved);
                    assert_eq!(k_fast, k_slow, "F-D23 K_rot bit-identical parity");
                    assert_eq!(v_fast, v_slow, "F-D23 V bit-identical parity");
                }
            }

            mugen_engine_destroy(eng);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn f_d06_to_f_d10_ffi_524k_lazy_session_roundtrip_and_tap_guard() {
        unsafe {
            assert_eq!(core::mem::size_of::<MugenConfigC>(), 40);
            let mut cfg_uninit = std::mem::MaybeUninit::<MugenConfigC>::uninit();
            assert_eq!(
                mugen_default_config(cfg_uninit.as_mut_ptr()),
                MugenStatus::Ok
            );
            let mut cfg = cfg_uninit.assume_init();
            cfg.w_ring = 524_288;

            let dir = std::env::temp_dir().join(format!("mugen_524k_sess_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let c_dir = std::ffi::CString::new(dir.to_str().unwrap()).unwrap();
            let weights = [0x42_u8; 16];

            let t0 = std::time::Instant::now();
            let mut eng: *mut MugenEngine = ptr::null_mut();
            assert_eq!(
                mugen_engine_open_session(&cfg, c_dir.as_ptr(), weights.as_ptr(), 777, &mut eng),
                MugenStatus::Ok
            );
            assert!(
                t0.elapsed().as_millis() < 100,
                "F-D08 fast 524k lazy startup"
            );
            assert!(!(*eng).rope_table.is_cache_allocated());

            let dummy = vec![0.125_f32; 1024];
            assert_eq!(
                mugen_tap_pre_rope(eng, 0, 0, dummy.as_ptr(), dummy.as_ptr(), dummy.len()),
                MugenStatus::ErrCapacity
            );

            let toks = [301_u32, 302, 303, 304, 305];
            let mut ev = 0_u32;
            let mut sh = 0_u32;
            assert_eq!(
                mugen_step_ring(eng, toks.as_ptr(), 5, &mut ev, &mut sh),
                MugenStatus::Ok
            );
            assert_eq!(ev, 0);
            assert_eq!(mugen_engine_flush_session(eng), MugenStatus::Ok);
            mugen_engine_destroy(eng);

            let mut eng2: *mut MugenEngine = ptr::null_mut();
            assert_eq!(
                mugen_engine_open_session(&cfg, c_dir.as_ptr(), weights.as_ptr(), 777, &mut eng2),
                MugenStatus::Ok
            );
            let mut lstart = 0_u64;
            let mut count = 0_u32;
            let mut ulen = 0_usize;
            assert_eq!(
                mugen_take_restored_ring_tail(
                    eng2,
                    &mut lstart,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                    &mut count,
                    ptr::null_mut(),
                    0,
                    &mut ulen,
                ),
                MugenStatus::Ok
            );
            assert_eq!(count, 5);
            mugen_engine_destroy(eng2);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
    use mugen_core::quant::cosine_similarity;
    use std::ffi::CString;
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
                        kind: MugenCandidateKind::RawPage as u32,
                        page_id: 0,
                        synth_tokens: ptr::null(),
                        n_tokens: 0,
                        score: 0.95,
                    },
                );
                ptr::write(
                    out_candidates.add(1),
                    MugenMountCandidateC {
                        kind: MugenCandidateKind::SynthSpan as u32,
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
            assert!(cosine_similarity(&ring_k, &expected_tok32_k) > 0.99);

            let q = [10u32, 11, 12];
            let mut plan1 = MugenTurnPlanC::default();
            assert_eq!(
                mugen_prepare_turn_or_stream(eng, q.as_ptr(), q.len() as u32, &mut plan1),
                MugenStatus::Ok
            );
            assert_eq!(plan1.n_dma_pages, 1);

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

            let mut p0 = 0u32;
            let mut p1 = 0u32;
            assert_eq!(
                mugen_pin_anchor_tokens(eng, 12, &mut p0, &mut p1),
                MugenStatus::Ok
            );
            assert_eq!((p0, p1), (4, 16));

            let mut bad_k = vec![0.5_f32; 32 * 32];
            bad_k[15 * 32] = 70_000.0_f32;
            let ok_v = vec![0.25_f32; 32 * 32];
            assert_eq!(
                mugen_tap_pre_rope(eng, 0, 16, bad_k.as_ptr(), ok_v.as_ptr(), bad_k.len()),
                MugenStatus::ErrCorrupt
            );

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

            let next_batch: Vec<u32> = (48..80).collect();
            assert_eq!(
                mugen_tap_pre_rope(eng, 0, 48, good_k.as_ptr(), ok_v.as_ptr(), good_k.len()),
                MugenStatus::Ok
            );
            assert_eq!(
                mugen_step_ring(eng, next_batch.as_ptr(), 32, &mut ev, &mut sh),
                MugenStatus::Ok
            );
            assert_eq!(evict_state, (1, 16));

            assert_eq!(
                mugen_engine_set_memory_limits(eng, 4096, 32 * 1024),
                MugenStatus::Ok
            );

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
            }

            let q0: Vec<u32> = (16..24).collect();
            let mut plan = MugenTurnPlanC::default();
            assert_eq!(
                mugen_prepare_turn_or_stream(eng, q0.as_ptr(), q0.len() as u32, &mut plan),
                MugenStatus::Ok
            );
            assert_eq!(plan.n_dma_pages, 0);
            assert_eq!(plan.n_prefill_tokens, 32);

            mugen_engine_destroy(eng);
        }
    }

    #[test]
    fn stream_rescores_cold_pages_with_the_same_query_before_replacing() {
        unsafe {
            let mut cfg = std::mem::zeroed::<MugenConfigC>();
            assert_eq!(mugen_default_config(&mut cfg), MugenStatus::Ok);
            cfg.w_swap = u32::from(cfg.page_tokens);
            let mut eng = ptr::null_mut();
            assert_eq!(mugen_engine_create(&cfg, &mut eng), MugenStatus::Ok);
            let first = vec![100; cfg.page_tokens as usize];
            let second = vec![200; cfg.page_tokens as usize];
            let now = SystemClock.now_unix_secs();
            let select = |query: &[u32], stream| {
                let mut plan = MugenTurnPlanC::default();
                let mut applied = 0;
                assert_eq!(
                    mugen_prepare_zone1(
                        eng,
                        query.as_ptr(),
                        query.len() as u32,
                        stream,
                        &mut plan,
                        &mut applied
                    ),
                    MugenStatus::Ok
                );
                applied
            };
            (*eng)
                .builtin_selector
                .on_page_evicted(0, &first, 1.0, TierState::ColdTok, now - 60);
            assert_eq!(select(&first, 0), 1);
            (*eng)
                .builtin_selector
                .on_page_evicted(1, &second, 1.0, TierState::ColdTok, now);
            // An additional page with identical content wins on recency alone.
            (*eng)
                .builtin_selector
                .on_page_evicted(2, &first, 1.0, TierState::ColdTok, now);
            assert_eq!(select(&second, 1), 0);
            (*eng).repack_gate.observe(3, "<think>");
            assert_eq!(select(&first, 1), 0);
            assert_eq!((*eng).selected_builtin_pages, vec![0]);
            assert_eq!(select(&second, 1), 1);
            assert_eq!((*eng).last_turn_prefill_tokens, second);
            (*eng).repack_gate.observe(4, "</think>");
            (*eng).repack_gate.observe(5, "<think>");
            assert_eq!(select(&first, 1), 0);
            assert_eq!(select(&first, 0), 1);
            assert_eq!((*eng).last_turn_prefill_tokens, first);
            mugen_engine_destroy(eng);
        }
    }

    #[test]
    fn disk_session_ffi_persistence_restart_utf8_and_stream_repack_gate() {
        unsafe {
            let dir =
                std::env::temp_dir().join(format!("mugen_ffi_disk_sess_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let dir_c = CString::new(dir.to_string_lossy().as_bytes()).unwrap();

            let mut cfg = std::mem::zeroed::<MugenConfigC>();
            assert_eq!(mugen_default_config(&mut cfg), MugenStatus::Ok);
            cfg.n_layer = 2;
            cfg.n_head_kv = 2;
            cfg.head_dim = 32;
            cfg.page_tokens = 32;
            cfg.w_pin = 32;
            cfg.w_swap = 64;
            cfg.w_ring = 32;
            cfg.evict_batch_pages = 1;

            let per_tok = usize::from(cfg.n_head_kv) * usize::from(cfg.head_dim); // 64
            let page_floats = usize::from(cfg.page_tokens) * per_tok; // 1024
            let weights_hash = [0xABu8; 16];

            let ref_k0: Vec<f32> = (0..page_floats)
                .map(|i| ((i as f32 + 1.0) * 0.04).sin())
                .collect();
            let ref_v0: Vec<f32> = (0..page_floats)
                .map(|i| ((i as f32 + 2.0) * 0.03).cos())
                .collect();

            // Run 1: open SSD session, tap layer 0 (leaving layer 1 untapped!), stream 32 tokens + Japanese UTF-8, destroy
            {
                let mut eng: *mut MugenEngine = ptr::null_mut();
                assert_eq!(
                    mugen_engine_open_session(
                        &cfg,
                        dir_c.as_ptr(),
                        weights_hash.as_ptr(),
                        0xCAFE_BABE,
                        &mut eng
                    ),
                    MugenStatus::Ok
                );

                // Concurrent open on same directory from second handle MUST fail closed with ErrCapacity
                let mut eng2: *mut MugenEngine = ptr::null_mut();
                assert_eq!(
                    mugen_engine_open_session(
                        &cfg,
                        dir_c.as_ptr(),
                        weights_hash.as_ptr(),
                        0xCAFE_BABE,
                        &mut eng2
                    ),
                    MugenStatus::ErrCapacity
                );

                // Stream repack gate check (<think> boundary across 2 tokens)
                let mut should_repack = 0u8;
                let mut reason = MugenRepackReasonC::None;
                assert_eq!(
                    mugen_observe_stream_token(
                        eng,
                        1,
                        b"<thi".as_ptr().cast::<c_char>(),
                        4,
                        1,
                        &mut should_repack,
                        &mut reason
                    ),
                    MugenStatus::Ok
                );
                assert_eq!(should_repack, 0);
                assert_eq!(
                    mugen_observe_stream_token(
                        eng,
                        2,
                        b"nk>".as_ptr().cast::<c_char>(),
                        3,
                        1,
                        &mut should_repack,
                        &mut reason
                    ),
                    MugenStatus::Ok
                );
                assert_eq!(should_repack, 1);
                assert_eq!(reason, MugenRepackReasonC::ThinkStart);

                assert_eq!(
                    mugen_tap_pre_rope(eng, 0, 0, ref_k0.as_ptr(), ref_v0.as_ptr(), page_floats),
                    MugenStatus::Ok
                );
                // Multi-token UTF-8 BPE split check (`D53-1`): 'あ' = [0xE3, 0x81] + [0x82]
                assert_eq!(
                    mugen_observe_stream_token(
                        eng,
                        3,
                        [0xE3u8, 0x81].as_ptr().cast::<c_char>(),
                        2,
                        1,
                        &mut should_repack,
                        &mut reason
                    ),
                    MugenStatus::Ok
                );
                assert_eq!(
                    mugen_observe_stream_token(
                        eng,
                        4,
                        [0x82u8].as_ptr().cast::<c_char>(),
                        1,
                        1,
                        &mut should_repack,
                        &mut reason
                    ),
                    MugenStatus::Ok
                );

                // Heuristic multi-token splitting via mugen_step_ring_with_text MUST fail closed (`D52-6`)
                let p0_toks: Vec<u32> = (5000..5032).collect();
                let p1_toks: Vec<u32> = (6000..6032).collect();
                let text0 = "秘密の合言葉は無限ページングです。";
                let mut ev = 0u32;
                let mut sh = 0u32;
                assert_eq!(
                    mugen_step_ring_with_text(
                        eng,
                        p0_toks.as_ptr(),
                        32,
                        text0.as_ptr().cast::<c_char>(),
                        text0.len(),
                        &mut ev,
                        &mut sh
                    ),
                    MugenStatus::ErrInvalidConfig
                );

                // Exact per-token byte lengths via mugen_step_ring_with_token_texts (`D52-6`)
                let mut p0_lens = [0u32; 32];
                p0_lens[0] = 6; // "秘密" (6 bytes) on token 0
                p0_lens[1] = (text0.len() - 6) as u32; // remainder on token 1
                assert_eq!(
                    mugen_step_ring_with_token_texts(
                        eng,
                        p0_toks.as_ptr(),
                        p0_lens.as_ptr(),
                        32,
                        text0.as_ptr().cast::<c_char>(),
                        text0.len(),
                        &mut ev,
                        &mut sh
                    ),
                    MugenStatus::Ok
                );

                // Uneven per-token byte pieces on p1 (`D53-4`): token 0 = "A" (1B), token 31 = "BCDEFG" (6B)
                let text1 = "ABCDEFG";
                let mut p1_lens = [0u32; 32];
                p1_lens[0] = 1;
                p1_lens[31] = 6;
                assert_eq!(
                    mugen_step_ring_with_token_texts(
                        eng,
                        p1_toks.as_ptr(),
                        p1_lens.as_ptr(),
                        32,
                        text1.as_ptr().cast::<c_char>(),
                        text1.len(),
                        &mut ev,
                        &mut sh
                    ),
                    MugenStatus::Ok
                );
                assert_eq!(ev, 1);
                assert_eq!(mugen_engine_flush_session(eng), MugenStatus::Ok);
                mugen_engine_destroy(eng);
            }

            // Run 2: Reopen SSD session -> verify exact per-token byte lengths (`D53-4`) and Warm KV!
            {
                let mut eng: *mut MugenEngine = ptr::null_mut();
                assert_eq!(
                    mugen_engine_open_session(
                        &cfg,
                        dir_c.as_ptr(),
                        weights_hash.as_ptr(),
                        0xCAFE_BABE,
                        &mut eng
                    ),
                    MugenStatus::Ok
                );
                let mut restored_pages = 0u64;
                let mut next_pos = 0u64;
                assert_eq!(
                    mugen_get_restored_session_info(eng, &mut restored_pages, &mut next_pos),
                    MugenStatus::Ok
                );
                assert_eq!(restored_pages, 1);
                assert_eq!(next_pos, 32);

                let mut p0_len = 0u32;
                let mut p0_copy = vec![0u32; 32];
                assert_eq!(
                    mugen_get_page_tokens(eng, 0, p0_copy.as_mut_ptr(), 32, &mut p0_len),
                    MugenStatus::Ok
                );
                assert_eq!(p0_len, 32);
                assert_eq!(p0_copy[0], 5000);

                let mut tail_pos = 0u64;
                let mut tail_cnt = 0u32;
                let mut tail_ulen = 0usize;
                assert_eq!(
                    mugen_take_restored_ring_tail(
                        eng,
                        &mut tail_pos,
                        ptr::null_mut(),
                        ptr::null_mut(),
                        0,
                        &mut tail_cnt,
                        ptr::null_mut(),
                        0,
                        &mut tail_ulen
                    ),
                    MugenStatus::Ok
                );
                assert_eq!(tail_pos, 32);
                assert_eq!(tail_cnt, 32);
                assert_eq!(tail_ulen, 7);

                let mut tail_buf = vec![0u32; 32];
                let mut tail_lens = vec![0u32; 32];
                let mut tail_utf8 = vec![0u8; 7];
                assert_eq!(
                    mugen_take_restored_ring_tail(
                        eng,
                        &mut tail_pos,
                        tail_buf.as_mut_ptr(),
                        tail_lens.as_mut_ptr(),
                        32,
                        &mut tail_cnt,
                        tail_utf8.as_mut_ptr().cast::<c_char>(),
                        7,
                        &mut tail_ulen
                    ),
                    MugenStatus::Ok
                );
                assert_eq!(tail_buf[0], 6000);
                assert_eq!(tail_buf[31], 6031);
                assert_eq!(tail_lens[0], 1);
                assert_eq!(tail_lens[31], 6);
                assert_eq!(&tail_utf8, b"ABCDEFG");

                let q = [5001u32, 5002, 5003, 5004];
                let mut plan = MugenTurnPlanC::default();
                assert_eq!(
                    mugen_prepare_turn_or_stream(eng, q.as_ptr(), 4, &mut plan),
                    MugenStatus::Ok
                );
                assert_eq!(plan.n_dma_pages, 1);

                let mut k_out = vec![0.0_f32; page_floats];
                let mut v_out = vec![0.0_f32; page_floats];
                assert_eq!(
                    mugen_materialize_mounted_page_kv(
                        eng,
                        0,
                        0,
                        k_out.as_mut_ptr(),
                        v_out.as_mut_ptr(),
                        page_floats
                    ),
                    MugenStatus::Ok
                );
                let rope_ref = RopeTable::new(
                    cfg.w_pin + cfg.w_swap + cfg.w_ring,
                    cfg.head_dim,
                    cfg.rope_freq_base,
                    cfg.rope_freq_scale,
                    RopeStyle::NeoXHalfSplit,
                )
                .unwrap();
                let mut exp_k = ref_k0.clone();
                rope_ref
                    .apply_page_in_place(&mut exp_k, cfg.page_tokens, cfg.n_head_kv, 32)
                    .unwrap();
                assert!(cosine_similarity(&k_out, &exp_k) > 0.99);
                assert!(cosine_similarity(&v_out, &ref_v0) > 0.99);

                // Untapped layer 1 MUST fail closed with ErrCorrupt even after reopen from SSD!
                assert_eq!(
                    mugen_materialize_mounted_page_kv(
                        eng,
                        0,
                        1,
                        k_out.as_mut_ptr(),
                        v_out.as_mut_ptr(),
                        page_floats
                    ),
                    MugenStatus::ErrCorrupt
                );

                mugen_engine_destroy(eng);
            }

            // Devin D52-1 + D53-2 regression test:
            // 1) Pre-eviction session with non-zero pinned prefix (logical_start = 16) preserves logical_start = 16
            //    on reopen so mugen_tap_pre_rope(16) + mugen_read_ring_kv(0) match!
            // 2) Shrinking w_ring from 64 -> 32 and stopping mid-replay preserves the unreplayed tail!
            let pre_dir =
                std::env::temp_dir().join(format!("mugen_ffi_pre_evict_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&pre_dir);
            let pre_c = std::ffi::CString::new(pre_dir.to_string_lossy().as_bytes()).unwrap();
            let mut cfg_shrunk = cfg;
            cfg_shrunk.sink_tokens = 4;
            let mut cfg64 = cfg_shrunk;
            cfg64.w_ring = 64;
            {
                let mut e1: *mut MugenEngine = ptr::null_mut();
                assert_eq!(
                    mugen_engine_open_session(
                        &cfg64,
                        pre_c.as_ptr(),
                        weights_hash.as_ptr(),
                        99,
                        &mut e1
                    ),
                    MugenStatus::Ok
                );
                // Pin 12 extra tokens -> Zone 0 anchor_used = 4 + 12 = 16 -> ring_logical_start = 16!
                let mut s0 = 0u32;
                let mut s1 = 0u32;
                assert_eq!(
                    mugen_pin_anchor_tokens(e1, 12, &mut s0, &mut s1),
                    MugenStatus::Ok
                );
                assert_eq!(s1, 16);

                // Stream 60 tokens (< w_ring=64 -> 0 pages evicted!) starting at logical 16
                let t60: Vec<u32> = (7000..7060).collect();
                let mut ev = 0u32;
                let mut sh = 0u32;
                assert_eq!(
                    mugen_step_ring(e1, t60.as_ptr(), 60, &mut ev, &mut sh),
                    MugenStatus::Ok
                );
                assert_eq!(ev, 0);
                mugen_engine_destroy(e1);
            }
            // Reopen with shrunk w_ring = 32 (`cfg`), replay ONLY the first 40 tokens (evicting 1 page [16..48),
            // leaving [48..56) in FIFO and [56..76) = 20 tokens STILL UNREPLAYED!), and destroy mid-replay!
            {
                let mut e2: *mut MugenEngine = ptr::null_mut();
                assert_eq!(
                    mugen_engine_open_session(
                        &cfg_shrunk,
                        pre_c.as_ptr(),
                        weights_hash.as_ptr(),
                        99,
                        &mut e2
                    ),
                    MugenStatus::Ok
                );
                let mut pages = 0u64;
                let mut npos = 0u64;
                assert_eq!(
                    mugen_get_restored_session_info(e2, &mut pages, &mut npos),
                    MugenStatus::Ok
                );
                assert_eq!(pages, 0);
                assert_eq!(npos, 16); // D52-1: preserved non-zero logical_start!

                let mut tpos = 0u64;
                let mut tcnt = 0u32;
                let mut tbuf = vec![0u32; 60];
                assert_eq!(
                    mugen_take_restored_ring_tail(
                        e2,
                        &mut tpos,
                        tbuf.as_mut_ptr(),
                        ptr::null_mut(),
                        60,
                        &mut tcnt,
                        ptr::null_mut(),
                        0,
                        ptr::null_mut()
                    ),
                    MugenStatus::Ok
                );
                assert_eq!(tpos, 16);
                assert_eq!(tcnt, 60);

                // Tap KV at logical_pos = 16 (first 8 tokens) and verify mugen_read_ring_kv works!
                assert_eq!(
                    mugen_tap_pre_rope(e2, 0, 16, ref_k0.as_ptr(), ref_v0.as_ptr(), 8 * per_tok),
                    MugenStatus::Ok
                );
                let mut ev = 0u32;
                let mut sh = 0u32;
                assert_eq!(
                    mugen_step_ring(e2, tbuf.as_ptr(), 8, &mut ev, &mut sh),
                    MugenStatus::Ok
                );
                let mut rk = vec![0.0_f32; per_tok];
                let mut rv = vec![0.0_f32; per_tok];
                assert_eq!(
                    mugen_read_ring_kv(e2, 0, 0, rk.as_mut_ptr(), rv.as_mut_ptr(), per_tok),
                    MugenStatus::Ok
                );

                // Replay 32 more tokens (total 40/60 replayed -> evicts page 0 [16..48), leaving 20 unreplayed!)
                assert_eq!(
                    mugen_step_ring(e2, tbuf.as_ptr().add(8), 32, &mut ev, &mut sh),
                    MugenStatus::Ok
                );
                assert_eq!(ev, 1);
                mugen_engine_destroy(e2);
            }
            // Reopen a 3rd time (`D53-2`) -> page 0 [16..48) is in manifest, AND all 28 remaining tokens
            // ([48..56) active + [56..76) unreplayed = 7032..7060) are STILL intact in ring_tail.mgring!
            {
                let mut e3: *mut MugenEngine = ptr::null_mut();
                assert_eq!(
                    mugen_engine_open_session(
                        &cfg_shrunk,
                        pre_c.as_ptr(),
                        weights_hash.as_ptr(),
                        99,
                        &mut e3
                    ),
                    MugenStatus::Ok
                );
                let mut pages = 0u64;
                let mut npos = 0u64;
                assert_eq!(
                    mugen_get_restored_session_info(e3, &mut pages, &mut npos),
                    MugenStatus::Ok
                );
                assert_eq!(pages, 1);
                assert_eq!(npos, 48);

                let mut tpos = 0u64;
                let mut tcnt = 0u32;
                let mut tbuf = vec![0u32; 32];
                assert_eq!(
                    mugen_take_restored_ring_tail(
                        e3,
                        &mut tpos,
                        tbuf.as_mut_ptr(),
                        ptr::null_mut(),
                        32,
                        &mut tcnt,
                        ptr::null_mut(),
                        0,
                        ptr::null_mut()
                    ),
                    MugenStatus::Ok
                );
                assert_eq!(tpos, 48);
                assert_eq!(tcnt, 28);
                assert_eq!(tbuf[0], 7032);
                assert_eq!(tbuf[27], 7059);
                mugen_engine_destroy(e3);
            }
            let _ = std::fs::remove_dir_all(&pre_dir);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn replaying_restored_tail_via_step_ring_preserves_utf8_and_updates_take_tail() {
        unsafe {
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
            cfg.w_pin = 16;
            cfg.w_swap = 64;
            cfg.w_ring = 64;
            cfg.sink_tokens = 4;
            cfg.evict_batch_pages = 1;

            let dir = std::env::temp_dir().join(format!(
                "mugen_r2_tail_replay_{}_{}",
                std::process::id(),
                9911
            ));
            let _ = std::fs::remove_dir_all(&dir);
            let dir_c = CString::new(dir.to_str().unwrap()).unwrap();
            let weights_hash = [0x5Au8; 16];

            // 1. Seed 60 text-bearing tokens (16..76) into Zone 2 without evicting yet, then close!
            {
                let mut e1: *mut MugenEngine = ptr::null_mut();
                assert_eq!(
                    mugen_engine_open_session(
                        &cfg,
                        dir_c.as_ptr(),
                        weights_hash.as_ptr(),
                        1234,
                        &mut e1
                    ),
                    MugenStatus::Ok
                );
                let mut s0 = 0u32;
                let mut s1 = 0u32;
                assert_eq!(
                    mugen_pin_anchor_tokens(e1, 12, &mut s0, &mut s1),
                    MugenStatus::Ok
                );

                let toks: Vec<u32> = (5000..5060).collect();
                let mut lens = Vec::with_capacity(60);
                let mut text = String::new();
                for i in 0..60usize {
                    let piece = if i == 0 {
                        "NEEDLE_HEAD:"
                    } else if i == 59 {
                        ":TAIL_59"
                    } else {
                        "a"
                    };
                    lens.push(piece.len() as u32);
                    text.push_str(piece);
                }
                let mut ev = 0u32;
                let mut sh = 0u32;
                assert_eq!(
                    mugen_step_ring_with_token_texts(
                        e1,
                        toks.as_ptr(),
                        lens.as_ptr(),
                        60,
                        text.as_ptr().cast::<c_char>(),
                        text.len(),
                        &mut ev,
                        &mut sh,
                    ),
                    MugenStatus::Ok
                );
                assert_eq!(ev, 0);
                mugen_engine_destroy(e1);
            }

            // 2. Reopen with w_ring = 32, replay 40/60 tokens via textless `mugen_step_ring` BEFORE
            //    calling `mugen_take_restored_ring_tail` (`D52-R2-4` + `D52-R2-8`)!
            let mut cfg_shrunk = cfg;
            cfg_shrunk.w_ring = 32;
            {
                let mut e2: *mut MugenEngine = ptr::null_mut();
                assert_eq!(
                    mugen_engine_open_session(
                        &cfg_shrunk,
                        dir_c.as_ptr(),
                        weights_hash.as_ptr(),
                        1234,
                        &mut e2
                    ),
                    MugenStatus::Ok
                );
                let replay40: Vec<u32> = (5000..5040).collect();
                let mut ev = 0u32;
                let mut sh = 0u32;
                assert_eq!(
                    mugen_step_ring(e2, replay40.as_ptr(), 40, &mut ev, &mut sh),
                    MugenStatus::Ok
                );
                assert_eq!(ev, 1);

                // D52-R2-8: Taking the restored tail NOW must return ONLY the 20 remaining unreplayed
                // tokens [5040..5060) starting at logical_pos 16 + 40 = 56!
                let mut tpos = 0u64;
                let mut tcnt = 0u32;
                let mut ulen = 0usize;
                let mut tbuf = vec![0u32; 32];
                let mut lbuf = vec![0u32; 32];
                let mut ubuf = vec![0u8; 128];
                assert_eq!(
                    mugen_take_restored_ring_tail(
                        e2,
                        &mut tpos,
                        tbuf.as_mut_ptr(),
                        lbuf.as_mut_ptr(),
                        32,
                        &mut tcnt,
                        ubuf.as_mut_ptr().cast::<c_char>(),
                        ubuf.len(),
                        &mut ulen,
                    ),
                    MugenStatus::Ok
                );
                assert_eq!(tpos, 56);
                assert_eq!(tcnt, 20);
                assert_eq!(tbuf[0], 5040);
                assert_eq!(tbuf[19], 5059);
                let rem_str = std::str::from_utf8(&ubuf[..ulen]).unwrap();
                assert!(rem_str.ends_with(":TAIL_59"));
                mugen_engine_destroy(e2);
            }

            // 3. D52-R2-4: Verify evicted page 0 in `tokens.mgtok` preserved `"NEEDLE_HEAD:"` even
            //    though `mugen_step_ring` replayed without `token_utf8_lens`!
            let wal_raw = std::fs::read(dir.join("tokens.mgtok")).unwrap();
            let frames =
                mugen_core::storage::TokenWal::decode_strict_with_offsets(&wal_raw).unwrap();
            assert_eq!(frames.len(), 1);
            assert!(frames[0].1.utf8_text.starts_with("NEEDLE_HEAD:"));

            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    unsafe extern "C" fn mock_select_bad_discriminant(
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
                        kind: 99,
                        page_id: 0,
                        synth_tokens: ptr::null(),
                        n_tokens: 0,
                        score: 0.99,
                    },
                );
                ptr::write(
                    out_candidates.add(1),
                    MugenMountCandidateC {
                        kind: MugenCandidateKind::SynthSpan as u32,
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
    fn unknown_plugin_candidate_kind_and_asymmetric_ring_tail_peek_handled_safely() {
        unsafe {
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
            cfg.w_pin = 32;
            cfg.w_swap = 64;
            cfg.w_ring = 64;
            cfg.sink_tokens = 4;
            cfg.evict_batch_pages = 1;

            let mut eng: *mut MugenEngine = ptr::null_mut();
            assert_eq!(mugen_engine_create(&cfg, &mut eng), MugenStatus::Ok);

            // Asymmetric peek (max_tokens=0, out_tokens=NULL, but non-null out_utf8) -> ErrInvalidConfig
            let mut tcnt = 0u32;
            let mut dummy_utf8 = [0u8; 8];
            assert_eq!(
                mugen_take_restored_ring_tail(
                    eng,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                    &mut tcnt,
                    dummy_utf8.as_mut_ptr().cast::<c_char>(),
                    dummy_utf8.len(),
                    ptr::null_mut(),
                ),
                MugenStatus::ErrInvalidConfig
            );

            // Register external selector returning invalid discriminant kind=99 alongside valid SynthSpan
            let vt = MugenSelectorVTable {
                user_ctx: ptr::null_mut(),
                on_page_evicted: None,
                select_mounts: Some(mock_select_bad_discriminant),
            };
            assert_eq!(mugen_engine_register_selector(eng, vt), MugenStatus::Ok);

            let q = [101u32, 102, 103];
            let mut plan = MugenTurnPlanC::default();
            assert_eq!(
                mugen_prepare_turn_or_stream(eng, q.as_ptr(), q.len() as u32, &mut plan),
                MugenStatus::Ok
            );
            assert_eq!(plan.n_dma_pages, 0);
            assert_eq!(plan.n_prefill_tokens, 4);

            mugen_engine_destroy(eng);
        }
    }

    #[test]
    fn fw08_open_session_rebuilds_idf_and_subword_index_deterministically() {
        let tmp = std::env::temp_dir().join(format!(
            "mugen_fw08_test_{}_{}",
            std::process::id(),
            SystemClock.now_unix_secs()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let dir_c = std::ffi::CString::new(tmp.to_str().unwrap()).unwrap();

        let mut cfg = MugenConfigC {
            w_pin: 64,
            w_swap: 128,
            w_ring: 128,
            sink_tokens: 16,
            evict_batch_pages: 1,
            n_layer: 2,
            n_head_kv: 2,
            head_dim: 32,
            page_tokens: 32,
            quant_type: QuantType::Q8_0 as u8,
            rope_freq_base: 10_000.0,
            rope_freq_scale: 1.0,
        };
        let mut eng: *mut MugenEngine = ptr::null_mut();
        assert_eq!(
            unsafe { mugen_engine_open_session(&cfg, dir_c.as_ptr(), ptr::null(), 0x42, &mut eng) },
            MugenStatus::Ok
        );

        // Push 6 pages (192 tokens) so 4 pages evict to SSD with UTF-8 numeric text
        for p in 0..6u32 {
            let toks: Vec<u32> = (0..32).map(|k| 1000 + p * 100 + k).collect();
            let txt = if p == 1 {
                "契約上限は 278,528 件です                                "
            } else {
                "定型議事録フィラーデータ 100,000 件                     "
            };
            let mut lens = vec![0u32; toks.len()];
            lens[0] = txt.len() as u32;
            let mut ev = 0u32;
            let mut sh = 0u32;
            assert_eq!(
                unsafe {
                    mugen_step_ring_with_token_texts(
                        eng,
                        toks.as_ptr(),
                        lens.as_ptr(),
                        toks.len() as u32,
                        txt.as_ptr().cast::<c_char>(),
                        txt.len(),
                        &mut ev,
                        &mut sh,
                    )
                },
                MugenStatus::Ok
            );
        }
        assert_eq!(unsafe { mugen_engine_flush_session(eng) }, MugenStatus::Ok);

        let query_toks = [9991u32, 9992u32];
        let before_ranked = unsafe { &*eng }.builtin_selector.rank_pages_with_text(
            &query_toks,
            Some("278528件"),
            2_000_000_000,
        );
        assert_eq!(before_ranked[0].0, 1);
        unsafe { mugen_engine_destroy(eng) };

        let mut reopened: *mut MugenEngine = ptr::null_mut();
        cfg.quant_type = QuantType::Q8_0 as u8;
        assert_eq!(
            unsafe {
                mugen_engine_open_session(&cfg, dir_c.as_ptr(), ptr::null(), 0x42, &mut reopened)
            },
            MugenStatus::Ok
        );
        let after_ranked = unsafe { &*reopened }.builtin_selector.rank_pages_with_text(
            &query_toks,
            Some("278528件"),
            2_000_000_000,
        );
        assert_eq!(
            before_ranked, after_ranked,
            "F-W08: bit-exact ranking parity across reopen"
        );
        unsafe { mugen_engine_destroy(reopened) };
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn fw11_to_fw16_eviction_key_sketch_probe_and_ssd_persistence() {
        let mut tmp = std::env::temp_dir();
        tmp.push(format!("mugen_fw16_key_sketch_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let dir_c = std::ffi::CString::new(tmp.to_str().unwrap()).unwrap();

        let cfg = MugenConfigC {
            w_pin: 32,
            w_swap: 32,
            w_ring: 64,
            sink_tokens: 16,
            evict_batch_pages: 1,
            n_layer: 6,
            n_head_kv: 1,
            head_dim: 32, // per_tok = 32 (head_dim >= 32, multiple of QUANT_GROUP_SIZE=32)
            page_tokens: 32,
            quant_type: QuantType::Q8_0 as u8,
            rope_freq_base: 10_000.0,
            rope_freq_scale: 1.0,
        };
        let mut eng: *mut MugenEngine = ptr::null_mut();
        assert_eq!(
            unsafe { mugen_engine_open_session(&cfg, dir_c.as_ptr(), ptr::null(), 0x77, &mut eng) },
            MugenStatus::Ok
        );

        let per_tok = 32usize;
        // Strong +10.0 anisotropic channel bias across all vectors (F-W09 + cold reopen F-W16)
        let needle_vec: Vec<f32> = (0..per_tok)
            .map(|d| 10.0 + if d % 2 == 0 { 2.5 } else { -2.5 })
            .collect();
        let bg_vec_a: Vec<f32> = (0..per_tok)
            .map(|d| 10.0 + if d < 16 { 1.0 } else { -1.0 })
            .collect();
        let bg_vec_b: Vec<f32> = (0..per_tok)
            .map(|d| 10.0 + if d % 4 < 2 { 0.8 } else { -0.8 })
            .collect();
        let dummy_v = vec![0.25_f32; per_tok];

        // Stream 4 pages (128 tokens) with ring_logical_start = 16 (sink_tokens) -> 2 pages evict (page 0 and page 1).
        // Tap retrieval-band layer 3: page 1 receives needle_vec while page 0 receives bg_vec_a.
        for p in 0..4u32 {
            let page_start = u64::from(p) * 32;
            for t in 0..32u64 {
                let k_vec = if p == 1 && t == 15 {
                    &needle_vec
                } else if p % 2 == 0 {
                    &bg_vec_a
                } else {
                    &bg_vec_b
                };
                assert_eq!(
                    unsafe {
                        mugen_tap_pre_rope(
                            eng,
                            3,
                            page_start + t,
                            k_vec.as_ptr(),
                            dummy_v.as_ptr(),
                            per_tok,
                        )
                    },
                    MugenStatus::Ok
                );
            }
            let toks: Vec<u32> = (0..32).map(|k| 5000 + p * 100 + k).collect();
            let mut ev = 0u32;
            let mut sh = 0u32;
            assert_eq!(
                unsafe { mugen_step_ring(eng, toks.as_ptr(), 32, &mut ev, &mut sh) },
                MugenStatus::Ok
            );
        }
        assert_eq!(unsafe { mugen_engine_flush_session(eng) }, MugenStatus::Ok);

        // Validation guards on mugen_set_query_key_probe
        let mut nan_probe = needle_vec.clone();
        nan_probe[0] = f32::NAN;
        assert_eq!(
            unsafe { mugen_set_query_key_probe(ptr::null_mut(), 3, needle_vec.as_ptr(), per_tok) },
            MugenStatus::ErrNullPtr
        );
        assert_eq!(
            unsafe { mugen_set_query_key_probe(eng, 99, needle_vec.as_ptr(), per_tok) },
            MugenStatus::ErrInvalidConfig
        );
        assert_eq!(
            unsafe { mugen_set_query_key_probe(eng, 3, nan_probe.as_ptr(), per_tok) },
            MugenStatus::ErrCorrupt
        );

        // Query with completely disjoint token IDs [999_991] + matching Pre-RoPE Key probe -> recalls Page 1!
        assert_eq!(
            unsafe { mugen_set_query_key_probe(eng, 3, needle_vec.as_ptr(), per_tok) },
            MugenStatus::Ok
        );
        let disjoint_q = [999_991u32];
        let mut plan = MugenTurnPlanC::default();
        assert_eq!(
            unsafe { mugen_prepare_turn_or_stream(eng, disjoint_q.as_ptr(), 1, &mut plan) },
            MugenStatus::Ok
        );
        let mut mounts = [MugenPageMountC::default(); 4];
        let mut mount_cnt = 0u32;
        assert_eq!(
            unsafe { mugen_get_turn_mounts(eng, mounts.as_mut_ptr(), 4, &mut mount_cnt) },
            MugenStatus::Ok
        );
        assert_eq!(mount_cnt, 1);
        assert_eq!(mounts[0].page_id, 1);
        assert_eq!(unsafe { mugen_clear_query_key_probe(eng) }, MugenStatus::Ok);

        // Reopen SSD session and verify persisted MGKSKCH1 sketch still recalls Page 1 with zero lexical overlap!
        unsafe { mugen_engine_destroy(eng) };
        let mut reopened: *mut MugenEngine = ptr::null_mut();
        assert_eq!(
            unsafe {
                mugen_engine_open_session(&cfg, dir_c.as_ptr(), ptr::null(), 0x77, &mut reopened)
            },
            MugenStatus::Ok
        );
        assert_eq!(
            unsafe { mugen_set_query_key_probe(reopened, 3, needle_vec.as_ptr(), per_tok) },
            MugenStatus::Ok
        );
        let mut plan2 = MugenTurnPlanC::default();
        assert_eq!(
            unsafe { mugen_prepare_turn_or_stream(reopened, disjoint_q.as_ptr(), 1, &mut plan2) },
            MugenStatus::Ok
        );
        let mut mounts2 = [MugenPageMountC::default(); 4];
        let mut mount_cnt2 = 0u32;
        assert_eq!(
            unsafe { mugen_get_turn_mounts(reopened, mounts2.as_mut_ptr(), 4, &mut mount_cnt2) },
            MugenStatus::Ok
        );
        assert_eq!(mount_cnt2, 1);
        assert_eq!(mounts2[0].page_id, 1);

        unsafe { mugen_engine_destroy(reopened) };
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[repr(C)]
    struct HysteresisPluginCtx {
        target_pid: u64,
        score: f32,
    }

    unsafe extern "C" fn hysteresis_plugin_select(
        user_ctx: *mut c_void,
        _query_tokens: *const u32,
        _n_query_tokens: u32,
        _swap_budget_tokens: u32,
        out_candidates: *mut MugenMountCandidateC,
        max_candidates: u32,
        out_count: *mut u32,
    ) -> i32 {
        if max_candidates == 0 || user_ctx.is_null() {
            return -1;
        }
        let ctx = unsafe { &*(user_ctx.cast::<HysteresisPluginCtx>()) };
        unsafe {
            ptr::write(
                out_candidates,
                MugenMountCandidateC {
                    kind: MugenCandidateKind::RawPage as u32,
                    page_id: ctx.target_pid,
                    synth_tokens: ptr::null(),
                    n_tokens: 0,
                    score: ctx.score,
                },
            );
            ptr::write(out_count, 1);
        }
        0
    }

    #[test]
    fn fw21_fw22_external_plugin_streaming_hysteresis_parity() {
        let cfg = MugenConfigC {
            w_pin: 32,
            w_swap: 32,
            w_ring: 64,
            sink_tokens: 16,
            evict_batch_pages: 1,
            n_layer: 2,
            n_head_kv: 1,
            head_dim: 32,
            page_tokens: 32,
            quant_type: QuantType::Q8_0 as u8,
            rope_freq_base: 10_000.0,
            rope_freq_scale: 1.0,
        };
        let mut eng: *mut MugenEngine = ptr::null_mut();
        assert_eq!(
            unsafe { mugen_engine_create(&cfg, &mut eng) },
            MugenStatus::Ok
        );

        // Evict 3 pages (0, 1, 2)
        for p in 0..5u32 {
            let toks: Vec<u32> = (0..32).map(|k| 100 + p * 32 + k).collect();
            let mut ev = 0u32;
            let mut sh = 0u32;
            assert_eq!(
                unsafe { mugen_step_ring(eng, toks.as_ptr(), 32, &mut ev, &mut sh) },
                MugenStatus::Ok
            );
        }

        let mut pctx = Box::new(HysteresisPluginCtx {
            target_pid: 0,
            score: 0.900,
        });
        let pctx_ptr: *mut HysteresisPluginCtx = &mut *pctx;
        assert_eq!(
            unsafe {
                mugen_engine_register_selector(
                    eng,
                    MugenSelectorVTable {
                        user_ctx: pctx_ptr.cast::<c_void>(),
                        on_page_evicted: None,
                        select_mounts: Some(hysteresis_plugin_select),
                    },
                )
            },
            MugenStatus::Ok
        );

        let q = [101u32];
        let mut plan = MugenTurnPlanC::default();
        let mut applied = 0u8;
        // Turn start (stream=0) mounts page 0
        assert_eq!(
            unsafe { mugen_prepare_zone1(eng, q.as_ptr(), 1, 0, &mut plan, &mut applied) },
            MugenStatus::Ok
        );
        assert_eq!(applied, 1);

        // Enter <think> block
        let mut should_repack = 0u8;
        let mut reason = MugenRepackReasonC::None;
        let open_tag = b"<think>";
        assert_eq!(
            unsafe {
                mugen_observe_stream_token(
                    eng,
                    900,
                    open_tag.as_ptr().cast::<c_char>(),
                    open_tag.len(),
                    0,
                    &mut should_repack,
                    &mut reason,
                )
            },
            MugenStatus::Ok
        );

        // F-W21 (a): Identical candidate set during <think> -> applied == 0
        assert_eq!(
            unsafe { mugen_prepare_zone1(eng, q.as_ptr(), 1, 1, &mut plan, &mut applied) },
            MugenStatus::Ok
        );
        assert_eq!(applied, 0);

        // F-W21 (b): Different page 1 with +0.001 jitter (0.901 - 0.900 < 0.15) -> blocked!
        unsafe {
            (*pctx_ptr).target_pid = 1;
            (*pctx_ptr).score = 0.901;
        }
        assert_eq!(
            unsafe { mugen_prepare_zone1(eng, q.as_ptr(), 1, 1, &mut plan, &mut applied) },
            MugenStatus::Ok
        );
        assert_eq!(applied, 0);

        // F-W22: High-gain discovery page 2 (+0.35 gain >= 0.15) -> applied == 1!
        unsafe {
            (*pctx_ptr).target_pid = 2;
            (*pctx_ptr).score = 1.250;
        }
        assert_eq!(
            unsafe { mugen_prepare_zone1(eng, q.as_ptr(), 1, 1, &mut plan, &mut applied) },
            MugenStatus::Ok
        );
        assert_eq!(applied, 1);

        unsafe { mugen_engine_destroy(eng) };
    }

    #[test]
    fn fb20_ondemand_ssd_wal_mode_exact_parity_with_in_memory_mode() {
        let dir = std::env::temp_dir().join(format!("mugen_fb20_parity_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let mut cfg = std::mem::MaybeUninit::<MugenConfigC>::zeroed();
        let mut cfg = unsafe {
            assert_eq!(mugen_default_config(cfg.as_mut_ptr()), MugenStatus::Ok);
            cfg.assume_init()
        };
        cfg.w_pin = 64;
        cfg.w_swap = 256;
        cfg.w_ring = 128;
        cfg.page_tokens = 32;
        cfg.evict_batch_pages = 1;

        let mut mem_eng: *mut MugenEngine = ptr::null_mut();
        let mut ssd_eng: *mut MugenEngine = ptr::null_mut();
        let c_dir = CString::new(dir.to_str().unwrap()).unwrap();
        let weights = [0x33u8; 16];

        unsafe {
            assert_eq!(mugen_engine_create(&cfg, &mut mem_eng), MugenStatus::Ok);
            assert_eq!(
                mugen_engine_open_session(
                    &cfg,
                    c_dir.as_ptr(),
                    weights.as_ptr(),
                    0x5555,
                    &mut ssd_eng
                ),
                MugenStatus::Ok
            );
            assert_eq!(
                mugen_engine_set_memory_limits(mem_eng, 0, 1 << 30),
                MugenStatus::Ok
            );
            assert_eq!(
                mugen_engine_set_memory_limits(ssd_eng, 0, 1 << 30),
                MugenStatus::Ok
            );

            for page in 0..12u32 {
                let mut toks = Vec::with_capacity(32);
                for k in 0..32u32 {
                    if page == 2 && k < 4 {
                        toks.push(99_000 + k);
                    } else {
                        toks.push(100 + (k % 8) + page * 10);
                    }
                }
                let mut ev_m = 0u32;
                let mut ev_s = 0u32;
                assert_eq!(
                    mugen_step_ring(mem_eng, toks.as_ptr(), 32, &mut ev_m, ptr::null_mut()),
                    MugenStatus::Ok
                );
                assert_eq!(
                    mugen_step_ring(ssd_eng, toks.as_ptr(), 32, &mut ev_s, ptr::null_mut()),
                    MugenStatus::Ok
                );
                assert_eq!(ev_m, ev_s);
            }

            assert!((*ssd_eng).page_tokens_store.is_empty());
            assert_eq!((*ssd_eng).builtin_selector.retained_aux_payload_pages(), 0);

            let query = [99_000u32, 99_001, 99_002, 99_003];
            let mut plan_m = std::mem::zeroed::<MugenTurnPlanC>();
            let mut plan_s = std::mem::zeroed::<MugenTurnPlanC>();
            let mut applied_m = 0u8;
            let mut applied_s = 0u8;
            assert_eq!(
                mugen_prepare_zone1(mem_eng, query.as_ptr(), 4, 0, &mut plan_m, &mut applied_m),
                MugenStatus::Ok
            );
            assert_eq!(
                mugen_prepare_zone1(ssd_eng, query.as_ptr(), 4, 0, &mut plan_s, &mut applied_s),
                MugenStatus::Ok
            );
            assert_eq!(applied_m, applied_s);
            assert_eq!(plan_m.n_reused_pages, plan_s.n_reused_pages);
            assert_eq!(plan_m.n_dma_pages, plan_s.n_dma_pages);
            assert_eq!(plan_m.n_prefill_tokens, plan_s.n_prefill_tokens);
            assert!(plan_s.n_prefill_tokens > 0);

            let mut synth_m = vec![0u32; plan_m.n_prefill_tokens as usize];
            let mut synth_s = vec![0u32; plan_s.n_prefill_tokens as usize];
            let mut cm = 0u32;
            let mut cs = 0u32;
            assert_eq!(
                mugen_get_turn_synth_tokens(
                    mem_eng,
                    synth_m.as_mut_ptr(),
                    plan_m.n_prefill_tokens,
                    &mut cm
                ),
                MugenStatus::Ok
            );
            assert_eq!(
                mugen_get_turn_synth_tokens(
                    ssd_eng,
                    synth_s.as_mut_ptr(),
                    plan_s.n_prefill_tokens,
                    &mut cs
                ),
                MugenStatus::Ok
            );
            assert_eq!(
                synth_m, synth_s,
                "F-B20: SynthSpan tokens must match 100% between RAM and on-demand SSD"
            );

            let mut pt_m = vec![0u32; 32];
            let mut pt_s = vec![0u32; 32];
            let mut lm = 0u32;
            let mut ls = 0u32;
            assert_eq!(
                mugen_get_page_tokens(mem_eng, 2, pt_m.as_mut_ptr(), 32, &mut lm),
                MugenStatus::Ok
            );
            assert_eq!(
                mugen_get_page_tokens(ssd_eng, 2, pt_s.as_mut_ptr(), 32, &mut ls),
                MugenStatus::Ok
            );
            assert_eq!(lm, ls);
            assert_eq!(pt_m, pt_s, "F-B20: Cold re-prefill tokens must match 100%");

            mugen_engine_destroy(mem_eng);
            mugen_engine_destroy(ssd_eng);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fb23_selector_checkpoint_delta_wal_replay_and_corrupt_fallback() {
        let dir = std::env::temp_dir().join(format!("mugen_fb23_resume_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let mut cfg = std::mem::MaybeUninit::<MugenConfigC>::zeroed();
        let mut cfg = unsafe {
            assert_eq!(mugen_default_config(cfg.as_mut_ptr()), MugenStatus::Ok);
            cfg.assume_init()
        };
        cfg.w_pin = 64;
        cfg.w_swap = 256;
        cfg.w_ring = 128;
        cfg.page_tokens = 32;
        cfg.evict_batch_pages = 1;

        let c_dir = CString::new(dir.to_str().unwrap()).unwrap();
        let weights = [0x44u8; 16];
        let ckpt_path = dir.join("selector.mgidx");

        let make_page_tokens = |page: u32| -> Vec<u32> {
            (0..32u32)
                .map(|k| {
                    if page == 2 && k < 4 {
                        88_000 + k
                    } else if page == 10 && k < 4 {
                        77_000 + k
                    } else {
                        200 + (k % 8) + page * 10
                    }
                })
                .collect()
        };

        unsafe {
            // 1. Open session, evict 8 pages, flush -> creates selector.mgidx at page 8
            let mut eng1: *mut MugenEngine = ptr::null_mut();
            assert_eq!(
                mugen_engine_open_session(
                    &cfg,
                    c_dir.as_ptr(),
                    weights.as_ptr(),
                    0x7777,
                    &mut eng1
                ),
                MugenStatus::Ok
            );
            assert_eq!(
                mugen_engine_set_memory_limits(eng1, 0, 1 << 30),
                MugenStatus::Ok
            );
            for page in 0..10u32 {
                let toks = make_page_tokens(page);
                let mut ev = 0u32;
                assert_eq!(
                    mugen_step_ring(eng1, toks.as_ptr(), 32, &mut ev, ptr::null_mut()),
                    MugenStatus::Ok
                );
            }
            assert_eq!(mugen_engine_flush_session(eng1), MugenStatus::Ok);
            assert!(ckpt_path.exists(), "F-B23: flush must write selector.mgidx");
            let saved_earlier_ckpt = std::fs::read(&ckpt_path).unwrap();

            // Evict 4 more pages after checkpoint
            for page in 10..14u32 {
                let toks = make_page_tokens(page);
                let mut ev = 0u32;
                assert_eq!(
                    mugen_step_ring(eng1, toks.as_ptr(), 32, &mut ev, ptr::null_mut()),
                    MugenStatus::Ok
                );
            }
            mugen_engine_destroy(eng1);

            // Simulate crash after WAL append by restoring the earlier selector.mgidx
            std::fs::write(&ckpt_path, &saved_earlier_ckpt).unwrap();

            // 2. Reopen via selector.mgidx + delta WAL replay
            let mut eng_ckpt: *mut MugenEngine = ptr::null_mut();
            assert_eq!(
                mugen_engine_open_session(
                    &cfg,
                    c_dir.as_ptr(),
                    weights.as_ptr(),
                    0x7777,
                    &mut eng_ckpt
                ),
                MugenStatus::Ok
            );
            assert!(
                (*eng_ckpt).selector_checkpoint_used,
                "F-B23: valid selector.mgidx must be used on cold resume"
            );
            assert_eq!(
                (*eng_ckpt).selector_checkpoint_delta_pages,
                4,
                "F-B23: exactly 4 trailing WAL pages must be delta-replayed"
            );

            let q_old = [88_000u32, 88_001, 88_002, 88_003];
            let q_new = [77_000u32, 77_001, 77_002, 77_003];
            let cands_ckpt_old = (*eng_ckpt).builtin_selector.select(&q_old, 8, 2000);
            let cands_ckpt_new = (*eng_ckpt).builtin_selector.select(&q_new, 8, 2000);
            mugen_engine_destroy(eng_ckpt);

            // 3. Corrupt selector.mgidx by flipping 1 bit -> must fall back cleanly to full WAL rebuild
            let mut bad = std::fs::read(&ckpt_path).unwrap();
            let mid = bad.len() / 2;
            bad[mid] ^= 0x01;
            std::fs::write(&ckpt_path, &bad).unwrap();

            let mut eng_fb: *mut MugenEngine = ptr::null_mut();
            assert_eq!(
                mugen_engine_open_session(
                    &cfg,
                    c_dir.as_ptr(),
                    weights.as_ptr(),
                    0x7777,
                    &mut eng_fb
                ),
                MugenStatus::Ok
            );
            assert!(
                !(*eng_fb).selector_checkpoint_used,
                "F-B23: 1-bit corrupt selector.mgidx must fall back to full WAL rebuild"
            );
            let cands_fb_old = (*eng_fb).builtin_selector.select(&q_old, 8, 2000);
            let cands_fb_new = (*eng_fb).builtin_selector.select(&q_new, 8, 2000);
            mugen_engine_destroy(eng_fb);

            assert_eq!(cands_ckpt_old.len(), cands_fb_old.len());
            assert_eq!(cands_ckpt_new.len(), cands_fb_new.len());
            assert!(!cands_ckpt_old.is_empty());
            assert!(!cands_ckpt_new.is_empty());
            for (a, b) in cands_ckpt_old.iter().zip(cands_fb_old.iter()) {
                match (a, b) {
                    (
                        MountCandidate::RawPage {
                            page_id: pa,
                            score: sa,
                        },
                        MountCandidate::RawPage {
                            page_id: pb,
                            score: sb,
                        },
                    ) => {
                        assert_eq!(pa, pb);
                        assert_eq!(sa.to_bits(), sb.to_bits());
                    }
                    _ => panic!("expected RawPage"),
                }
            }
            for (a, b) in cands_ckpt_new.iter().zip(cands_fb_new.iter()) {
                match (a, b) {
                    (
                        MountCandidate::RawPage {
                            page_id: pa,
                            score: sa,
                        },
                        MountCandidate::RawPage {
                            page_id: pb,
                            score: sb,
                        },
                    ) => {
                        assert_eq!(pa, pb);
                        assert_eq!(sa.to_bits(), sb.to_bits());
                    }
                    _ => panic!("expected RawPage"),
                }
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn p0_ffi_try_slice_rejects_unaligned_and_oversized_buffers() {
        let buf = [0u8; 16];
        let unaligned_u32 = unsafe { buf.as_ptr().add(1).cast::<u32>() };
        assert!(!unaligned_u32.is_aligned());
        assert_eq!(
            unsafe { ffi_try_slice(unaligned_u32, 1) },
            Err(MugenStatus::ErrInvalidConfig)
        );
        let aligned_u32 = buf.as_ptr().cast::<u32>();
        assert_eq!(
            unsafe { ffi_try_slice(aligned_u32, usize::MAX) },
            Err(MugenStatus::ErrCapacity)
        );
        assert_eq!(unsafe { ffi_try_slice::<u32>(ptr::null(), 0) }, Ok(&[][..]));
        assert_eq!(
            unsafe { ffi_try_slice::<u32>(ptr::null(), 1) },
            Err(MugenStatus::ErrNullPtr)
        );
    }
}
