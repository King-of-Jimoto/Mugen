#![forbid(unsafe_code)]

//! Zone 2 Left-Shift Drift & Host-RAM `K_pre` Shadow Ring (SPEC.md Section 8.2).

use crate::config::MugenConfig;
use crate::error::{MugenError, Result};
use crate::quant::{dequantize_tensor, f16_bits_to_f32, f32_to_f16_bits, quantize_into};
use crate::types::{PhysicalSlot, QuantType, RopeStyle, ShiftPolicy, QUANT_GROUP_SIZE};

pub const DEFAULT_ROPE_THETA: f32 = 10_000.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriftReport {
    pub shifts: usize,
    pub max_abs_error: f32,
    pub mean_abs_error: f32,
    pub cosine_similarity: f32,
}

#[derive(Debug, Clone)]
enum ShadowPreRopeStore {
    None,
    Fp32(Vec<f32>),
    Quantized {
        quant: QuantType,
        token_q_bytes: usize,
        bytes: Vec<u8>,
    },
}

#[derive(Debug, Clone)]
pub struct Zone2ShiftEngine {
    policy: ShiftPolicy,
    zone2_base_slot: PhysicalSlot,
    w_ring: usize,
    num_layers: usize,
    n_head_kv: usize,
    head_dim: usize,
    rope_style: RopeStyle,
    rope_theta: f32,
    rope_freq_scale: f32,
    simulate_fp16_vram: bool,
    head: usize,
    len: usize,
    k_rot: Vec<f32>,
    k_pre_shadow: ShadowPreRopeStore,
}

impl Zone2ShiftEngine {
    /// Creates a multi-head Zone 2 shift engine anchored at `zone2_base_slot` (default `rope_freq_scale = 1.0`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        policy: ShiftPolicy,
        zone2_base_slot: PhysicalSlot,
        w_ring: usize,
        num_layers: usize,
        n_head_kv: u16,
        head_dim: u16,
        rope_style: RopeStyle,
        rope_theta: f32,
        simulate_fp16_vram: bool,
    ) -> Result<Self> {
        Self::with_rope_scale(
            policy,
            zone2_base_slot,
            w_ring,
            num_layers,
            n_head_kv,
            head_dim,
            rope_style,
            rope_theta,
            1.0,
            simulate_fp16_vram,
        )
    }

    /// Creates a multi-head Zone 2 shift engine with explicit `rope_freq_scale` (`D22`).
    #[allow(clippy::too_many_arguments)]
    pub fn with_rope_scale(
        policy: ShiftPolicy,
        zone2_base_slot: PhysicalSlot,
        w_ring: usize,
        num_layers: usize,
        n_head_kv: u16,
        head_dim: u16,
        rope_style: RopeStyle,
        rope_theta: f32,
        rope_freq_scale: f32,
        simulate_fp16_vram: bool,
    ) -> Result<Self> {
        let (hd, nh, total) = validate_and_compute_ring_elems(
            zone2_base_slot,
            w_ring,
            num_layers,
            n_head_kv,
            head_dim,
            rope_theta,
            rope_freq_scale,
        )?;

        let k_rot = vec![0.0_f32; total];
        let k_pre_shadow = match policy {
            ShiftPolicy::ShadowPreRopeRing => ShadowPreRopeStore::Fp32(vec![0.0_f32; total]),
            ShiftPolicy::InPlaceInverseRope => ShadowPreRopeStore::None,
        };

        Ok(Self {
            policy,
            zone2_base_slot,
            w_ring,
            num_layers,
            n_head_kv: nh,
            head_dim: hd,
            rope_style,
            rope_theta,
            rope_freq_scale,
            simulate_fp16_vram,
            head: 0,
            len: 0,
            k_rot,
            k_pre_shadow,
        })
    }

    /// Constructs a `Zone2ShiftEngine` from a validated [`MugenConfig`]:
    /// - Enforces `max_host_staging_bytes` prior to allocation and stores the host-RAM `K_pre`
    ///   shadow ring in `config.geometry.quant_type` so actual allocated bytes match
    ///   `config.required_shadow_ring_bytes()` to the exact byte (`D21`).
    /// - Preserves `config.geometry.rope_freq_scale` across push and left-shift (`D22`).
    pub fn from_config(config: &MugenConfig, simulate_fp16_vram: bool) -> Result<Self> {
        config.validate()?;
        let zone2_base_slot = config.w_pin + config.w_swap;
        let w_ring = config.w_ring as usize;
        let num_layers = usize::from(config.geometry.n_layer);

        let (hd, nh, total) = validate_and_compute_ring_elems(
            zone2_base_slot,
            w_ring,
            num_layers,
            config.geometry.n_head_kv,
            config.geometry.head_dim,
            config.geometry.rope_freq_base,
            config.geometry.rope_freq_scale,
        )?;

        let required_shadow_u64 = config.required_shadow_ring_bytes()?;
        if required_shadow_u64 > config.max_host_staging_bytes {
            return Err(MugenError::InvalidConfig(format!(
                "shadow ring allocation ({required_shadow_u64} bytes) exceeds max_host_staging_bytes ({})",
                config.max_host_staging_bytes
            )));
        }

        let k_pre_shadow = match config.shift_policy {
            ShiftPolicy::InPlaceInverseRope => ShadowPreRopeStore::None,
            ShiftPolicy::ShadowPreRopeRing => {
                let shadow_bytes = usize::try_from(required_shadow_u64).map_err(|_| {
                    MugenError::OutOfCapacity("shadow ring byte size exceeds usize".to_string())
                })?;
                let token_elems = num_layers * nh * hd;
                if token_elems % QUANT_GROUP_SIZE != 0 {
                    return Err(MugenError::InvalidDimension(format!(
                        "token K elements ({token_elems}) must be a multiple of {QUANT_GROUP_SIZE}"
                    )));
                }
                let quant = config.geometry.quant_type;
                let token_q_bytes = (token_elems / QUANT_GROUP_SIZE) * quant.bytes_per_group32();
                let checked_total = w_ring.checked_mul(token_q_bytes).ok_or_else(|| {
                    MugenError::OutOfCapacity("w_ring * token_q_bytes overflows usize".to_string())
                })?;
                if checked_total != shadow_bytes {
                    return Err(MugenError::InvalidConfig(
                        "shadow ring byte size mismatch against ModelGeometry".to_string(),
                    ));
                }
                ShadowPreRopeStore::Quantized {
                    quant,
                    token_q_bytes,
                    bytes: vec![0u8; shadow_bytes],
                }
            }
        };

        Ok(Self {
            policy: config.shift_policy,
            zone2_base_slot,
            w_ring,
            num_layers,
            n_head_kv: nh,
            head_dim: hd,
            rope_style: config.geometry.rope_style,
            rope_theta: config.geometry.rope_freq_base,
            rope_freq_scale: config.geometry.rope_freq_scale,
            simulate_fp16_vram,
            head: 0,
            len: 0,
            k_rot: vec![0.0_f32; total],
            k_pre_shadow,
        })
    }

    #[must_use]
    pub fn policy(&self) -> ShiftPolicy {
        self.policy
    }

    #[must_use]
    pub fn zone2_base_slot(&self) -> PhysicalSlot {
        self.zone2_base_slot
    }

    #[must_use]
    pub fn rope_freq_scale(&self) -> f32 {
        self.rope_freq_scale
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.w_ring
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub fn shadow_ram_bytes(&self) -> usize {
        match &self.k_pre_shadow {
            ShadowPreRopeStore::None => 0,
            ShadowPreRopeStore::Fp32(v) => v.len() * core::mem::size_of::<f32>(),
            ShadowPreRopeStore::Quantized { bytes, .. } => bytes.len(),
        }
    }

    /// Pushes one token's unrotated `K_pre` across all `[num_layers, n_head_kv, head_dim]`,
    /// rotating each KV head independently at `(zone2_base_slot + ring_offset) / rope_freq_scale`.
    pub fn push_token_k_pre(&mut self, k_pre_all_layers: &[f32]) -> Result<PhysicalSlot> {
        let stride = self.token_stride();
        if k_pre_all_layers.len() != stride {
            return Err(MugenError::InvalidDimension(format!(
                "expected k_pre slice of length {stride} (layers={} * heads={} * dim={}), got {}",
                self.num_layers,
                self.n_head_kv,
                self.head_dim,
                k_pre_all_layers.len()
            )));
        }
        if self.len >= self.w_ring {
            return Err(MugenError::OutOfCapacity(format!(
                "zone 2 ring is full (len={}, capacity={})",
                self.len, self.w_ring
            )));
        }

        let ring_offset = self.len;
        let phys_slot = self.zone2_base_slot + (ring_offset as u32);
        let ring_idx = self.ring_index(ring_offset);
        let base = ring_idx * stride;

        match &mut self.k_pre_shadow {
            ShadowPreRopeStore::None => {
                self.k_rot[base..base + stride].copy_from_slice(k_pre_all_layers);
            }
            ShadowPreRopeStore::Fp32(buf) => {
                buf[base..base + stride].copy_from_slice(k_pre_all_layers);
                self.k_rot[base..base + stride].copy_from_slice(k_pre_all_layers);
            }
            ShadowPreRopeStore::Quantized {
                quant,
                token_q_bytes,
                bytes,
            } => {
                let q_start = ring_idx * (*token_q_bytes);
                let q_end = q_start + (*token_q_bytes);
                quantize_into(k_pre_all_layers, *quant, &mut bytes[q_start..q_end])?;
                // Rotate the exact dequantized K_pre stored in the shadow ring so initial push
                // and subsequent left-shifts operate on identical pre-RoPE components (`D33`).
                dequantize_tensor(
                    &bytes[q_start..q_end],
                    stride,
                    *quant,
                    &mut self.k_rot[base..base + stride],
                )?;
            }
        }

        let pos = i64::from(phys_slot);
        let dst_tok = &mut self.k_rot[base..base + stride];
        for head_vec in dst_tok.chunks_exact_mut(self.head_dim) {
            apply_rope_scaled_in_place(
                head_vec,
                pos,
                self.rope_style,
                self.rope_theta,
                self.rope_freq_scale,
            );
            if self.simulate_fp16_vram {
                round_slice_to_fp16_in_place(head_vec);
            }
        }

        self.len += 1;
        Ok(phys_slot)
    }

    /// Evicts `evict_tokens` from the front of Zone 2 and shifts remaining tokens left,
    /// rotating each KV head to its updated physical slot `zone2_base_slot + new_offset`.
    pub fn evict_and_shift_left(&mut self, evict_tokens: usize) -> Result<usize> {
        if evict_tokens > self.len {
            return Err(MugenError::InvalidConfig(format!(
                "cannot evict {evict_tokens} tokens when only {} are active",
                self.len
            )));
        }
        if evict_tokens == 0 {
            return Ok(self.len);
        }

        self.head = (self.head + evict_tokens) % self.w_ring;
        self.len -= evict_tokens;

        let stride = self.token_stride();
        let layer_stride = self.layer_stride();
        let shift_delta = -(evict_tokens as i64);

        for new_offset in 0..self.len {
            let ring_idx = self.ring_index(new_offset);
            let base = ring_idx * stride;
            let new_phys_pos = i64::from(self.zone2_base_slot + (new_offset as u32));

            match &self.k_pre_shadow {
                ShadowPreRopeStore::Fp32(shadow) => {
                    for layer in 0..self.num_layers {
                        let l_off = base + layer * layer_stride;
                        let src_l = &shadow[l_off..l_off + layer_stride];
                        let dst_l = &mut self.k_rot[l_off..l_off + layer_stride];
                        dst_l.copy_from_slice(src_l);
                        for head_vec in dst_l.chunks_exact_mut(self.head_dim) {
                            apply_rope_scaled_in_place(
                                head_vec,
                                new_phys_pos,
                                self.rope_style,
                                self.rope_theta,
                                self.rope_freq_scale,
                            );
                            if self.simulate_fp16_vram {
                                round_slice_to_fp16_in_place(head_vec);
                            }
                        }
                    }
                }
                ShadowPreRopeStore::Quantized {
                    quant,
                    token_q_bytes,
                    bytes,
                } => {
                    let q_start = ring_idx * (*token_q_bytes);
                    let q_end = q_start + (*token_q_bytes);
                    let dst_tok = &mut self.k_rot[base..base + stride];
                    dequantize_tensor(&bytes[q_start..q_end], stride, *quant, dst_tok)?;
                    for head_vec in dst_tok.chunks_exact_mut(self.head_dim) {
                        apply_rope_scaled_in_place(
                            head_vec,
                            new_phys_pos,
                            self.rope_style,
                            self.rope_theta,
                            self.rope_freq_scale,
                        );
                        if self.simulate_fp16_vram {
                            round_slice_to_fp16_in_place(head_vec);
                        }
                    }
                }
                ShadowPreRopeStore::None => {
                    for layer in 0..self.num_layers {
                        let l_off = base + layer * layer_stride;
                        let dst_l = &mut self.k_rot[l_off..l_off + layer_stride];
                        for head_vec in dst_l.chunks_exact_mut(self.head_dim) {
                            apply_rope_scaled_in_place(
                                head_vec,
                                shift_delta,
                                self.rope_style,
                                self.rope_theta,
                                self.rope_freq_scale,
                            );
                            if self.simulate_fp16_vram {
                                round_slice_to_fp16_in_place(head_vec);
                            }
                        }
                    }
                }
            }
        }

        Ok(self.len)
    }

    /// Reads the rotated `K` slice (`n_head_kv * head_dim` floats) for `layer` at `ring_offset`.
    #[must_use]
    pub fn read_rotated_k(&self, ring_offset: usize, layer: usize) -> Option<&[f32]> {
        if ring_offset >= self.len || layer >= self.num_layers {
            return None;
        }
        let ring_idx = self.ring_index(ring_offset);
        let l_stride = self.layer_stride();
        let offset = ring_idx * self.token_stride() + layer * l_stride;
        Some(&self.k_rot[offset..offset + l_stride])
    }

    /// Reads the unrotated `K_pre` slice (`n_head_kv * head_dim`) for `layer` at `ring_offset`
    /// when `Fp32` shadow storage is active.
    #[must_use]
    pub fn read_shadow_k_pre(&self, ring_offset: usize, layer: usize) -> Option<&[f32]> {
        if ring_offset >= self.len || layer >= self.num_layers {
            return None;
        }
        let ShadowPreRopeStore::Fp32(buf) = &self.k_pre_shadow else {
            return None;
        };
        let ring_idx = self.ring_index(ring_offset);
        let l_stride = self.layer_stride();
        let offset = ring_idx * self.token_stride() + layer * l_stride;
        Some(&buf[offset..offset + l_stride])
    }

    #[inline]
    fn layer_stride(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    #[inline]
    fn token_stride(&self) -> usize {
        self.num_layers * self.layer_stride()
    }

    #[inline]
    fn ring_index(&self, logical_offset: usize) -> usize {
        (self.head + logical_offset) % self.w_ring
    }
}

fn validate_and_compute_ring_elems(
    zone2_base_slot: PhysicalSlot,
    w_ring: usize,
    num_layers: usize,
    n_head_kv: u16,
    head_dim: u16,
    rope_theta: f32,
    rope_freq_scale: f32,
) -> Result<(usize, usize, usize)> {
    if w_ring == 0 {
        return Err(MugenError::InvalidConfig(
            "w_ring must be greater than 0".to_string(),
        ));
    }
    if num_layers == 0 {
        return Err(MugenError::InvalidConfig(
            "num_layers must be greater than 0".to_string(),
        ));
    }
    if n_head_kv == 0 {
        return Err(MugenError::InvalidConfig(
            "n_head_kv must be greater than 0".to_string(),
        ));
    }
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(MugenError::InvalidConfig(
            "rope_theta must be finite and positive".to_string(),
        ));
    }
    if !rope_freq_scale.is_finite() || rope_freq_scale <= 0.0 {
        return Err(MugenError::InvalidConfig(
            "rope_freq_scale must be finite and positive".to_string(),
        ));
    }
    validate_head_dim(head_dim)?;

    let ring_u32 = u32::try_from(w_ring)
        .map_err(|_| MugenError::InvalidConfig("w_ring overflows u32".to_string()))?;
    zone2_base_slot.checked_add(ring_u32).ok_or_else(|| {
        MugenError::InvalidConfig("zone2_base_slot + w_ring overflows PhysicalSlot".to_string())
    })?;

    let hd = usize::from(head_dim);
    let nh = usize::from(n_head_kv);
    let layer_stride = nh.checked_mul(hd).ok_or_else(|| {
        MugenError::InvalidConfig("n_head_kv * head_dim overflows usize".to_string())
    })?;
    let stride = num_layers.checked_mul(layer_stride).ok_or_else(|| {
        MugenError::InvalidConfig("num_layers * n_head_kv * head_dim overflows usize".to_string())
    })?;
    let total = w_ring.checked_mul(stride).ok_or_else(|| {
        MugenError::InvalidConfig("w_ring * token_stride overflows usize".to_string())
    })?;
    Ok((hd, nh, total))
}

pub fn evaluate_shift_drift(
    policy: ShiftPolicy,
    n_shifts: usize,
    delta_per_shift: u32,
    head_dim: u16,
    rope_style: RopeStyle,
    simulate_fp16_vram: bool,
) -> Result<DriftReport> {
    validate_head_dim(head_dim)?;
    if delta_per_shift == 0 {
        return Err(MugenError::InvalidConfig(
            "delta_per_shift must be greater than 0".to_string(),
        ));
    }

    let hd = usize::from(head_dim);
    let k_pre = generate_test_k_pre(hd);
    let final_slot: i64 = 3072 + 7;
    let n_shifts_i64 = i64::try_from(n_shifts)
        .map_err(|_| MugenError::OutOfCapacity("n_shifts overflowed i64".into()))?;
    let total_delta = n_shifts_i64
        .checked_mul(i64::from(delta_per_shift))
        .ok_or_else(|| MugenError::OutOfCapacity("shift drift delta overflowed i64".into()))?;
    let start_slot = final_slot
        .checked_add(total_delta)
        .ok_or_else(|| MugenError::OutOfCapacity("shift drift start_slot overflowed i64".into()))?;

    let mut ground_truth = k_pre.clone();
    apply_rope_in_place(
        &mut ground_truth,
        final_slot,
        rope_style,
        DEFAULT_ROPE_THETA,
    );
    if simulate_fp16_vram {
        round_slice_to_fp16_in_place(&mut ground_truth);
    }

    let mut current = k_pre.clone();
    apply_rope_in_place(&mut current, start_slot, rope_style, DEFAULT_ROPE_THETA);
    if simulate_fp16_vram {
        round_slice_to_fp16_in_place(&mut current);
    }

    let mut pos = start_slot;
    let step = i64::from(delta_per_shift);
    for _ in 0..n_shifts {
        pos -= step;
        match policy {
            ShiftPolicy::ShadowPreRopeRing => {
                current.copy_from_slice(&k_pre);
                apply_rope_in_place(&mut current, pos, rope_style, DEFAULT_ROPE_THETA);
                if simulate_fp16_vram {
                    round_slice_to_fp16_in_place(&mut current);
                }
            }
            ShiftPolicy::InPlaceInverseRope => {
                apply_rope_in_place(&mut current, -step, rope_style, DEFAULT_ROPE_THETA);
                if simulate_fp16_vram {
                    round_slice_to_fp16_in_place(&mut current);
                }
            }
        }
    }

    Ok(compute_drift_report(n_shifts, &current, &ground_truth))
}

fn validate_head_dim(head_dim: u16) -> Result<()> {
    if head_dim < 2 || head_dim % 2 != 0 {
        return Err(MugenError::InvalidDimension(format!(
            "head_dim must be an even integer >= 2, got {head_dim}"
        )));
    }
    Ok(())
}

pub fn apply_rope_in_place(
    vec: &mut [f32],
    position_delta: i64,
    rope_style: RopeStyle,
    rope_theta: f32,
) {
    apply_rope_scaled_in_place(vec, position_delta, rope_style, rope_theta, 1.0);
}

pub fn apply_rope_scaled_in_place(
    vec: &mut [f32],
    position_delta: i64,
    rope_style: RopeStyle,
    rope_theta: f32,
    rope_freq_scale: f32,
) {
    let dim = vec.len();
    let half = dim / 2;
    let scaled_pos_f64 = (position_delta as f64) / f64::from(rope_freq_scale);
    let theta_f64 = f64::from(rope_theta);
    let dim_f64 = dim as f64;

    for p in 0..half {
        let exponent = -(2.0 * p as f64) / dim_f64;
        let inv_freq = theta_f64.powf(exponent);
        let (sin, cos) = (scaled_pos_f64 * inv_freq).sin_cos();

        let (i0, i1) = match rope_style {
            RopeStyle::NeoXHalfSplit => (p, p + half),
            RopeStyle::InterleavedPairs => (2 * p, 2 * p + 1),
        };

        let x0 = f64::from(vec[i0]);
        let x1 = f64::from(vec[i1]);
        vec[i0] = (x0 * cos - x1 * sin) as f32;
        vec[i1] = (x0 * sin + x1 * cos) as f32;
    }
}

fn round_slice_to_fp16_in_place(vec: &mut [f32]) {
    for v in vec.iter_mut() {
        *v = f16_bits_to_f32(f32_to_f16_bits(*v));
    }
}

fn generate_test_k_pre(head_dim: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(head_dim);
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    for i in 0..head_dim {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
        let centered = u * 2.0 - 1.0;
        let envelope = 0.5 + 0.5 * ((i as f32 * 0.37).sin());
        out.push(centered * envelope * 2.0);
    }
    out
}

fn compute_drift_report(shifts: usize, candidate: &[f32], reference: &[f32]) -> DriftReport {
    let mut max_abs = 0.0_f32;
    let mut sum_abs = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut norm_c = 0.0_f64;
    let mut norm_r = 0.0_f64;

    for (&c, &r) in candidate.iter().zip(reference.iter()) {
        let diff = (c - r).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        sum_abs += f64::from(diff);
        let cf = f64::from(c);
        let rf = f64::from(r);
        dot += cf * rf;
        norm_c += cf * cf;
        norm_r += rf * rf;
    }

    let mean_abs = (sum_abs / candidate.len() as f64) as f32;
    let denom = norm_c.sqrt() * norm_r.sqrt();
    let cosine = if denom == 0.0 {
        1.0
    } else {
        (dot / denom).clamp(-1.0, 1.0) as f32
    };

    DriftReport {
        shifts,
        max_abs_error: max_abs,
        mean_abs_error: mean_abs,
        cosine_similarity: cosine,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rope::RopeTable;

    #[test]
    fn shadow_ring_beats_inverse_rope_fp16_1000_shifts() {
        for style in [RopeStyle::NeoXHalfSplit, RopeStyle::InterleavedPairs] {
            let shadow =
                evaluate_shift_drift(ShiftPolicy::ShadowPreRopeRing, 1_000, 1, 64, style, true)
                    .expect("shadow fp16 eval");
            let inv =
                evaluate_shift_drift(ShiftPolicy::InPlaceInverseRope, 1_000, 1, 64, style, true)
                    .expect("inverse fp16 eval");

            assert_eq!(shadow.max_abs_error, 0.0);
            assert!(inv.max_abs_error > 0.0);
            assert!(shadow.max_abs_error < inv.max_abs_error);
            assert!(inv.cosine_similarity > 0.99);
        }
    }

    #[test]
    fn multihead_8b_gqa_and_nonzero_zone2_base_slot_alignment() {
        let base_slot: PhysicalSlot = 3072;
        let num_layers = 2usize;
        let n_head_kv = 8u16;
        let head_dim = 128u16;
        let layer_stride = usize::from(n_head_kv) * usize::from(head_dim);
        let token_stride = num_layers * layer_stride;

        let mut shadow_eng = Zone2ShiftEngine::new(
            ShiftPolicy::ShadowPreRopeRing,
            base_slot,
            4,
            num_layers,
            n_head_kv,
            head_dim,
            RopeStyle::NeoXHalfSplit,
            500_000.0,
            false,
        )
        .unwrap();
        let mut inv_eng = Zone2ShiftEngine::new(
            ShiftPolicy::InPlaceInverseRope,
            base_slot,
            4,
            num_layers,
            n_head_kv,
            head_dim,
            RopeStyle::NeoXHalfSplit,
            500_000.0,
            false,
        )
        .unwrap();

        let make_tok = |id: usize| -> Vec<f32> {
            (0..token_stride)
                .map(|i| ((id * 19 + i * 5) as f32 * 0.07).sin())
                .collect()
        };

        for id in 0..4 {
            let t = make_tok(id);
            let slot_s = shadow_eng.push_token_k_pre(&t).unwrap();
            let slot_i = inv_eng.push_token_k_pre(&t).unwrap();
            assert_eq!(slot_s, base_slot + id as u32);
            assert_eq!(slot_i, base_slot + id as u32);
        }

        let tok2 = make_tok(2);
        for layer in 0..num_layers {
            let mut expected = tok2[layer * layer_stride..(layer + 1) * layer_stride].to_vec();
            for head in expected.chunks_exact_mut(usize::from(head_dim)) {
                apply_rope_in_place(head, 3074, RopeStyle::NeoXHalfSplit, 500_000.0);
            }
            let actual_s = shadow_eng.read_rotated_k(2, layer).unwrap();
            assert_eq!(actual_s, expected.as_slice());
        }

        shadow_eng.evict_and_shift_left(2).unwrap();
        inv_eng.evict_and_shift_left(2).unwrap();

        for layer in 0..num_layers {
            let mut expected = tok2[layer * layer_stride..(layer + 1) * layer_stride].to_vec();
            for head in expected.chunks_exact_mut(usize::from(head_dim)) {
                apply_rope_in_place(head, 3072, RopeStyle::NeoXHalfSplit, 500_000.0);
            }
            let actual_s = shadow_eng.read_rotated_k(0, layer).unwrap();
            let actual_i = inv_eng.read_rotated_k(0, layer).unwrap();
            assert_eq!(actual_s, expected.as_slice());
            for (a, b) in actual_i.iter().zip(expected.iter()) {
                assert!((a - b).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn from_config_matches_exact_quantized_shadow_budget_and_non_unit_rope_freq_scale() {
        // Devin D21 & D22 verification:
        // 1. from_config allocates exact quantized shadow ring bytes == config.required_shadow_ring_bytes()
        // 2. rope_freq_scale != 1.0 (e.g. 2.5) matches RopeTable::apply_in_place both on push and after left-shift
        let mut cfg = MugenConfig::default_8b_8k();
        cfg.geometry.n_layer = 2;
        cfg.geometry.n_head_kv = 2;
        cfg.geometry.head_dim = 32;
        cfg.geometry.page_tokens = 32;
        cfg.geometry.quant_type = QuantType::Fp16;
        cfg.geometry.rope_freq_scale = 2.5;
        cfg.w_pin = 64;
        cfg.w_swap = 128;
        cfg.w_ring = 64;
        cfg.evict_batch_pages = 1;

        let exact_bytes = cfg.required_shadow_ring_bytes().unwrap();
        // 64 tokens * 2 layers * 2 heads * 32 dim = 8192 elements * 2 bytes (Fp16) = 16,384 bytes
        assert_eq!(exact_bytes, 16_384);
        cfg.max_host_staging_bytes = exact_bytes;

        let mut shadow_eng = Zone2ShiftEngine::from_config(&cfg, false).unwrap();
        assert_eq!(shadow_eng.shadow_ram_bytes() as u64, exact_bytes);
        assert_eq!(shadow_eng.rope_freq_scale(), 2.5);

        let mut inv_cfg = cfg.clone();
        inv_cfg.shift_policy = ShiftPolicy::InPlaceInverseRope;
        inv_cfg.max_host_staging_bytes = 0;
        let mut inv_eng = Zone2ShiftEngine::from_config(&inv_cfg, false).unwrap();
        assert_eq!(inv_eng.shadow_ram_bytes(), 0);

        let rope_table = RopeTable::new(
            cfg.total_window(),
            cfg.geometry.head_dim,
            cfg.geometry.rope_freq_base,
            cfg.geometry.rope_freq_scale,
            cfg.geometry.rope_style,
        )
        .unwrap();

        let layer_stride = usize::from(cfg.geometry.n_head_kv) * usize::from(cfg.geometry.head_dim);
        let tok_stride = usize::from(cfg.geometry.n_layer) * layer_stride;
        let make_tok = |id: usize| -> Vec<f32> {
            (0..tok_stride)
                .map(|i| f16_bits_to_f32(f32_to_f16_bits(((id * 13 + i * 3) as f32 * 0.05).sin())))
                .collect()
        };

        for id in 0..4 {
            let t = make_tok(id);
            shadow_eng.push_token_k_pre(&t).unwrap();
            inv_eng.push_token_k_pre(&t).unwrap();
        }

        // Token 2 sits at physical slot 192 + 2 = 194 before shift. Compare against RopeTable at slot 194!
        let tok2 = make_tok(2);
        let mut expected_before = tok2[0..layer_stride].to_vec();
        rope_table
            .apply_in_place(&mut expected_before, cfg.geometry.n_head_kv, 194)
            .unwrap();
        for (a, b) in shadow_eng
            .read_rotated_k(2, 0)
            .unwrap()
            .iter()
            .zip(expected_before.iter())
        {
            assert!((a - b).abs() < 1e-5, "push mismatch: {a} vs {b}");
        }

        // Evict 2 tokens -> Token 2 shifts left to physical slot 192! Compare both engines against RopeTable at 192!
        shadow_eng.evict_and_shift_left(2).unwrap();
        inv_eng.evict_and_shift_left(2).unwrap();

        let mut expected_after = tok2[0..layer_stride].to_vec();
        rope_table
            .apply_in_place(&mut expected_after, cfg.geometry.n_head_kv, 192)
            .unwrap();
        for (a, b) in shadow_eng
            .read_rotated_k(0, 0)
            .unwrap()
            .iter()
            .zip(expected_after.iter())
        {
            assert!((a - b).abs() < 1e-5, "shadow shift mismatch: {a} vs {b}");
        }
        for (a, b) in inv_eng
            .read_rotated_k(0, 0)
            .unwrap()
            .iter()
            .zip(expected_after.iter())
        {
            assert!((a - b).abs() < 1e-4, "inverse shift mismatch: {a} vs {b}");
        }

        // Devin D33 regression: Q4_0 block with max=1.0 and small 0.05 component (rounds to 0 in Q4_0)
        // must use the exact same dequantized K_pre at initial push and after left-shift!
        let mut q4_cfg = cfg.clone();
        q4_cfg.geometry.quant_type = QuantType::Q4_0;
        q4_cfg.max_host_staging_bytes = q4_cfg.required_shadow_ring_bytes().unwrap();
        let mut q4_eng = Zone2ShiftEngine::from_config(&q4_cfg, false).unwrap();
        let mut sparse_tok = vec![0.0_f32; tok_stride];
        sparse_tok[0] = 1.0;
        sparse_tok[1] = 0.05; // rounds to 0 under Q4_0 when paired with 1.0 in group-32
        let mut q_buf = vec![0u8; (tok_stride / 32) * QuantType::Q4_0.bytes_per_group32()];
        quantize_into(&sparse_tok, QuantType::Q4_0, &mut q_buf).unwrap();
        let mut deq_ref = vec![0.0_f32; tok_stride];
        dequantize_tensor(&q_buf, tok_stride, QuantType::Q4_0, &mut deq_ref).unwrap();

        q4_eng.push_token_k_pre(&sparse_tok).unwrap();
        q4_eng.push_token_k_pre(&sparse_tok).unwrap();

        let mut exp_push_1 = deq_ref[0..layer_stride].to_vec();
        rope_table
            .apply_in_place(&mut exp_push_1, q4_cfg.geometry.n_head_kv, 193)
            .unwrap();
        for (a, b) in q4_eng
            .read_rotated_k(1, 0)
            .unwrap()
            .iter()
            .zip(exp_push_1.iter())
        {
            assert!(
                (a - b).abs() < 1e-5,
                "Q4_0 push must match dequantized rotation"
            );
        }

        q4_eng.evict_and_shift_left(1).unwrap();
        let mut exp_shift_0 = deq_ref[0..layer_stride].to_vec();
        rope_table
            .apply_in_place(&mut exp_shift_0, q4_cfg.geometry.n_head_kv, 192)
            .unwrap();
        for (a, b) in q4_eng
            .read_rotated_k(0, 0)
            .unwrap()
            .iter()
            .zip(exp_shift_0.iter())
        {
            assert!(
                (a - b).abs() < 1e-5,
                "Q4_0 shift must match dequantized rotation"
            );
        }
    }
}
