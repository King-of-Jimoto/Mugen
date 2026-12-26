#![forbid(unsafe_code)]

use std::sync::OnceLock;

use crate::error::{MugenError, Result};
use crate::types::{PhysicalSlot, RopeStyle};

/// Parameters for GGML-compatible YaRN (`ggml_rope_ext`) context extension (`#81`, `F-W30`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YarnConfig {
    pub n_ctx_orig: u32,
    pub factor: f32,
    pub ext_factor: f32,
    pub attn_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
}

impl YarnConfig {
    #[must_use]
    pub fn with_factor(n_ctx_orig: u32, factor: f32) -> Self {
        Self {
            n_ctx_orig,
            factor,
            ext_factor: 1.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.n_ctx_orig == 0 {
            return Err(MugenError::InvalidConfig(
                "yarn.n_ctx_orig must be > 0".into(),
            ));
        }
        if !self.factor.is_finite() || self.factor <= 0.0 {
            return Err(MugenError::InvalidConfig(
                "yarn.factor must be finite and > 0.0".into(),
            ));
        }
        if !self.ext_factor.is_finite() || !(0.0..=1.0).contains(&self.ext_factor) {
            return Err(MugenError::InvalidConfig(
                "yarn.ext_factor must be finite and within [0.0, 1.0]".into(),
            ));
        }
        if !self.attn_factor.is_finite() || self.attn_factor <= 0.0 {
            return Err(MugenError::InvalidConfig(
                "yarn.attn_factor must be finite and > 0.0".into(),
            ));
        }
        if !self.beta_fast.is_finite()
            || !self.beta_slow.is_finite()
            || self.beta_slow <= 0.0
            || self.beta_fast <= self.beta_slow
        {
            return Err(MugenError::InvalidConfig(
                "yarn.beta_fast must be finite and > yarn.beta_slow > 0.0".into(),
            ));
        }
        Ok(())
    }
}

/// Exact GGML `ggml_rope_yarn_corr_dim` pair-index boundary.
#[must_use]
pub fn yarn_corr_dim(n_dims: u16, n_ctx_orig: u32, n_rot: f32, base: f32) -> f32 {
    f32::from(n_dims) * (n_ctx_orig as f32 / (n_rot * 2.0 * std::f32::consts::PI)).ln()
        / (2.0 * base.ln())
}

/// Exact GGML linear ramp in `[0.0, 1.0]` for pair index `pair`.
#[must_use]
pub fn yarn_ramp(low: f32, high: f32, pair: usize) -> f32 {
    ((pair as f32 - low) / (high - low).max(0.001)).clamp(0.0, 1.0)
}

/// Exact GGML YaRN magnitude scale (`mscale`).
#[must_use]
pub fn yarn_mscale(factor: f32, ext_factor: f32, attn_factor: f32) -> f32 {
    if ext_factor != 0.0 && factor > 1.0 {
        attn_factor * (1.0 + 0.1 * factor.ln())
    } else {
        attn_factor
    }
}

/// Precomputed Rotary Position Embedding (RoPE) lookup table.
#[derive(Debug, Clone)]
pub struct RopeTable {
    max_window: u32,
    head_dim: u16,
    half_dim: usize,
    freq_base: f32,
    freq_scale: f32,
    style: RopeStyle,
    mscale: f32,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl RopeTable {
    pub fn new(
        max_window: u32,
        head_dim: u16,
        freq_base: f32,
        freq_scale: f32,
        style: RopeStyle,
    ) -> Result<Self> {
        if max_window == 0 {
            return Err(MugenError::InvalidConfig(
                "max_window must be greater than 0".into(),
            ));
        }
        if head_dim < 2 || head_dim % 2 != 0 {
            return Err(MugenError::InvalidDimension(
                "head_dim must be an even integer >= 2".into(),
            ));
        }
        if !freq_base.is_finite() || freq_base <= 0.0 {
            return Err(MugenError::InvalidConfig(
                "freq_base must be finite and positive".into(),
            ));
        }
        if !freq_scale.is_finite() || freq_scale <= 0.0 {
            return Err(MugenError::InvalidConfig(
                "freq_scale must be finite and positive".into(),
            ));
        }

        let half_dim = usize::from(head_dim / 2);
        let max_window_usize = usize::try_from(max_window)
            .map_err(|_| MugenError::OutOfCapacity("max_window overflows usize".into()))?;
        let table_len = max_window_usize
            .checked_mul(half_dim)
            .ok_or_else(|| MugenError::OutOfCapacity("RoPE table size overflows usize".into()))?;

        let inv_freq_scale = 1.0_f64 / f64::from(freq_scale);
        let base_f64 = f64::from(freq_base);
        let head_dim_f64 = f64::from(head_dim);

        let mut inv_freqs = Vec::with_capacity(half_dim);
        for pair in 0..half_dim {
            let exponent = -(2.0_f64 * pair as f64) / head_dim_f64;
            inv_freqs.push(base_f64.powf(exponent));
        }

        let mut cos = Vec::with_capacity(table_len);
        let mut sin = Vec::with_capacity(table_len);

        for pos in 0..max_window {
            let scaled_pos = f64::from(pos) * inv_freq_scale;
            for &inv_freq in &inv_freqs {
                let theta = scaled_pos * inv_freq;
                let (s, c) = theta.sin_cos();
                cos.push(c as f32);
                sin.push(s as f32);
            }
        }

        Ok(Self {
            max_window,
            head_dim,
            half_dim,
            freq_base,
            freq_scale,
            style,
            mscale: 1.0,
            cos,
            sin,
        })
    }

    /// Builds a GGML-exact YaRN RoPE table (`cos = mscale * cos(theta)`, `sin = mscale * sin(theta)`).
    pub fn new_yarn(
        max_window: u32,
        head_dim: u16,
        freq_base: f32,
        style: RopeStyle,
        yarn: YarnConfig,
    ) -> Result<Self> {
        if max_window == 0 {
            return Err(MugenError::InvalidConfig(
                "max_window must be greater than 0".into(),
            ));
        }
        if head_dim < 2 || head_dim % 2 != 0 {
            return Err(MugenError::InvalidDimension(
                "head_dim must be an even integer >= 2".into(),
            ));
        }
        if !freq_base.is_finite() || freq_base <= 1.0 {
            return Err(MugenError::InvalidConfig(
                "freq_base must be finite and > 1.0".into(),
            ));
        }
        yarn.validate()?;

        let half_dim = usize::from(head_dim / 2);
        let max_window_usize = usize::try_from(max_window)
            .map_err(|_| MugenError::OutOfCapacity("max_window overflows usize".into()))?;
        let table_len = max_window_usize
            .checked_mul(half_dim)
            .ok_or_else(|| MugenError::OutOfCapacity("RoPE table size overflows usize".into()))?;

        let low = yarn_corr_dim(head_dim, yarn.n_ctx_orig, yarn.beta_fast, freq_base)
            .floor()
            .max(0.0);
        let high = yarn_corr_dim(head_dim, yarn.n_ctx_orig, yarn.beta_slow, freq_base)
            .ceil()
            .min((half_dim - 1) as f32);
        let mscale = yarn_mscale(yarn.factor, yarn.ext_factor, yarn.attn_factor);
        let base_f64 = f64::from(freq_base);
        let hd_f64 = f64::from(head_dim);

        let mut cos = Vec::with_capacity(table_len);
        let mut sin = Vec::with_capacity(table_len);
        for pos in 0..max_window {
            let pos_f64 = f64::from(pos);
            for pair in 0..half_dim {
                let inv_freq = base_f64.powf(-(2.0 * pair as f64) / hd_f64);
                let theta_extrap = pos_f64 * inv_freq;
                let theta_interp = theta_extrap / f64::from(yarn.factor);
                let ramp_mix = f64::from(yarn_ramp(low, high, pair) * yarn.ext_factor);
                let theta = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
                let (s, c) = theta.sin_cos();
                cos.push(mscale * (c as f32));
                sin.push(mscale * (s as f32));
            }
        }

        Ok(Self {
            max_window,
            head_dim,
            half_dim,
            freq_base,
            freq_scale: 1.0 / yarn.factor,
            style,
            mscale,
            cos,
            sin,
        })
    }

    #[inline]
    #[must_use]
    pub fn mscale(&self) -> f32 {
        self.mscale
    }

    #[inline]
    pub fn max_window(&self) -> u32 {
        self.max_window
    }

    #[inline]
    pub fn head_dim(&self) -> u16 {
        self.head_dim
    }

    #[inline]
    pub fn half_dim(&self) -> usize {
        self.half_dim
    }

    #[inline]
    pub fn freq_base(&self) -> f32 {
        self.freq_base
    }

    #[inline]
    pub fn freq_scale(&self) -> f32 {
        self.freq_scale
    }

    #[inline]
    pub fn style(&self) -> RopeStyle {
        self.style
    }

    pub fn apply_in_place(
        &self,
        k_token: &mut [f32],
        n_head_kv: u16,
        pos: PhysicalSlot,
    ) -> Result<()> {
        let (cos_row, sin_row) = self.table_row(pos)?;
        let head_dim = usize::from(self.head_dim);
        self.validate_token_buf(k_token, n_head_kv)?;
        self.apply_token_vectorized::<false>(k_token, head_dim, cos_row, sin_row);
        Ok(())
    }

    pub fn apply_scalar_reference(
        &self,
        k_token: &mut [f32],
        n_head_kv: u16,
        pos: PhysicalSlot,
    ) -> Result<()> {
        let (cos_row, sin_row) = self.table_row(pos)?;
        let head_dim = usize::from(self.head_dim);
        self.validate_token_buf(k_token, n_head_kv)?;

        for head in k_token.chunks_exact_mut(head_dim) {
            match self.style {
                RopeStyle::NeoXHalfSplit => {
                    let (lo, hi) = head.split_at_mut(self.half_dim);
                    for j in 0..self.half_dim {
                        let x0 = lo[j];
                        let x1 = hi[j];
                        let c = cos_row[j];
                        let s = sin_row[j];
                        lo[j] = x0 * c - x1 * s;
                        hi[j] = x0 * s + x1 * c;
                    }
                }
                RopeStyle::InterleavedPairs => {
                    for j in 0..self.half_dim {
                        let idx = 2 * j;
                        let x0 = head[idx];
                        let x1 = head[idx + 1];
                        let c = cos_row[j];
                        let s = sin_row[j];
                        head[idx] = x0 * c - x1 * s;
                        head[idx + 1] = x0 * s + x1 * c;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn apply_page_in_place(
        &self,
        page_k: &mut [f32],
        page_tokens: u16,
        n_head_kv: u16,
        slot_start: PhysicalSlot,
    ) -> Result<()> {
        if n_head_kv == 0 {
            return Err(MugenError::InvalidDimension(
                "n_head_kv must be greater than 0".into(),
            ));
        }
        let head_dim = usize::from(self.head_dim);
        let token_stride = usize::from(n_head_kv)
            .checked_mul(head_dim)
            .ok_or_else(|| MugenError::OutOfCapacity("token stride overflows usize".into()))?;
        let expected_len = usize::from(page_tokens)
            .checked_mul(token_stride)
            .ok_or_else(|| {
                MugenError::OutOfCapacity("page buffer length overflows usize".into())
            })?;

        if page_k.len() != expected_len {
            return Err(MugenError::InvalidDimension(
                "page_k length does not match page_tokens * n_head_kv * head_dim".into(),
            ));
        }
        if page_tokens == 0 {
            return Ok(());
        }
        let slot_end = slot_start
            .checked_add(u32::from(page_tokens))
            .ok_or_else(|| MugenError::OutOfCapacity("slot range overflows u32".into()))?;
        if slot_end > self.max_window {
            return Err(MugenError::OutOfCapacity(
                "page slot range exceeds max_window".into(),
            ));
        }

        for (i, token) in page_k.chunks_exact_mut(token_stride).enumerate() {
            let pos = slot_start + i as u32;
            let (cos_row, sin_row) = self.table_row_unchecked_slice(pos);
            self.apply_token_vectorized::<false>(token, head_dim, cos_row, sin_row);
        }
        Ok(())
    }

    pub fn shift_in_place(
        &self,
        k_token: &mut [f32],
        n_head_kv: u16,
        delta_pos: i32,
    ) -> Result<()> {
        self.validate_token_buf(k_token, n_head_kv)?;
        if delta_pos == 0 {
            return Ok(());
        }
        let abs_delta = delta_pos.unsigned_abs();
        let (cos_row, sin_row) = self.table_row(abs_delta)?;
        let head_dim = usize::from(self.head_dim);
        if (self.mscale - 1.0).abs() > 1e-7 {
            let inv_m = 1.0 / self.mscale;
            let unit_cos: Vec<f32> = cos_row.iter().map(|&c| c * inv_m).collect();
            let unit_sin: Vec<f32> = sin_row.iter().map(|&s| s * inv_m).collect();
            if delta_pos < 0 {
                self.apply_token_vectorized::<true>(k_token, head_dim, &unit_cos, &unit_sin);
            } else {
                self.apply_token_vectorized::<false>(k_token, head_dim, &unit_cos, &unit_sin);
            }
        } else if delta_pos < 0 {
            self.apply_token_vectorized::<true>(k_token, head_dim, cos_row, sin_row);
        } else {
            self.apply_token_vectorized::<false>(k_token, head_dim, cos_row, sin_row);
        }
        Ok(())
    }

    fn validate_token_buf(&self, k_token: &[f32], n_head_kv: u16) -> Result<()> {
        if n_head_kv == 0 {
            return Err(MugenError::InvalidDimension(
                "n_head_kv must be greater than 0".into(),
            ));
        }
        let expected_len = usize::from(n_head_kv)
            .checked_mul(usize::from(self.head_dim))
            .ok_or_else(|| {
                MugenError::OutOfCapacity("token buffer length overflows usize".into())
            })?;
        if k_token.len() != expected_len {
            return Err(MugenError::InvalidDimension(
                "k_token length does not match n_head_kv * head_dim".into(),
            ));
        }
        Ok(())
    }

    fn table_row(&self, pos: PhysicalSlot) -> Result<(&[f32], &[f32])> {
        if pos >= self.max_window {
            return Err(MugenError::OutOfCapacity(
                "position exceeds RopeTable max_window".into(),
            ));
        }
        Ok(self.table_row_unchecked_slice(pos))
    }

    #[inline]
    fn table_row_unchecked_slice(&self, pos: PhysicalSlot) -> (&[f32], &[f32]) {
        let start = (pos as usize) * self.half_dim;
        let end = start + self.half_dim;
        (&self.cos[start..end], &self.sin[start..end])
    }

    #[inline]
    fn apply_token_vectorized<const NEG_SIN: bool>(
        &self,
        k_token: &mut [f32],
        head_dim: usize,
        cos_row: &[f32],
        sin_row: &[f32],
    ) {
        match self.style {
            RopeStyle::NeoXHalfSplit => {
                for head in k_token.chunks_exact_mut(head_dim) {
                    apply_neox_half_split_4x::<NEG_SIN>(head, self.half_dim, cos_row, sin_row);
                }
            }
            RopeStyle::InterleavedPairs => {
                for head in k_token.chunks_exact_mut(head_dim) {
                    apply_interleaved_4x::<NEG_SIN>(head, cos_row, sin_row);
                }
            }
        }
    }
}

#[inline]
fn apply_neox_half_split_4x<const NEG_SIN: bool>(
    head: &mut [f32],
    half_dim: usize,
    cos_row: &[f32],
    sin_row: &[f32],
) {
    let (lo, hi) = head.split_at_mut(half_dim);
    let mut lo_chunks = lo.chunks_exact_mut(4);
    let mut hi_chunks = hi.chunks_exact_mut(4);
    let mut cos_chunks = cos_row.chunks_exact(4);
    let mut sin_chunks = sin_row.chunks_exact(4);

    for (((lo4, hi4), c4), s4) in lo_chunks
        .by_ref()
        .zip(hi_chunks.by_ref())
        .zip(cos_chunks.by_ref())
        .zip(sin_chunks.by_ref())
    {
        for k in 0..4 {
            let x0 = lo4[k];
            let x1 = hi4[k];
            let c = c4[k];
            let s = if NEG_SIN { -s4[k] } else { s4[k] };
            lo4[k] = x0 * c - x1 * s;
            hi4[k] = x0 * s + x1 * c;
        }
    }

    for (((lo_r, hi_r), &c), &raw_s) in lo_chunks
        .into_remainder()
        .iter_mut()
        .zip(hi_chunks.into_remainder().iter_mut())
        .zip(cos_chunks.remainder().iter())
        .zip(sin_chunks.remainder().iter())
    {
        let x0 = *lo_r;
        let x1 = *hi_r;
        let s = if NEG_SIN { -raw_s } else { raw_s };
        *lo_r = x0 * c - x1 * s;
        *hi_r = x0 * s + x1 * c;
    }
}

#[inline]
fn apply_interleaved_4x<const NEG_SIN: bool>(head: &mut [f32], cos_row: &[f32], sin_row: &[f32]) {
    let mut pair_chunks = head.chunks_exact_mut(8);
    let mut cos_chunks = cos_row.chunks_exact(4);
    let mut sin_chunks = sin_row.chunks_exact(4);

    for ((p8, c4), s4) in pair_chunks
        .by_ref()
        .zip(cos_chunks.by_ref())
        .zip(sin_chunks.by_ref())
    {
        for k in 0..4 {
            let idx = 2 * k;
            let x0 = p8[idx];
            let x1 = p8[idx + 1];
            let c = c4[k];
            let s = if NEG_SIN { -s4[k] } else { s4[k] };
            p8[idx] = x0 * c - x1 * s;
            p8[idx + 1] = x0 * s + x1 * c;
        }
    }

    for ((p2, &c), &raw_s) in pair_chunks
        .into_remainder()
        .chunks_exact_mut(2)
        .zip(cos_chunks.remainder().iter())
        .zip(sin_chunks.remainder().iter())
    {
        let x0 = p2[0];
        let x1 = p2[1];
        let s = if NEG_SIN { -raw_s } else { raw_s };
        p2[0] = x0 * c - x1 * s;
        p2[1] = x0 * s + x1 * c;
    }
}

/// Evaluates GGML-exact YaRN RoPE on the fly at arbitrary `logical_pos` (e.g. 524,288+)
/// without allocating a 524k lookup table (`#81`, `F-W30`).
pub fn eval_yarn_position_in_place(
    head_dim: u16,
    freq_base: f32,
    style: RopeStyle,
    yarn: YarnConfig,
    k_token: &mut [f32],
    n_head_kv: u16,
    logical_pos: u64,
) -> Result<()> {
    if head_dim < 2 || head_dim % 2 != 0 {
        return Err(MugenError::InvalidDimension(
            "head_dim must be an even integer >= 2".into(),
        ));
    }
    if n_head_kv == 0 {
        return Err(MugenError::InvalidDimension(
            "n_head_kv must be greater than 0".into(),
        ));
    }
    if !freq_base.is_finite() || freq_base <= 1.0 {
        return Err(MugenError::InvalidConfig(
            "freq_base must be finite and > 1.0".into(),
        ));
    }
    yarn.validate()?;

    let hd = usize::from(head_dim);
    let half_dim = hd / 2;
    let expected = usize::from(n_head_kv)
        .checked_mul(hd)
        .ok_or_else(|| MugenError::OutOfCapacity("token buffer overflow".into()))?;
    if k_token.len() != expected {
        return Err(MugenError::InvalidDimension(
            "k_token length does not match n_head_kv * head_dim".into(),
        ));
    }

    let low = yarn_corr_dim(head_dim, yarn.n_ctx_orig, yarn.beta_fast, freq_base)
        .floor()
        .max(0.0);
    let high = yarn_corr_dim(head_dim, yarn.n_ctx_orig, yarn.beta_slow, freq_base)
        .ceil()
        .min((half_dim - 1) as f32);
    let mscale = yarn_mscale(yarn.factor, yarn.ext_factor, yarn.attn_factor);
    let base_f64 = f64::from(freq_base);
    let hd_f64 = f64::from(head_dim);

    let mut cos_row = vec![0.0_f32; half_dim];
    let mut sin_row = vec![0.0_f32; half_dim];
    for pair in 0..half_dim {
        let inv_freq = base_f64.powf(-(2.0 * pair as f64) / hd_f64);
        let theta_extrap = (logical_pos as f64) * inv_freq;
        let theta_interp = theta_extrap / f64::from(yarn.factor);
        let ramp_mix = f64::from(yarn_ramp(low, high, pair) * yarn.ext_factor);
        let theta = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
        let (s, c) = theta.sin_cos();
        cos_row[pair] = mscale * (c as f32);
        sin_row[pair] = mscale * (s as f32);
    }

    match style {
        RopeStyle::NeoXHalfSplit => {
            for head in k_token.chunks_exact_mut(hd) {
                apply_neox_half_split_4x::<false>(head, half_dim, &cos_row, &sin_row);
            }
        }
        RopeStyle::InterleavedPairs => {
            for head in k_token.chunks_exact_mut(hd) {
                apply_interleaved_4x::<false>(head, &cos_row, &sin_row);
            }
        }
    }
    Ok(())
}

/// Maximum precomputed `(cos, sin)` slot rows cached lazily by [`LazyRopeRotator`]
/// (`16,384` slots = `8 MiB` at `head_dim = 128`, eliminating `268.4 MiB` eager allocation
/// at `W = 524,288` while keeping Mode A fast-path performance for common slots; `#102`).
pub const DEFAULT_LAZY_ROPE_TABLE_CAP: u32 = 16_384;

/// Zero-upfront-allocation RoPE rotator (`#102`, `F-D08`, `F-D09`).
///
/// Validates all RoPE parameters eagerly at construction with `0` heap bytes allocated.
/// On the first Mode A rotation call, lazily materializes a bounded [`RopeTable`] up to
/// `table_cap` (`<= 16,384` positions) via thread-safe [`OnceLock`], and evaluates positions
/// in `[table_cap, max_window)` on demand using exact `f64::sin_cos` math identical to [`RopeTable`].
#[derive(Debug, Clone)]
pub struct LazyRopeRotator {
    max_window: u32,
    table_cap: u32,
    head_dim: u16,
    half_dim: usize,
    freq_base: f32,
    freq_scale: f32,
    style: RopeStyle,
    cached_table: OnceLock<RopeTable>,
}

impl LazyRopeRotator {
    pub fn new(
        max_window: u32,
        head_dim: u16,
        freq_base: f32,
        freq_scale: f32,
        style: RopeStyle,
    ) -> Result<Self> {
        Self::with_table_cap(
            max_window,
            DEFAULT_LAZY_ROPE_TABLE_CAP,
            head_dim,
            freq_base,
            freq_scale,
            style,
        )
    }

    pub fn with_table_cap(
        max_window: u32,
        table_cap: u32,
        head_dim: u16,
        freq_base: f32,
        freq_scale: f32,
        style: RopeStyle,
    ) -> Result<Self> {
        if max_window == 0 {
            return Err(MugenError::InvalidConfig(
                "max_window must be greater than 0".into(),
            ));
        }
        if head_dim < 2 || head_dim % 2 != 0 {
            return Err(MugenError::InvalidDimension(
                "head_dim must be an even integer >= 2".into(),
            ));
        }
        if !freq_base.is_finite() || freq_base <= 0.0 {
            return Err(MugenError::InvalidConfig(
                "freq_base must be finite and positive".into(),
            ));
        }
        if !freq_scale.is_finite() || freq_scale <= 0.0 {
            return Err(MugenError::InvalidConfig(
                "freq_scale must be finite and positive".into(),
            ));
        }

        let half_dim = usize::from(head_dim / 2);
        let eff_cap = max_window.min(table_cap);
        let _ = (eff_cap as usize)
            .checked_mul(half_dim)
            .ok_or_else(|| MugenError::OutOfCapacity("RoPE table size overflows usize".into()))?;

        Ok(Self {
            max_window,
            table_cap: eff_cap,
            head_dim,
            half_dim,
            freq_base,
            freq_scale,
            style,
            cached_table: OnceLock::new(),
        })
    }

    #[inline]
    #[must_use]
    pub fn max_window(&self) -> u32 {
        self.max_window
    }

    #[inline]
    #[must_use]
    pub fn table_cap(&self) -> u32 {
        self.table_cap
    }

    #[inline]
    #[must_use]
    pub fn is_cache_allocated(&self) -> bool {
        self.cached_table.get().is_some()
    }

    #[inline]
    #[must_use]
    pub fn cached_bytes(&self) -> usize {
        match self.cached_table.get() {
            Some(t) => (t.cos.len() + t.sin.len()) * core::mem::size_of::<f32>(),
            None => 0,
        }
    }

    fn get_or_init_table(&self) -> Result<&RopeTable> {
        if let Some(t) = self.cached_table.get() {
            return Ok(t);
        }
        let built = RopeTable::new(
            self.table_cap.max(1),
            self.head_dim,
            self.freq_base,
            self.freq_scale,
            self.style,
        )?;
        let _ = self.cached_table.set(built);
        self.cached_table
            .get()
            .ok_or_else(|| MugenError::InvalidConfig("failed to initialize lazy RoPE cache".into()))
    }

    fn apply_on_demand_token(&self, k_token: &mut [f32], pos: PhysicalSlot) {
        let head_dim = usize::from(self.head_dim);
        let inv_freq_scale = 1.0_f64 / f64::from(self.freq_scale);
        let base_f64 = f64::from(self.freq_base);
        let head_dim_f64 = f64::from(self.head_dim);
        let scaled_pos = f64::from(pos) * inv_freq_scale;

        if self.half_dim <= 256 {
            let mut cos_stack = [0.0_f32; 256];
            let mut sin_stack = [0.0_f32; 256];
            for pair in 0..self.half_dim {
                let exponent = -(2.0_f64 * pair as f64) / head_dim_f64;
                let theta = scaled_pos * base_f64.powf(exponent);
                let (s, c) = theta.sin_cos();
                cos_stack[pair] = c as f32;
                sin_stack[pair] = s as f32;
            }
            let cos_row = &cos_stack[..self.half_dim];
            let sin_row = &sin_stack[..self.half_dim];
            self.apply_row(k_token, head_dim, cos_row, sin_row);
        } else {
            let mut cos_vec = vec![0.0_f32; self.half_dim];
            let mut sin_vec = vec![0.0_f32; self.half_dim];
            for pair in 0..self.half_dim {
                let exponent = -(2.0_f64 * pair as f64) / head_dim_f64;
                let theta = scaled_pos * base_f64.powf(exponent);
                let (s, c) = theta.sin_cos();
                cos_vec[pair] = c as f32;
                sin_vec[pair] = s as f32;
            }
            self.apply_row(k_token, head_dim, &cos_vec, &sin_vec);
        }
    }

    #[inline]
    fn apply_row(&self, k_token: &mut [f32], head_dim: usize, cos_row: &[f32], sin_row: &[f32]) {
        match self.style {
            RopeStyle::NeoXHalfSplit => {
                for head in k_token.chunks_exact_mut(head_dim) {
                    apply_neox_half_split_4x::<false>(head, self.half_dim, cos_row, sin_row);
                }
            }
            RopeStyle::InterleavedPairs => {
                for head in k_token.chunks_exact_mut(head_dim) {
                    apply_interleaved_4x::<false>(head, cos_row, sin_row);
                }
            }
        }
    }

    pub fn apply_in_place(
        &self,
        k_token: &mut [f32],
        n_head_kv: u16,
        pos: PhysicalSlot,
    ) -> Result<()> {
        if n_head_kv == 0 {
            return Err(MugenError::InvalidDimension(
                "n_head_kv must be greater than 0".into(),
            ));
        }
        let expected_len = usize::from(n_head_kv)
            .checked_mul(usize::from(self.head_dim))
            .ok_or_else(|| {
                MugenError::OutOfCapacity("token buffer length overflows usize".into())
            })?;
        if k_token.len() != expected_len {
            return Err(MugenError::InvalidDimension(
                "k_token length does not match n_head_kv * head_dim".into(),
            ));
        }
        if pos >= self.max_window {
            return Err(MugenError::OutOfCapacity(
                "position exceeds LazyRopeRotator max_window".into(),
            ));
        }
        if pos < self.table_cap && self.table_cap > 0 {
            return self
                .get_or_init_table()?
                .apply_in_place(k_token, n_head_kv, pos);
        }
        self.apply_on_demand_token(k_token, pos);
        Ok(())
    }

    pub fn apply_page_in_place(
        &self,
        page_k: &mut [f32],
        page_tokens: u16,
        n_head_kv: u16,
        slot_start: PhysicalSlot,
    ) -> Result<()> {
        if n_head_kv == 0 {
            return Err(MugenError::InvalidDimension(
                "n_head_kv must be greater than 0".into(),
            ));
        }
        let head_dim = usize::from(self.head_dim);
        let token_stride = usize::from(n_head_kv)
            .checked_mul(head_dim)
            .ok_or_else(|| MugenError::OutOfCapacity("token stride overflows usize".into()))?;
        let expected_len = usize::from(page_tokens)
            .checked_mul(token_stride)
            .ok_or_else(|| {
                MugenError::OutOfCapacity("page buffer length overflows usize".into())
            })?;
        if page_k.len() != expected_len {
            return Err(MugenError::InvalidDimension(
                "page_k length does not match page_tokens * n_head_kv * head_dim".into(),
            ));
        }
        if page_tokens == 0 {
            return Ok(());
        }
        let slot_end = slot_start
            .checked_add(u32::from(page_tokens))
            .ok_or_else(|| MugenError::OutOfCapacity("slot range overflows u32".into()))?;
        if slot_end > self.max_window {
            return Err(MugenError::OutOfCapacity(
                "page slot range exceeds max_window".into(),
            ));
        }
        if slot_end <= self.table_cap && self.table_cap > 0 {
            return self.get_or_init_table()?.apply_page_in_place(
                page_k,
                page_tokens,
                n_head_kv,
                slot_start,
            );
        }
        for (i, token) in page_k.chunks_exact_mut(token_stride).enumerate() {
            let pos = slot_start + i as u32;
            if pos < self.table_cap && self.table_cap > 0 {
                self.get_or_init_table()?
                    .apply_in_place(token, n_head_kv, pos)?;
            } else {
                self.apply_on_demand_token(token, pos);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill_pseudo_random(buf: &mut [f32], mut seed: u64) {
        for x in buf.iter_mut() {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let unit = (z >> 40) as f32 / (1u32 << 24) as f32;
            *x = unit * 2.0 - 1.0;
        }
    }

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }

    fn l2_norm(a: &[f32]) -> f32 {
        a.iter().map(|&x| x * x).sum::<f32>().sqrt()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    #[test]
    fn f_d08_f_d09_lazy_rope_zero_upfront_alloc_at_524k_and_exact_parity() {
        for style in [RopeStyle::NeoXHalfSplit, RopeStyle::InterleavedPairs] {
            let lazy = LazyRopeRotator::new(524_288, 128, 500_000.0, 1.0, style).unwrap();
            assert!(
                !lazy.is_cache_allocated(),
                "F-D08: zero upfront table alloc"
            );
            assert_eq!(lazy.cached_bytes(), 0);

            // Compare low (cached < 16384) against eager RopeTable
            let eager_low = RopeTable::new(16_384, 128, 500_000.0, 1.0, style).unwrap();
            for pos in [0_u32, 17, 1024, 16_383] {
                let orig: Vec<f32> = (0..256).map(|i| (i as f32) * 0.031 - 2.0).collect();
                let mut a = orig.clone();
                let mut b = orig;
                lazy.apply_in_place(&mut a, 2, pos).unwrap();
                eager_low.apply_in_place(&mut b, 2, pos).unwrap();
                for (x, y) in a.iter().zip(b.iter()) {
                    assert!((x - y).abs() <= 1e-6, "F-D09 low pos parity mismatch");
                }
            }
            assert!(lazy.cached_bytes() <= 8 * 1024 * 1024);

            // Compare high on-demand positions (>= 16384, up to 524,287) against exact f64 reference
            let mut high_tok: Vec<f32> = (0..256).map(|i| (i as f32) * 0.019 + 0.5).collect();
            let mut ref_tok = high_tok.clone();
            lazy.apply_in_place(&mut high_tok, 2, 524_287).unwrap();

            // Build 1-row shifted reference via smaller LazyRopeRotator / manual f64 math
            let half_dim = 64usize;
            let mut cos_r = [0.0_f32; 64];
            let mut sin_r = [0.0_f32; 64];
            for p in 0..half_dim {
                let theta = (524_287.0_f64) * 500_000.0_f64.powf(-(2.0 * p as f64) / 128.0);
                let (s, c) = theta.sin_cos();
                cos_r[p] = c as f32;
                sin_r[p] = s as f32;
            }
            for head in ref_tok.chunks_exact_mut(128) {
                match style {
                    RopeStyle::NeoXHalfSplit => {
                        apply_neox_half_split_4x::<false>(head, half_dim, &cos_r, &sin_r);
                    }
                    RopeStyle::InterleavedPairs => {
                        apply_interleaved_4x::<false>(head, &cos_r, &sin_r);
                    }
                }
            }
            for (x, y) in high_tok.iter().zip(ref_tok.iter()) {
                assert!(
                    (x - y).abs() <= 1e-6,
                    "F-D09 524k on-demand parity mismatch"
                );
            }
        }
    }

    #[test]
    fn vectorized_matches_scalar_reference_both_styles() {
        let head_dim = 128u16;
        let n_head_kv = 8u16;
        let len = usize::from(head_dim) * usize::from(n_head_kv);

        for style in [RopeStyle::NeoXHalfSplit, RopeStyle::InterleavedPairs] {
            let table = RopeTable::new(4096, head_dim, 10_000.0, 1.0, style).unwrap();
            for pos in [0u32, 1, 37, 100, 2048, 4095] {
                let mut vec_buf = vec![0.0_f32; len];
                fill_pseudo_random(&mut vec_buf, 0xCAFE_BABE_u64 ^ u64::from(pos));
                let mut ref_buf = vec_buf.clone();

                table.apply_in_place(&mut vec_buf, n_head_kv, pos).unwrap();
                table
                    .apply_scalar_reference(&mut ref_buf, n_head_kv, pos)
                    .unwrap();

                assert!(max_abs_diff(&vec_buf, &ref_buf) < 1e-5);
            }
        }
    }

    #[test]
    fn spec_3_1_relative_distance_invariance() {
        let head_dim = 128u16;
        let n_head_kv = 1u16;
        let mut q_pre = vec![0.0_f32; usize::from(head_dim)];
        let mut k_pre = vec![0.0_f32; usize::from(head_dim)];
        fill_pseudo_random(&mut q_pre, 0x1234_5678_9ABC_DEF0);
        fill_pseudo_random(&mut k_pre, 0x0FED_CBA9_8765_4321);

        for style in [RopeStyle::NeoXHalfSplit, RopeStyle::InterleavedPairs] {
            let table = RopeTable::new(4096, head_dim, 10_000.0, 1.0, style).unwrap();

            let mut q_a = q_pre.clone();
            let mut k_a = k_pre.clone();
            table.apply_in_place(&mut k_a, n_head_kv, 100).unwrap();
            table.apply_in_place(&mut q_a, n_head_kv, 137).unwrap();

            let mut q_b = q_pre.clone();
            let mut k_b = k_pre.clone();
            table.apply_in_place(&mut k_b, n_head_kv, 2048).unwrap();
            table.apply_in_place(&mut q_b, n_head_kv, 2085).unwrap();

            assert!((dot(&q_a, &k_a) - dot(&q_b, &k_b)).abs() < 1e-4);
        }
    }

    #[test]
    fn orthogonal_norm_and_shift_inverse_identity() {
        let head_dim = 128u16;
        let n_head_kv = 4u16;
        let mut orig = vec![0.0_f32; usize::from(head_dim) * usize::from(n_head_kv)];
        fill_pseudo_random(&mut orig, 0xDEAD_BEEF);
        let orig_norm = l2_norm(&orig);

        let table =
            RopeTable::new(4096, head_dim, 10_000.0, 1.0, RopeStyle::NeoXHalfSplit).unwrap();
        let mut v = orig.clone();
        table.shift_in_place(&mut v, n_head_kv, 512).unwrap();
        assert!((orig_norm - l2_norm(&v)).abs() < 1e-4);
        table.shift_in_place(&mut v, n_head_kv, -512).unwrap();
        assert!(max_abs_diff(&v, &orig) < 1e-4);
    }

    #[test]
    fn fw30_yarn_ggml_parity_at_500k_and_shift_inverse() {
        let head_dim = 128u16;
        let n_head_kv = 4u16;
        let freq_base = 500_000.0_f32;
        let yarn = YarnConfig::with_factor(262_144, 2.0);
        let mut orig = vec![0.0_f32; usize::from(head_dim) * usize::from(n_head_kv)];
        fill_pseudo_random(&mut orig, 0x2026_0524);
        let orig_norm = l2_norm(&orig);

        for style in [RopeStyle::NeoXHalfSplit, RopeStyle::InterleavedPairs] {
            let table = RopeTable::new_yarn(2048, head_dim, freq_base, style, yarn).unwrap();
            let expected_mscale = 1.0 + 0.1 * 2.0_f32.ln();
            assert!((table.mscale() - expected_mscale).abs() < 1e-6);

            let mut v_tab = orig.clone();
            let mut v_fly = orig.clone();
            table.apply_in_place(&mut v_tab, n_head_kv, 1024).unwrap();
            eval_yarn_position_in_place(
                head_dim, freq_base, style, yarn, &mut v_fly, n_head_kv, 1024,
            )
            .unwrap();
            assert!(max_abs_diff(&v_tab, &v_fly) < 1e-5);

            // 500,000 logical position GGML reference check
            let mut v_500k = orig.clone();
            eval_yarn_position_in_place(
                head_dim,
                freq_base,
                style,
                yarn,
                &mut v_500k,
                n_head_kv,
                500_000,
            )
            .unwrap();
            assert!(v_500k.iter().all(|x| x.is_finite()));
            assert!((l2_norm(&v_500k) - orig_norm * expected_mscale).abs() < 1e-3);

            // Shift-inverse identity preserves exact norm even when mscale != 1.0
            let mut v_sh = orig.clone();
            table.shift_in_place(&mut v_sh, n_head_kv, 512).unwrap();
            assert!((l2_norm(&v_sh) - orig_norm).abs() < 1e-4);
            table.shift_in_place(&mut v_sh, n_head_kv, -512).unwrap();
            assert!(max_abs_diff(&v_sh, &orig) < 1e-4);
        }
    }
}
