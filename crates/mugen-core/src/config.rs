#![forbid(unsafe_code)]

//! Configuration, clock abstractions, and fail-closed parameter validation for `mugen-core`.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{MugenError, Result};
use crate::types::{ModelGeometry, QuantType, RopeStyle, ShiftPolicy, QUANT_GROUP_SIZE};

/// Abstraction over wall-clock time for deterministic testing and telemetry.
pub trait Clock {
    fn now_unix_secs(&self) -> i64;
}

/// Deterministic clock returning a caller-supplied Unix timestamp.
#[derive(Debug, Clone, Copy, Default)]
pub struct FixedClock {
    pub unix_secs: i64,
}

impl Clock for FixedClock {
    fn now_unix_secs(&self) -> i64 {
        self.unix_secs
    }
}

/// Wall-clock implementation backed by [`std::time::SystemTime`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_unix_secs(&self) -> i64 {
        match SystemTime::now().duration_since(UNIX_EPOCH) {
            Ok(duration) => i64::try_from(duration.as_secs()).unwrap_or(i64::MAX),
            Err(err) => {
                let secs = i64::try_from(err.duration().as_secs()).unwrap_or(i64::MAX);
                secs.saturating_neg()
            }
        }
    }
}

/// Behavior when an out-of-core paging invariant cannot be satisfied at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackPolicy {
    AutoDemoteModeB,
    StrictFailClosed,
}

/// Top-level configuration for a `Mugen` virtual KV paging engine instance.
#[derive(Debug, Clone, PartialEq)]
pub struct MugenConfig {
    pub w_pin: u32,
    pub w_swap: u32,
    pub w_ring: u32,
    pub sink_tokens: u32,
    pub evict_batch_pages: u32,
    pub max_warm_bytes: u64,
    pub max_host_staging_bytes: u64,
    pub shift_policy: ShiftPolicy,
    pub fallback_policy: FallbackPolicy,
    /// When `true` under `FallbackPolicy::AutoDemoteModeB`, defers the Mode A
    /// `max_host_staging_bytes >= required_shadow_ring_bytes()` check until the first
    /// `mugen_tap_pre_rope` call so 262k–524k+ Mode B direct-read windows start up
    /// without requiring multi-GiB host staging RAM (`#101`, `F-D06`, `F-D07`).
    /// Defaults to `false` to preserve `Devin D01` eager validation on `MugenConfig`.
    pub defer_shadow_staging_check: bool,
    pub geometry: ModelGeometry,
}

impl Default for MugenConfig {
    fn default() -> Self {
        Self::default_8b_8k()
    }
}

impl MugenConfig {
    #[must_use]
    pub fn default_8b_8k() -> Self {
        Self {
            w_pin: 1024,
            w_swap: 2048,
            w_ring: 5120,
            sink_tokens: 16,
            evict_batch_pages: 8,
            max_warm_bytes: 16 << 30,
            max_host_staging_bytes: 1 << 30,
            shift_policy: ShiftPolicy::ShadowPreRopeRing,
            fallback_policy: FallbackPolicy::AutoDemoteModeB,
            defer_shadow_staging_check: false,
            geometry: ModelGeometry {
                n_layer: 32,
                n_head_kv: 8,
                head_dim: 128,
                page_tokens: 64,
                quant_type: QuantType::Q4_0,
                rope_freq_base: 500_000.0,
                rope_freq_scale: 1.0,
                rope_style: RopeStyle::NeoXHalfSplit,
            },
        }
    }

    /// Recommends a power-of-two `page_tokens` in `[64, 4096]` proportional to the physical
    /// context window `total_window` (`#124`, `F-B01`, `F-B02`):
    /// `clamp_pow2(floor(W / 2048), 64, 4096)` (e.g. `8k -> 64`, `256k -> 128`, `1M -> 512`, `2M+ -> 1024..4096`).
    #[must_use]
    pub fn recommend_page_tokens_for_window(total_window: u32) -> u16 {
        let raw = total_window / 2048;
        if raw <= 64 {
            return 64;
        }
        let pow2 = 1u32 << (31 - raw.leading_zeros());
        pow2.clamp(64, 4096) as u16
    }

    #[must_use]
    pub fn total_window(&self) -> u32 {
        self.w_pin
            .saturating_add(self.w_swap)
            .saturating_add(self.w_ring)
    }

    #[must_use]
    pub fn swap_capacity_pages(&self) -> u32 {
        self.w_swap
            .checked_div(u32::from(self.geometry.page_tokens))
            .unwrap_or(0)
    }

    #[must_use]
    pub fn ring_capacity_pages(&self) -> u32 {
        self.w_ring
            .checked_div(u32::from(self.geometry.page_tokens))
            .unwrap_or(0)
    }

    /// Returns the required host-RAM bytes for the Zone 2 `K_pre` shadow ring
    /// (`0` when `shift_policy == ShiftPolicy::InPlaceInverseRope`).
    pub fn required_shadow_ring_bytes(&self) -> Result<u64> {
        match self.shift_policy {
            ShiftPolicy::ShadowPreRopeRing => self
                .geometry
                .shadow_ring_k_bytes(self.w_ring)
                .ok_or_else(|| {
                    MugenError::InvalidConfig(
                        "shadow ring K_pre byte requirement overflowed u64".into(),
                    )
                }),
            ShiftPolicy::InPlaceInverseRope => Ok(0),
        }
    }

    /// Recommends a validated 3-zone `MugenConfig` sized to fit `target_kv_vram_bytes` (`#79`).
    /// Fails closed with `MugenError::InvalidConfig` if fewer than 4 pages fit inside the budget.
    pub fn recommend_for_kv_budget_bytes(
        geometry: ModelGeometry,
        target_kv_vram_bytes: u64,
        min_pin_tokens: u32,
    ) -> Result<Self> {
        if geometry.page_tokens < 32 || !geometry.page_tokens.is_power_of_two() {
            return Err(MugenError::InvalidConfig(
                "page_tokens must be a power of two >= 32".into(),
            ));
        }
        if geometry.head_dim < 32
            || usize::from(geometry.head_dim) % QUANT_GROUP_SIZE != 0
            || geometry.head_dim % 2 != 0
        {
            return Err(MugenError::InvalidConfig(
                "head_dim must be even, >= 32, and a multiple of QUANT_GROUP_SIZE".into(),
            ));
        }
        if geometry.n_layer == 0 || geometry.n_head_kv == 0 {
            return Err(MugenError::InvalidConfig(
                "n_layer and n_head_kv must be > 0".into(),
            ));
        }

        let page_q_bytes = geometry.quantized_page_bytes() as u64;
        if page_q_bytes == 0 {
            return Err(MugenError::InvalidConfig(
                "quantized_page_bytes cannot be 0".into(),
            ));
        }
        let total_pages_u64 = target_kv_vram_bytes / page_q_bytes;
        if total_pages_u64 < 4 {
            return Err(MugenError::InvalidConfig(format!(
                "target_kv_vram_bytes ({target_kv_vram_bytes}) fits only {total_pages_u64} pages (minimum 4 pages required)"
            )));
        }
        let pt = u32::from(geometry.page_tokens);
        let max_pages_u32 = (u32::MAX / pt).saturating_sub(1);
        let total_pages = u32::try_from(total_pages_u64)
            .unwrap_or(max_pages_u32)
            .min(max_pages_u32);

        let min_pin_pages = min_pin_tokens.max(pt).div_ceil(pt);
        let max_pin_pages = total_pages.saturating_sub(2).max(1);
        let pin_pages = (total_pages / 8).max(min_pin_pages).min(max_pin_pages);
        let rem_pages = total_pages.saturating_sub(pin_pages);
        if rem_pages < 2 {
            return Err(MugenError::InvalidConfig(
                "insufficient pages left for Zone 1 swap and Zone 2 ring".into(),
            ));
        }
        let swap_pages = (rem_pages / 4).max(1).min(rem_pages - 1);
        let ring_pages = rem_pages - swap_pages;
        let evict_batch_pages = (ring_pages / 8).clamp(1, 8).min(ring_pages);
        let sink_tokens = 16u32.min(pin_pages * pt);

        let mut cfg = Self {
            w_pin: pin_pages * pt,
            w_swap: swap_pages * pt,
            w_ring: ring_pages * pt,
            sink_tokens,
            evict_batch_pages,
            max_warm_bytes: (16u64 << 30).max(geometry.aligned_page_bytes()),
            max_host_staging_bytes: 1 << 30,
            shift_policy: ShiftPolicy::ShadowPreRopeRing,
            fallback_policy: FallbackPolicy::AutoDemoteModeB,
            defer_shadow_staging_check: false,
            geometry,
        };
        let req_shadow = cfg.required_shadow_ring_bytes()?;
        cfg.max_host_staging_bytes = req_shadow.max(64 << 20);
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates all configuration invariants in a fail-closed manner.
    pub fn validate(&self) -> Result<()> {
        let g = &self.geometry;

        if g.page_tokens < 32 || !g.page_tokens.is_power_of_two() {
            return Err(MugenError::InvalidConfig(
                "page_tokens must be a power of two >= 32".into(),
            ));
        }

        if g.head_dim < 32 || usize::from(g.head_dim) % QUANT_GROUP_SIZE != 0 || g.head_dim % 2 != 0
        {
            return Err(MugenError::InvalidConfig(
                "head_dim must be even, >= 32, and a multiple of QUANT_GROUP_SIZE".into(),
            ));
        }

        if g.n_layer == 0 {
            return Err(MugenError::InvalidConfig("n_layer must be > 0".into()));
        }

        if g.n_head_kv == 0 {
            return Err(MugenError::InvalidConfig("n_head_kv must be > 0".into()));
        }

        if self.sink_tokens == 0 || self.sink_tokens > self.w_pin {
            return Err(MugenError::InvalidConfig(
                "sink_tokens must satisfy 0 < sink_tokens <= w_pin".into(),
            ));
        }

        if self.evict_batch_pages == 0 {
            return Err(MugenError::InvalidConfig(
                "evict_batch_pages must be > 0".into(),
            ));
        }

        let page_tokens = u32::from(g.page_tokens);

        if self.w_swap < page_tokens || self.w_swap % page_tokens != 0 {
            return Err(MugenError::InvalidConfig(
                "w_swap must be >= page_tokens and a multiple of page_tokens".into(),
            ));
        }

        let min_ring_tokens = page_tokens
            .checked_mul(self.evict_batch_pages)
            .ok_or_else(|| {
                MugenError::InvalidConfig("page_tokens * evict_batch_pages overflowed u32".into())
            })?;

        if self.w_ring < min_ring_tokens || self.w_ring % page_tokens != 0 {
            return Err(MugenError::InvalidConfig(
                "w_ring must be >= page_tokens * evict_batch_pages and a multiple of page_tokens"
                    .into(),
            ));
        }

        // Fail closed on u32 total window overflow (Falsification F02).
        self.w_pin
            .checked_add(self.w_swap)
            .and_then(|v| v.checked_add(self.w_ring))
            .ok_or_else(|| {
                MugenError::InvalidConfig("w_pin + w_swap + w_ring overflowed u32".into())
            })?;

        if g.rope_freq_base <= 0.0 || !g.rope_freq_base.is_finite() {
            return Err(MugenError::InvalidConfig(
                "rope_freq_base must be finite and > 0.0".into(),
            ));
        }

        if g.rope_freq_scale <= 0.0 || !g.rope_freq_scale.is_finite() {
            return Err(MugenError::InvalidConfig(
                "rope_freq_scale must be finite and > 0.0".into(),
            ));
        }

        let aligned_page_bytes = g.checked_aligned_page_bytes().ok_or_else(|| {
            MugenError::InvalidConfig(
                "page geometry overflows u64 or is not aligned to QUANT_GROUP_SIZE".into(),
            )
        })?;
        if self.max_warm_bytes < aligned_page_bytes {
            return Err(MugenError::InvalidConfig(
                "max_warm_bytes must fit at least one aligned page".into(),
            ));
        }

        // Always verify u64 shadow calculation does not overflow; enforce eager host-RAM staging
        // check unless deferred under AutoDemoteModeB for Mode B large-window startup (#101, Devin D01).
        let required_shadow_bytes = self.required_shadow_ring_bytes()?;
        if (!self.defer_shadow_staging_check
            || self.fallback_policy == FallbackPolicy::StrictFailClosed)
            && self.max_host_staging_bytes < required_shadow_bytes
        {
            return Err(MugenError::InvalidConfig(format!(
                "max_host_staging_bytes ({}) is smaller than required w_ring shadow K_pre size ({required_shadow_bytes})",
                self.max_host_staging_bytes
            )));
        }

        Ok(())
    }

    /// Unconditionally verifies that `max_host_staging_bytes` can hold the full Mode A
    /// `w_ring` Pre-RoPE shadow buffer (`#101`, `F-D07`).
    pub fn validate_mode_a_shadow_staging(&self) -> Result<()> {
        let required_shadow_bytes = self.required_shadow_ring_bytes()?;
        if self.max_host_staging_bytes < required_shadow_bytes {
            return Err(MugenError::OutOfCapacity(format!(
                "Mode A shadow ring requires {required_shadow_bytes} bytes, exceeding max_host_staging_bytes ({})",
                self.max_host_staging_bytes
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_invalid(cfg: &MugenConfig) {
        assert!(
            matches!(cfg.validate(), Err(MugenError::InvalidConfig(_))),
            "expected InvalidConfig for {cfg:?}"
        );
    }

    #[test]
    fn default_8b_8k_is_valid_and_matches_adr_0001() {
        let cfg = MugenConfig::default_8b_8k();
        assert_eq!(cfg.total_window(), 8192);
        assert_eq!(cfg.swap_capacity_pages(), 32);
        assert_eq!(cfg.ring_capacity_pages(), 80);
        // 5,120 * 32 * 8 * 128 / 32 * 18 = 94,371,840 bytes (90 MiB)
        assert_eq!(cfg.required_shadow_ring_bytes().unwrap(), 90 * 1024 * 1024);
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn shadow_ring_host_ram_exact_boundary_and_64mib_rejection() {
        let mut cfg = MugenConfig::default_8b_8k();
        let exact_shadow = cfg.required_shadow_ring_bytes().unwrap();
        assert_eq!(exact_shadow, 90 * 1024 * 1024);

        // 64 MiB must fail closed when 90 MiB is required for 5,120 tokens
        cfg.max_host_staging_bytes = 64 * 1024 * 1024;
        assert_invalid(&cfg);

        // 1 byte below required fails closed
        cfg.max_host_staging_bytes = exact_shadow - 1;
        assert_invalid(&cfg);

        // Exact required bytes succeeds
        cfg.max_host_staging_bytes = exact_shadow;
        assert!(cfg.validate().is_ok());

        // InPlaceInverseRope requires 0 shadow bytes
        cfg.shift_policy = ShiftPolicy::InPlaceInverseRope;
        cfg.max_host_staging_bytes = 0;
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn f_d06_f_d07_deferred_mode_b_524k_startup_and_lazy_mode_a_guard() {
        let mut cfg = MugenConfig::default_8b_8k();
        cfg.w_ring = 524_288; // 9.0 GiB shadow ring if Mode A were used
        cfg.max_host_staging_bytes = 1 << 30; // 1.0 GiB host staging budget

        // Default (defer_shadow_staging_check == false) preserves Devin D01 eager rejection.
        assert_invalid(&cfg);

        // Deferred AutoDemoteModeB allows 524k Mode B startup cleanly (F-D06).
        cfg.defer_shadow_staging_check = true;
        assert!(cfg.validate().is_ok());

        // Entering Mode A (tap_pre_rope) fails closed with OutOfCapacity (F-D07).
        assert!(matches!(
            cfg.validate_mode_a_shadow_staging(),
            Err(MugenError::OutOfCapacity(_))
        ));

        // StrictFailClosed rejects at startup even if defer_shadow_staging_check is true (F-D07).
        cfg.fallback_policy = FallbackPolicy::StrictFailClosed;
        assert_invalid(&cfg);
    }

    #[test]
    fn total_window_u32_overflow_rejected() {
        let mut cfg = MugenConfig::default_8b_8k();
        cfg.w_pin = u32::MAX - 100;
        assert_invalid(&cfg);
    }

    #[test]
    fn page_tokens_and_head_dim_and_rope_constraints() {
        let mut cfg = MugenConfig::default_8b_8k();
        cfg.geometry.page_tokens = 16;
        assert_invalid(&cfg);
        cfg.geometry.page_tokens = 48;
        assert_invalid(&cfg);
        cfg.geometry.page_tokens = 32;
        assert!(cfg.validate().is_ok());

        let mut cfg = MugenConfig::default_8b_8k();
        cfg.geometry.head_dim = 48;
        assert_invalid(&cfg);

        for bad in [0.0_f32, -1.0, f32::NAN, f32::INFINITY] {
            let mut cfg = MugenConfig::default_8b_8k();
            cfg.geometry.rope_freq_base = bad;
            assert_invalid(&cfg);
        }
    }

    #[test]
    fn clock_implementations() {
        let fixed = FixedClock {
            unix_secs: 1_797_761_825,
        };
        assert_eq!(fixed.now_unix_secs(), 1_797_761_825);
        assert!(SystemClock.now_unix_secs() > 0);
    }

    #[test]
    fn recommend_for_kv_budget_bytes_validates_and_scales_monotonically() {
        let geom = MugenConfig::default_8b_8k().geometry;
        assert!(MugenConfig::recommend_for_kv_budget_bytes(geom, 1024, 256).is_err());

        let c_1g = MugenConfig::recommend_for_kv_budget_bytes(geom, 1 << 30, 512).unwrap();
        let c_4g = MugenConfig::recommend_for_kv_budget_bytes(geom, 4 << 30, 512).unwrap();
        assert!(c_1g.validate().is_ok());
        assert!(c_4g.validate().is_ok());
        assert!(c_4g.total_window() > c_1g.total_window() * 2);
        assert!(c_1g.w_pin >= 512);
    }

    #[test]
    fn fb01_recommend_page_tokens_for_window_monotonic_pow2_and_divides_pow2_windows() {
        let mut prev = 0u16;
        let mut w = 512u32;
        while w <= 8_388_608 {
            let pt = MugenConfig::recommend_page_tokens_for_window(w);
            assert!((64..=4096).contains(&pt), "out of bounds for W={w}: {pt}");
            assert!(pt.is_power_of_two(), "not power of two for W={w}: {pt}");
            assert!(pt >= prev, "non-monotonic at W={w}: {pt} < {prev}");
            assert_eq!(w % u32::from(pt), 0, "W={w} not divisible by pt={pt}");
            prev = pt;
            w = w.saturating_mul(2);
        }
        // Dense monotonicity check across [512, 8_388_608]
        let mut prev_dense = 0u16;
        for step in (512u32..=8_388_608).step_by(4096) {
            let pt = MugenConfig::recommend_page_tokens_for_window(step);
            assert!((64..=4096).contains(&pt));
            assert!(pt.is_power_of_two());
            assert!(pt >= prev_dense);
            prev_dense = pt;
        }
        assert_eq!(MugenConfig::recommend_page_tokens_for_window(8_192), 64);
        assert_eq!(MugenConfig::recommend_page_tokens_for_window(131_072), 64);
        assert_eq!(MugenConfig::recommend_page_tokens_for_window(262_144), 128);
        assert_eq!(MugenConfig::recommend_page_tokens_for_window(524_288), 256);
        assert_eq!(
            MugenConfig::recommend_page_tokens_for_window(1_048_576),
            512
        );
        assert_eq!(
            MugenConfig::recommend_page_tokens_for_window(2_097_152),
            1024
        );
        assert_eq!(
            MugenConfig::recommend_page_tokens_for_window(4_194_304),
            2048
        );
        assert_eq!(
            MugenConfig::recommend_page_tokens_for_window(8_388_608),
            4096
        );
    }

    #[test]
    fn fb02_default_8b_8k_and_explicit_page_tokens_non_regression() {
        let cfg = MugenConfig::default_8b_8k();
        assert_eq!(cfg.geometry.page_tokens, 64);
        assert_eq!(cfg.w_pin, 1024);
        assert_eq!(cfg.w_swap, 2048);
        assert_eq!(cfg.w_ring, 5120);
        assert_eq!(cfg.total_window(), 8192);
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn p0_validate_rejects_overflowing_page_geometry_without_panic() {
        let mut cfg = MugenConfig::default_8b_8k();
        cfg.geometry.n_layer = u16::MAX;
        cfg.geometry.n_head_kv = u16::MAX;
        cfg.geometry.head_dim = 32_768;
        cfg.geometry.page_tokens = 32_768;
        cfg.max_warm_bytes = u64::MAX;
        cfg.max_host_staging_bytes = u64::MAX;
        assert!(cfg.validate().is_err());
    }
}
