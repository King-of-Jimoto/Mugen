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

        let aligned_page_bytes = g.aligned_page_bytes();
        if self.max_warm_bytes < aligned_page_bytes {
            return Err(MugenError::InvalidConfig(
                "max_warm_bytes must fit at least one aligned page".into(),
            ));
        }

        // Verify host RAM fits the ENTIRE w_ring shadow K_pre buffer (Devin D01).
        let required_shadow_bytes = self.required_shadow_ring_bytes()?;
        if self.max_host_staging_bytes < required_shadow_bytes {
            return Err(MugenError::InvalidConfig(format!(
                "max_host_staging_bytes ({}) is smaller than required w_ring shadow K_pre size ({required_shadow_bytes})",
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
}
