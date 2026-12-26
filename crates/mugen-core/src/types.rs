#![forbid(unsafe_code)]

//! Shared primitive types, model geometry, and constants across `mugen-core`.

pub type PageId = u64;
pub type LogicalPos = u64;
pub type PhysicalSlot = u32;
pub type TokenId = u32;

/// 8-byte file signature magic for Mugen model headers (`"MUGENKV\x01"`).
pub const MUGEN_MAGIC: [u8; 8] = *b"MUGENKV\x01";

/// Fixed group size (32 elements) for KV block quantization.
pub const QUANT_GROUP_SIZE: usize = 32;

/// Disk sector / page alignment boundary (4096 bytes).
pub const DISK_PAGE_ALIGN: u64 = 4096;

/// Supported KV cache quantization formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum QuantType {
    Fp16 = 0,
    Bf16 = 1,
    Q8_0 = 2,
    Q4_0 = 3,
}

impl QuantType {
    #[must_use]
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Fp16),
            1 => Some(Self::Bf16),
            2 => Some(Self::Q8_0),
            3 => Some(Self::Q4_0),
            _ => None,
        }
    }

    #[must_use]
    pub fn bytes_per_group32(self) -> usize {
        match self {
            Self::Fp16 | Self::Bf16 => 64,
            Self::Q8_0 => 34,
            Self::Q4_0 => 18,
        }
    }
}

impl TryFrom<u8> for QuantType {
    type Error = ();

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        Self::from_u8(value).ok_or(())
    }
}

/// Rotary Position Embedding (RoPE) dimension pairing layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeStyle {
    NeoXHalfSplit,
    InterleavedPairs,
}

/// Strategy used to update Zone 2 KV slots when older pages are evicted left.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShiftPolicy {
    ShadowPreRopeRing,
    InPlaceInverseRope,
}

/// Storage lifecycle tier of an indexed logical page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TierState {
    Resident = 0,
    WarmKv = 1,
    ColdTok = 2,
}

impl TierState {
    #[must_use]
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Resident),
            1 => Some(Self::WarmKv),
            2 => Some(Self::ColdTok),
            _ => None,
        }
    }
}

impl TryFrom<u8> for TierState {
    type Error = ();

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        Self::from_u8(value).ok_or(())
    }
}

/// Candidate item returned by built-in or external selectors for Zone 1 mounting.
#[derive(Debug, Clone, PartialEq)]
pub enum MountCandidate {
    /// Mode A: Mount pre-quantized Pre-RoPE KV page directly from `.mgpage`.
    RawPage { page_id: PageId, score: f32 },
    /// Mode B: Re-hydrate synthesized or cold token span via batched trailing Mini-Prefill.
    SynthSpan { tokens: Vec<TokenId>, score: f32 },
}

/// Model KV cache tensor geometry and RoPE parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelGeometry {
    pub n_layer: u16,
    pub n_head_kv: u16,
    pub head_dim: u16,
    pub page_tokens: u16,
    pub quant_type: QuantType,
    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
    pub rope_style: RopeStyle,
}

impl ModelGeometry {
    #[must_use]
    pub fn elements_per_token_per_tensor(&self) -> usize {
        usize::from(self.n_head_kv) * usize::from(self.head_dim)
    }

    #[must_use]
    pub fn total_elements_per_page(&self) -> usize {
        usize::from(self.n_layer)
            * 2
            * usize::from(self.page_tokens)
            * self.elements_per_token_per_tensor()
    }

    #[must_use]
    pub fn quantized_page_bytes(&self) -> usize {
        let groups = self.total_elements_per_page() / QUANT_GROUP_SIZE;
        groups * self.quant_type.bytes_per_group32()
    }

    #[must_use]
    pub fn checked_total_elements_per_page(&self) -> Option<u64> {
        u64::from(self.n_layer)
            .checked_mul(2)?
            .checked_mul(u64::from(self.page_tokens))?
            .checked_mul(u64::from(self.n_head_kv))?
            .checked_mul(u64::from(self.head_dim))
    }

    #[must_use]
    pub fn checked_quantized_page_bytes(&self) -> Option<u64> {
        let total_elems = self.checked_total_elements_per_page()?;
        let group = QUANT_GROUP_SIZE as u64;
        if total_elems % group != 0 {
            return None;
        }
        (total_elems / group).checked_mul(self.quant_type.bytes_per_group32() as u64)
    }

    #[must_use]
    pub fn checked_aligned_page_bytes(&self) -> Option<u64> {
        let raw = self.checked_quantized_page_bytes()?;
        let rem = raw % DISK_PAGE_ALIGN;
        if rem == 0 {
            Some(raw.max(DISK_PAGE_ALIGN))
        } else {
            raw.checked_add(DISK_PAGE_ALIGN - rem)
        }
    }

    #[must_use]
    pub fn aligned_page_bytes(&self) -> u64 {
        let raw = self.quantized_page_bytes() as u64;
        let rem = raw % DISK_PAGE_ALIGN;
        if rem == 0 {
            raw.max(DISK_PAGE_ALIGN)
        } else {
            raw + (DISK_PAGE_ALIGN - rem)
        }
    }

    /// Computes exact host-RAM bytes required to hold unrotated `K_pre` keys
    /// across all `w_ring` tokens in Zone 2 using the configured quantization format.
    ///
    /// Returns `None` on arithmetic overflow or non-group-aligned dimensions.
    #[must_use]
    pub fn shadow_ring_k_bytes(&self, w_ring: u32) -> Option<u64> {
        let elems_per_tok_k = u64::from(self.n_layer)
            .checked_mul(u64::from(self.n_head_kv))?
            .checked_mul(u64::from(self.head_dim))?;
        let total_k_elems = u64::from(w_ring).checked_mul(elems_per_tok_k)?;
        let group = QUANT_GROUP_SIZE as u64;
        if total_k_elems % group != 0 {
            return None;
        }
        let groups = total_k_elems / group;
        groups.checked_mul(self.quant_type.bytes_per_group32() as u64)
    }
}
