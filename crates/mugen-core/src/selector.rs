#![forbid(unsafe_code)]

//! Phase 3-1 & Phase 7: Zero-dependency built-in page selector with 32 KiB online BM25/IDF,
//! UTF-8 3-gram & normalized numeric subword shingles, Top-M salient query normalization,
//! weighted MinHash, deterministic micro-anchors, and optional 128-bit Key SimHash fusion.

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

use crate::hierarchical::{
    macro_bloom_positions, MacroBlockDescriptor, SalientAnchorPostings,
    HIERARCHICAL_THRESHOLD_PAGES, MACRO_BLOCK_PAGES, SALIENT_ANCHORS_PER_PAGE,
    STAGE1_TOP_MACRO_BLOCKS,
};
use crate::types::{MountCandidate, PageId, TierState, TokenId};

pub const MINHASH_SKETCHES: usize = 4;
pub const DF_BUCKETS: usize = 16_384;
pub const CM_256K_WIDTH: usize = 262_144;
pub const CM_512K_WIDTH: usize = 524_288;
pub const AUTO_DF_UPGRADE_PAGE_THRESHOLD: usize = 8_192;
pub const AUTO_DF_WINDOW_THRESHOLD: u32 = 65_536;

const DF_CM_SEED_0: u64 = 0xD1B5_4A32_D192_ED03;
const DF_CM_SEED_1: u64 = 0x94D0_49BB_1331_11EB;

const MINHASH_SEEDS: [u64; MINHASH_SKETCHES] = [
    0x9E37_79B9_7F4A_7C15,
    0xBF58_476D_1CE4_E5B9,
    0x94D0_49BB_1331_11EB,
    0xD6E8_FEB8_6659_FD93,
];

const BLOOM_SEED_A: u64 = 0x517C_C1B7_2722_0A95;
const BLOOM_SEED_B: u64 = 0x2545_F491_4F6C_DD1D;
const BIGRAM_MIX_SEED: u64 = 0xA076_1D64_78BD_642F;
const SUBWORD_SEED: u64 = 0xE703_7ED1_A0B4_28DB;
const NUMERIC_NORM_SEED: u64 = 0x8EBC_6AF0_9C88_C6E3;

const NUMERIC_ANCHOR_BOOST: f32 = 2.0;
const KEY_SIM_BYPASS_THRESHOLD: f32 = 0.25;
const EXACT_NUMERIC_BONUS: f32 = 0.15;

pub trait PageSelector {
    fn on_page_evicted(
        &mut self,
        page_id: PageId,
        tokens: &[TokenId],
        attention_score: f32,
        tier: TierState,
        unix_ts: i64,
    );

    fn update_tier(&mut self, page_id: PageId, new_tier: TierState);

    fn select(
        &self,
        query_tokens: &[TokenId],
        max_results: usize,
        now_unix_ts: i64,
    ) -> Vec<MountCandidate>;
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct PageDescriptor {
    pub minhash: [u64; MINHASH_SKETCHES],
    pub bloom64: u64,
    pub unix_ts: i64,
    pub attention_score: f32,
    pub tier: TierState,
}

/// Compact resident per-page SoA footprint in on-disk-backed mode (`#136`, `F-B16`):
/// `PageDescriptor` (56 B) + `KeySketch` (16 B) + `wal_offset` (8 B) + `wal_frame_len` (4 B) = `84 B` (`<= 96 B`).
/// Excludes the also-resident `WideBloom` (256 B), page index and anchor postings, so it is not the total RAM per page.
pub const RESIDENT_SOA_BYTES_PER_PAGE: usize = std::mem::size_of::<PageDescriptor>()
    + std::mem::size_of::<[u64; 2]>()
    + std::mem::size_of::<u64>()
    + std::mem::size_of::<u32>();

#[derive(Clone, Debug)]
pub struct SelectorConfig {
    pub bloom_weight: f32,
    pub minhash_weight: f32,
    pub attention_weight: f32,
    pub recency_weight: f32,
    pub recency_half_life_secs: f64,
    pub attention_scale: f32,
    pub min_bloom_overlap: f32,
    pub min_score: f32,
    pub emit_synth_for_cold: bool,
    pub collapse_adjacent_duplicates: bool,
    pub stop_tokens: HashSet<TokenId>,
    pub idf_gamma: f32,
    pub key_sketch_weight: f32,
    pub salient_query_cap: usize,
    pub micro_anchor_tokens: usize,
    pub df_profile: DfProfile,
}

/// Online Document Frequency table profile (`#128`, `#130`, `F-B06`..`F-B10`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DfProfile {
    /// 32 KiB `[u16; 16_384]` compact table for lightweight 8k sessions.
    Compact16K,
    /// Starts lightweight (`Compact16K`) and upgrades to `CountMin256K` when physical window
    /// `W >= 65,536` or evicted page count reaches `AUTO_DF_UPGRADE_PAGE_THRESHOLD`.
    Auto,
    /// 2 MiB (`2 x 262,144 x u32`) 2-row Count-Min Sketch (zero saturation up to `u32::MAX` pages).
    CountMin256K,
    /// 4 MiB (`2 x 524,288 x u32`) 2-row Count-Min Sketch for billion-token high-cardinality corpora.
    CountMin512K,
}

impl SelectorConfig {
    /// Returns a default `SelectorConfig` whose `df_profile` automatically selects `CountMin256K`
    /// for physical windows `>= 65,536` tokens (`#130`).
    #[must_use]
    pub fn for_physical_window(total_window: u32) -> Self {
        let mut cfg = Self::default();
        if total_window >= AUTO_DF_WINDOW_THRESHOLD {
            cfg.df_profile = DfProfile::CountMin256K;
        }
        cfg
    }
}

impl Default for SelectorConfig {
    fn default() -> Self {
        Self {
            bloom_weight: 0.35,
            minhash_weight: 0.45,
            attention_weight: 0.12,
            recency_weight: 0.08,
            recency_half_life_secs: 3600.0,
            attention_scale: 10.0,
            min_bloom_overlap: 0.0,
            min_score: 0.0,
            emit_synth_for_cold: true,
            collapse_adjacent_duplicates: true,
            stop_tokens: HashSet::new(),
            idf_gamma: 1.0,
            key_sketch_weight: 0.35,
            salient_query_cap: 16,
            micro_anchor_tokens: 12,
            df_profile: DfProfile::Auto,
        }
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

struct FxState(u64);

impl FxState {
    #[inline]
    fn write_word(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517C_C1B7_2722_0A95);
    }
}

impl Hasher for FxState {
    #[inline]
    fn finish(&self) -> u64 {
        splitmix64(self.0)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut i = 0;
        while i + 8 <= bytes.len() {
            let chunk = u64::from_le_bytes([
                bytes[i],
                bytes[i + 1],
                bytes[i + 2],
                bytes[i + 3],
                bytes[i + 4],
                bytes[i + 5],
                bytes[i + 6],
                bytes[i + 7],
            ]);
            self.write_word(chunk);
            i += 8;
        }
        if i < bytes.len() {
            let mut tail = 0u64;
            for (shift, &b) in bytes[i..].iter().enumerate() {
                tail |= u64::from(b) << (shift * 8);
            }
            self.write_word(tail);
        }
    }
}

#[inline]
fn hash_token(token: TokenId) -> u64 {
    let mut state = FxState(BLOOM_SEED_A);
    token.hash(&mut state);
    state.finish()
}

#[inline]
fn hash_bytes_seeded(seed: u64, bytes: &[u8]) -> u64 {
    let mut state = FxState(seed);
    state.write(bytes);
    state.finish()
}

#[inline]
fn mix_bigram(prev_hash: u64, curr_hash: u64) -> u64 {
    splitmix64(prev_hash.rotate_left(17) ^ curr_hash ^ BIGRAM_MIX_SEED)
}

#[inline]
fn hash_char_trigram(c0: char, c1: char, c2: char) -> u64 {
    let mut h = SUBWORD_SEED;
    h = splitmix64(h ^ u64::from(u32::from(c0)));
    h = splitmix64(h ^ u64::from(u32::from(c1)));
    splitmix64(h ^ u64::from(u32::from(c2)))
}

#[inline]
fn bucket_of_hash(shingle_hash: u64) -> usize {
    (shingle_hash as usize) & (DF_BUCKETS - 1)
}

// Two bits per token and bigram saturate the 64-bit descriptor on
// large pages. Keep a wider filter in the in-memory index for those pages.
type WideBloom = [u64; 32];

#[inline]
fn insert_bloom(bloom: &mut WideBloom, shingle_hash: u64) {
    for seed in [BLOOM_SEED_A, BLOOM_SEED_B] {
        let hash = splitmix64(shingle_hash ^ seed) as usize;
        bloom[(hash >> 6) % bloom.len()] |= 1u64 << (hash & 63);
    }
}

#[inline]
fn bloom64_bits(shingle_hash: u64) -> u64 {
    let mut bits = 0u64;
    for seed in [BLOOM_SEED_A, BLOOM_SEED_B] {
        let hash = splitmix64(shingle_hash ^ seed);
        bits |= 1u64 << (hash & 63);
    }
    bits
}

#[inline]
fn update_minhash_weighted(sketches: &mut [u64; MINHASH_SKETCHES], shingle_hash: u64, weight: f32) {
    let inv_w = 1.0_f32 / weight.max(0.05);
    for (slot, &seed) in sketches.iter_mut().zip(MINHASH_SEEDS.iter()) {
        let permuted = splitmix64(shingle_hash ^ seed);
        let u = ((permuted >> 40) as f32 + 0.5) * (1.0_f32 / ((1u32 << 24) as f32));
        let exp_score = -u.ln() * inv_w;
        let quantized = (f64::from(exp_score) * 1e12).min(u64::MAX as f64) as u64;
        if quantized < *slot {
            *slot = quantized;
        }
    }
}

#[must_use]
pub fn minhash64(tokens: &[TokenId]) -> u64 {
    let mut min_val = u64::MAX;
    let mut prev_hash: Option<u64> = None;
    for &tok in tokens {
        let h = hash_token(tok);
        let p = splitmix64(h ^ MINHASH_SEEDS[0]);
        if p < min_val {
            min_val = p;
        }
        if let Some(ph) = prev_hash {
            let bg = mix_bigram(ph, h);
            let pb = splitmix64(bg ^ MINHASH_SEEDS[0]);
            if pb < min_val {
                min_val = pb;
            }
        }
        prev_hash = Some(h);
    }
    min_val
}

#[derive(Clone, Copy, Debug)]
struct ExtractedFeature {
    hash: u64,
    weight_mult: f32,
    is_numeric: bool,
}

fn extract_numeric_features(text: &str, out: &mut Vec<ExtractedFeature>) {
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    let mut digits = Vec::new();
    while i < chars.len() {
        if chars[i].is_ascii_digit() {
            digits.clear();
            digits.push(chars[i] as u8);
            i += 1;
            while i < chars.len() {
                if chars[i].is_ascii_digit() {
                    digits.push(chars[i] as u8);
                    i += 1;
                } else if (chars[i] == ',' || chars[i] == '_')
                    && i + 1 < chars.len()
                    && chars[i + 1].is_ascii_digit()
                {
                    i += 1;
                } else {
                    break;
                }
            }
            if digits.len() >= 2 {
                let h = hash_bytes_seeded(NUMERIC_NORM_SEED, &digits);
                out.push(ExtractedFeature {
                    hash: h,
                    weight_mult: NUMERIC_ANCHOR_BOOST,
                    is_numeric: true,
                });
            }
        } else {
            i += 1;
        }
    }
}

fn extract_utf8_trigrams(text: &str, out: &mut Vec<ExtractedFeature>) {
    let lowered: Vec<char> = text.chars().flat_map(char::to_lowercase).collect();
    if lowered.len() < 3 {
        return;
    }
    for win in lowered.windows(3) {
        if win[0].is_whitespace() && win[1].is_whitespace() && win[2].is_whitespace() {
            continue;
        }
        let h = hash_char_trigram(win[0], win[1], win[2]);
        out.push(ExtractedFeature {
            hash: h,
            weight_mult: 0.75,
            is_numeric: false,
        });
    }
}

fn extract_all_features(
    tokens: &[TokenId],
    utf8_text: Option<&str>,
    stop_tokens: &HashSet<TokenId>,
    collapse_adjacent_duplicates: bool,
) -> Vec<ExtractedFeature> {
    let mut out = Vec::with_capacity(tokens.len().saturating_mul(2));
    let mut prev_tok: Option<TokenId> = None;
    let mut prev_hash: Option<u64> = None;

    for &tok in tokens {
        if stop_tokens.contains(&tok) {
            continue;
        }
        if collapse_adjacent_duplicates && prev_tok == Some(tok) {
            continue;
        }
        let h = hash_token(tok);
        out.push(ExtractedFeature {
            hash: h,
            weight_mult: 1.0,
            is_numeric: false,
        });
        if let Some(ph) = prev_hash {
            let bg = mix_bigram(ph, h);
            out.push(ExtractedFeature {
                hash: bg,
                weight_mult: 1.15,
                is_numeric: false,
            });
        }
        prev_tok = Some(tok);
        prev_hash = Some(h);
    }

    if let Some(text) = utf8_text {
        if !text.is_empty() {
            extract_numeric_features(text, &mut out);
            extract_utf8_trigrams(text, &mut out);
        }
    }
    out
}

#[inline]
fn bounded_attention_prior(attention_score: f32, scale: f32) -> f32 {
    if !attention_score.is_finite() || attention_score <= 0.0 {
        return 0.0;
    }
    if !scale.is_finite() || scale <= 0.0 {
        return 1.0;
    }
    attention_score / (attention_score + scale)
}

#[inline]
fn recency_decay(entry_ts: i64, now_ts: i64, half_life_secs: f64) -> f32 {
    if !half_life_secs.is_finite() || half_life_secs <= 0.0 {
        return 1.0;
    }
    let age_secs = now_ts.saturating_sub(entry_ts).max(0) as f64;
    (-age_secs * std::f64::consts::LN_2 / half_life_secs).exp() as f32
}

#[inline]
fn cm_bucket(shingle_hash: u64, seed: u64, width: usize) -> usize {
    (splitmix64(shingle_hash ^ seed) as usize) & (width - 1)
}

/// Online Document Frequency table supporting compact `u16` 16K mode and non-saturating
/// `u32` 2-row Count-Min Sketch (`#128`, `F-B06`..`F-B09`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DfTable {
    Compact16K(Box<[u16; DF_BUCKETS]>),
    CountMin256K {
        row0: Box<[u32; CM_256K_WIDTH]>,
        row1: Box<[u32; CM_256K_WIDTH]>,
    },
    CountMin512K {
        row0: Box<[u32; CM_512K_WIDTH]>,
        row1: Box<[u32; CM_512K_WIDTH]>,
    },
}

impl DfTable {
    #[must_use]
    pub fn from_profile(profile: DfProfile) -> Self {
        match profile {
            DfProfile::Compact16K | DfProfile::Auto => Self::Compact16K(
                vec![0u16; DF_BUCKETS]
                    .into_boxed_slice()
                    .try_into()
                    .expect("DF_BUCKETS exact size"),
            ),
            DfProfile::CountMin256K => Self::CountMin256K {
                row0: vec![0u32; CM_256K_WIDTH]
                    .into_boxed_slice()
                    .try_into()
                    .expect("CM_256K_WIDTH exact size"),
                row1: vec![0u32; CM_256K_WIDTH]
                    .into_boxed_slice()
                    .try_into()
                    .expect("CM_256K_WIDTH exact size"),
            },
            DfProfile::CountMin512K => Self::CountMin512K {
                row0: vec![0u32; CM_512K_WIDTH]
                    .into_boxed_slice()
                    .try_into()
                    .expect("CM_512K_WIDTH exact size"),
                row1: vec![0u32; CM_512K_WIDTH]
                    .into_boxed_slice()
                    .try_into()
                    .expect("CM_512K_WIDTH exact size"),
            },
        }
    }

    #[must_use]
    pub fn profile(&self) -> DfProfile {
        match self {
            Self::Compact16K(_) => DfProfile::Compact16K,
            Self::CountMin256K { .. } => DfProfile::CountMin256K,
            Self::CountMin512K { .. } => DfProfile::CountMin512K,
        }
    }

    #[inline]
    #[must_use]
    pub fn estimate(&self, shingle_hash: u64) -> u32 {
        match self {
            Self::Compact16K(tbl) => u32::from(tbl[bucket_of_hash(shingle_hash)]),
            Self::CountMin256K { row0, row1 } => {
                let i0 = cm_bucket(shingle_hash, DF_CM_SEED_0, CM_256K_WIDTH);
                let i1 = cm_bucket(shingle_hash, DF_CM_SEED_1, CM_256K_WIDTH);
                row0[i0].min(row1[i1])
            }
            Self::CountMin512K { row0, row1 } => {
                let i0 = cm_bucket(shingle_hash, DF_CM_SEED_0, CM_512K_WIDTH);
                let i1 = cm_bucket(shingle_hash, DF_CM_SEED_1, CM_512K_WIDTH);
                row0[i0].min(row1[i1])
            }
        }
    }

    /// Increments per-row DF counters for all unique hashes in a single page.
    pub fn add_page_hashes(&mut self, unique_hashes: &[u64]) {
        match self {
            Self::Compact16K(tbl) => {
                let mut buckets: Vec<usize> =
                    unique_hashes.iter().map(|&h| bucket_of_hash(h)).collect();
                buckets.sort_unstable();
                buckets.dedup();
                for b in buckets {
                    tbl[b] = tbl[b].saturating_add(1);
                }
            }
            Self::CountMin256K { row0, row1 } => {
                Self::update_cm_rows(
                    &mut row0[..],
                    &mut row1[..],
                    CM_256K_WIDTH,
                    unique_hashes,
                    true,
                );
            }
            Self::CountMin512K { row0, row1 } => {
                Self::update_cm_rows(
                    &mut row0[..],
                    &mut row1[..],
                    CM_512K_WIDTH,
                    unique_hashes,
                    true,
                );
            }
        }
    }

    /// Decrements per-row DF counters when re-evicting an existing `PageId` (`F-W02`, `F-B07`).
    pub fn remove_page_hashes(&mut self, unique_hashes: &[u64]) {
        match self {
            Self::Compact16K(tbl) => {
                let mut buckets: Vec<usize> =
                    unique_hashes.iter().map(|&h| bucket_of_hash(h)).collect();
                buckets.sort_unstable();
                buckets.dedup();
                for b in buckets {
                    tbl[b] = tbl[b].saturating_sub(1);
                }
            }
            Self::CountMin256K { row0, row1 } => {
                Self::update_cm_rows(
                    &mut row0[..],
                    &mut row1[..],
                    CM_256K_WIDTH,
                    unique_hashes,
                    false,
                );
            }
            Self::CountMin512K { row0, row1 } => {
                Self::update_cm_rows(
                    &mut row0[..],
                    &mut row1[..],
                    CM_512K_WIDTH,
                    unique_hashes,
                    false,
                );
            }
        }
    }

    fn update_cm_rows(
        row0: &mut [u32],
        row1: &mut [u32],
        width: usize,
        unique_hashes: &[u64],
        increment: bool,
    ) {
        let mut b0: Vec<usize> = unique_hashes
            .iter()
            .map(|&h| cm_bucket(h, DF_CM_SEED_0, width))
            .collect();
        b0.sort_unstable();
        b0.dedup();
        let mut b1: Vec<usize> = unique_hashes
            .iter()
            .map(|&h| cm_bucket(h, DF_CM_SEED_1, width))
            .collect();
        b1.sort_unstable();
        b1.dedup();
        if increment {
            for i in b0 {
                row0[i] = row0[i].saturating_add(1);
            }
            for i in b1 {
                row1[i] = row1[i].saturating_add(1);
            }
        } else {
            for i in b0 {
                row0[i] = row0[i].saturating_sub(1);
            }
            for i in b1 {
                row1[i] = row1[i].saturating_sub(1);
            }
        }
    }
}

/// Computes a finite, non-negative BM25/IDF weight in `f64` for arbitrary `raw_df` and `n_docs`
/// up to `u32::MAX` / `u64::MAX` (`F-B09`).
#[inline]
#[must_use]
pub fn idf_weight_from_df_and_n(raw_df: u32, n_docs: u64, idf_gamma: f32) -> f32 {
    if n_docs < 4 {
        return 1.0;
    }
    let n = n_docs as f64;
    let df = f64::from(raw_df).min(n);
    let idf = (1.0_f64 + ((n - df).max(0.0) + 0.5) / (df + 0.5)).ln();
    let clamped = if idf.is_finite() { idf.max(0.05) } else { 0.05 };
    let gamma = if idf_gamma.is_finite() {
        f64::from(idf_gamma)
    } else {
        1.0
    };
    let out = if (gamma - 1.0).abs() <= 1e-6 {
        clamped
    } else {
        clamped.powf(gamma)
    };
    if out.is_finite() && out >= 0.0 {
        out as f32
    } else {
        0.05
    }
}

#[derive(Clone, Debug)]
struct PageAux {
    features: Box<[(u64, f32)]>,
    numeric_hashes: Box<[u64]>,
    tokens: Box<[TokenId]>,
    cold_tokens: Option<Box<[TokenId]>>,
}

#[derive(Clone, Debug)]
pub struct BuiltinMinHashSelector {
    config: SelectorConfig,
    descriptors: Vec<PageDescriptor>,
    wides: Vec<WideBloom>,
    key_sketches: Vec<[u64; 2]>,
    has_any_key_sketch: bool,
    aux: Vec<PageAux>,
    page_ids: Vec<PageId>,
    index: HashMap<PageId, usize>,
    orphan_cold_tokens: HashMap<PageId, Vec<TokenId>>,
    orphan_key_sketches: HashMap<PageId, [u64; 2]>,
    df_table: DfTable,
    macro_blocks: Vec<MacroBlockDescriptor>,
    anchor_postings: SalientAnchorPostings,
    hierarchical_threshold: usize,
    wal_offsets: Vec<u64>,
    wal_frame_lens: Vec<u32>,
    on_disk_backed: bool,
}

/// Snapshot of all durable `BuiltinMinHashSelector` state for `selector.mgidx` checkpoints (`#140`).
#[derive(Clone, Debug)]
pub struct SelectorCheckpointSnapshot {
    pub descriptors: Vec<PageDescriptor>,
    pub wides: Vec<[u64; 32]>,
    pub key_sketches: Vec<[u64; 2]>,
    pub has_any_key_sketch: bool,
    pub page_ids: Vec<PageId>,
    pub df_table: DfTable,
    pub macro_blocks: Vec<MacroBlockDescriptor>,
    pub anchor_postings: SalientAnchorPostings,
    pub hierarchical_threshold: usize,
    pub wal_offsets: Vec<u64>,
    pub wal_frame_lens: Vec<u32>,
    pub on_disk_backed: bool,
}

impl Default for BuiltinMinHashSelector {
    fn default() -> Self {
        Self::with_config(SelectorConfig::default())
    }
}

impl BuiltinMinHashSelector {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_config(config: SelectorConfig) -> Self {
        let df_table = DfTable::from_profile(config.df_profile);
        Self {
            config,
            descriptors: Vec::new(),
            wides: Vec::new(),
            key_sketches: Vec::new(),
            has_any_key_sketch: false,
            aux: Vec::new(),
            page_ids: Vec::new(),
            index: HashMap::new(),
            orphan_cold_tokens: HashMap::new(),
            orphan_key_sketches: HashMap::new(),
            df_table,
            macro_blocks: Vec::new(),
            anchor_postings: SalientAnchorPostings::new(),
            hierarchical_threshold: HIERARCHICAL_THRESHOLD_PAGES,
            wal_offsets: Vec::new(),
            wal_frame_lens: Vec::new(),
            on_disk_backed: false,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.descriptors.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.descriptors.is_empty()
    }

    /// Exports the compact durable selector state for `selector.mgidx` serialization (`#140`).
    #[must_use]
    pub fn export_checkpoint_snapshot(&self) -> SelectorCheckpointSnapshot {
        SelectorCheckpointSnapshot {
            descriptors: self.descriptors.clone(),
            wides: self.wides.clone(),
            key_sketches: self.key_sketches.clone(),
            has_any_key_sketch: self.has_any_key_sketch,
            page_ids: self.page_ids.clone(),
            df_table: self.df_table.clone(),
            macro_blocks: self.macro_blocks.clone(),
            anchor_postings: self.anchor_postings.clone(),
            hierarchical_threshold: self.hierarchical_threshold,
            wal_offsets: self.wal_offsets.clone(),
            wal_frame_lens: self.wal_frame_lens.clone(),
            on_disk_backed: self.on_disk_backed,
        }
    }

    /// Reconstructs a `BuiltinMinHashSelector` directly from a verified `SelectorCheckpointSnapshot`.
    pub fn from_checkpoint_snapshot(
        config: SelectorConfig,
        snap: SelectorCheckpointSnapshot,
    ) -> crate::error::Result<Self> {
        let n = snap.page_ids.len();
        if n != snap.descriptors.len()
            || n != snap.wides.len()
            || n != snap.key_sketches.len()
            || n != snap.wal_offsets.len()
            || n != snap.wal_frame_lens.len()
        {
            return Err(crate::error::MugenError::CorruptRecord(
                "selector checkpoint SoA length mismatch".into(),
            ));
        }
        let mut index = HashMap::with_capacity(n);
        for (i, &pid) in snap.page_ids.iter().enumerate() {
            if index.insert(pid, i).is_some() {
                return Err(crate::error::MugenError::CorruptRecord(format!(
                    "duplicate page_id {pid} in selector checkpoint"
                )));
            }
        }
        let aux = vec![
            PageAux {
                features: Box::new([]),
                numeric_hashes: Box::new([]),
                tokens: Box::new([]),
                cold_tokens: None,
            };
            n
        ];
        Ok(Self {
            config,
            descriptors: snap.descriptors,
            wides: snap.wides,
            key_sketches: snap.key_sketches,
            has_any_key_sketch: snap.has_any_key_sketch,
            aux,
            page_ids: snap.page_ids,
            index,
            orphan_cold_tokens: HashMap::new(),
            orphan_key_sketches: HashMap::new(),
            df_table: snap.df_table,
            macro_blocks: snap.macro_blocks,
            anchor_postings: snap.anchor_postings,
            hierarchical_threshold: snap.hierarchical_threshold,
            wal_offsets: snap.wal_offsets,
            wal_frame_lens: snap.wal_frame_lens,
            on_disk_backed: snap.on_disk_backed,
        })
    }

    pub fn attach_cold_tokens(&mut self, page_id: PageId, tokens: Vec<TokenId>) {
        if self.on_disk_backed {
            return;
        }
        if let Some(&idx) = self.index.get(&page_id) {
            self.aux[idx].cold_tokens = Some(tokens.into_boxed_slice());
        } else {
            self.orphan_cold_tokens.insert(page_id, tokens);
        }
    }

    pub fn attach_key_sketch(&mut self, page_id: PageId, sketch: [u64; 2]) {
        if sketch != [0, 0] {
            self.has_any_key_sketch = true;
        }
        if let Some(&idx) = self.index.get(&page_id) {
            self.key_sketches[idx] = sketch;
            let mb_id = idx / MACRO_BLOCK_PAGES;
            if let Some(mb) = self.macro_blocks.get_mut(mb_id) {
                mb.absorb_key_sketch(sketch);
            }
            self.orphan_key_sketches.remove(&page_id);
        } else if sketch == [0, 0] {
            self.orphan_key_sketches.remove(&page_id);
        } else {
            self.orphan_key_sketches.insert(page_id, sketch);
        }
    }

    #[must_use]
    pub fn get_key_sketch(&self, page_id: PageId) -> Option<[u64; 2]> {
        if let Some(&idx) = self.index.get(&page_id) {
            let sk = self.key_sketches[idx];
            if sk == [0, 0] {
                None
            } else {
                Some(sk)
            }
        } else {
            self.orphan_key_sketches.get(&page_id).copied()
        }
    }

    #[inline]
    fn idf_weight_of_hash_with_n(&self, shingle_hash: u64, n_docs: usize) -> f32 {
        let raw_df = self.df_table.estimate(shingle_hash);
        idf_weight_from_df_and_n(raw_df, n_docs as u64, self.config.idf_gamma)
    }

    #[inline]
    fn query_idf_weight_of_hash_with_n(&self, shingle_hash: u64, n_docs: usize) -> f32 {
        if n_docs < 4 {
            return 1.0;
        }
        let raw_df = self.df_table.estimate(shingle_hash);
        if raw_df == 0 {
            // Features absent from 100% of evicted pages cannot match any historical page;
            // keep a minimal floor so unseen <think> tokens never crowd out df>=1 needles.
            return 0.05;
        }
        idf_weight_from_df_and_n(raw_df, n_docs as u64, self.config.idf_gamma)
    }

    #[must_use]
    pub fn df_estimate_of_hash(&self, shingle_hash: u64) -> u32 {
        self.df_table.estimate(shingle_hash)
    }

    #[must_use]
    pub fn df_estimate_of_token(&self, token: TokenId) -> u32 {
        self.df_table.estimate(hash_token(token))
    }

    #[must_use]
    pub fn df_profile_active(&self) -> DfProfile {
        self.df_table.profile()
    }

    #[must_use]
    pub fn df_table(&self) -> &DfTable {
        &self.df_table
    }

    #[must_use]
    pub fn macro_blocks(&self) -> &[MacroBlockDescriptor] {
        &self.macro_blocks
    }

    #[must_use]
    pub fn anchor_postings(&self) -> &SalientAnchorPostings {
        &self.anchor_postings
    }

    pub fn set_hierarchical_threshold(&mut self, threshold_pages: usize) {
        self.hierarchical_threshold = threshold_pages.max(1);
    }

    /// Enables or disables SSD-backed low-RAM mode (`#136`, `F-B16`, `F-B17`).
    /// When enabled, evicted pages do not retain `PageAux.features`, `PageAux.tokens`, or
    /// `PageAux.cold_tokens` in host RAM; exact rescoring & micro-anchors fetch from `tokens.mgtok`.
    pub fn set_on_disk_backed(&mut self, enabled: bool) {
        let was_on_disk = self.on_disk_backed;
        self.on_disk_backed = enabled;
        if enabled {
            // Promote `DfProfile::Auto` to `CountMin256K` only when we can rebuild DF counts
            // losslessly (either empty selector or populated `aux.features`). When restoring from
            // a checkpoint (`aux.features` already stripped while `descriptors` is non-empty),
            // preserve the restored `Compact16K` table instead of wiping it to all zeros (#159).
            let has_restored_without_aux =
                !self.descriptors.is_empty() && self.aux.iter().all(|a| a.features.is_empty());
            if !was_on_disk
                && !has_restored_without_aux
                && self.config.df_profile == DfProfile::Auto
                && matches!(self.df_table, DfTable::Compact16K(_))
            {
                let mut upgraded = DfTable::from_profile(DfProfile::CountMin256K);
                for aux in &self.aux {
                    if !aux.features.is_empty() {
                        let hashes: Vec<u64> = aux.features.iter().map(|&(h, _)| h).collect();
                        upgraded.add_page_hashes(&hashes);
                    }
                }
                self.df_table = upgraded;
            }
            for aux in &mut self.aux {
                aux.features = Box::default();
                aux.tokens = Box::default();
                aux.cold_tokens = None;
            }
        }
    }

    #[must_use]
    pub fn is_on_disk_backed(&self) -> bool {
        self.on_disk_backed
    }

    pub fn set_wal_location(&mut self, page_id: PageId, offset: u64, frame_len: u32) {
        if let Some(&idx) = self.index.get(&page_id) {
            self.wal_offsets[idx] = offset;
            self.wal_frame_lens[idx] = frame_len;
        }
    }

    #[must_use]
    pub fn get_wal_location(&self, page_id: PageId) -> Option<(u64, u32)> {
        let &idx = self.index.get(&page_id)?;
        let flen = self.wal_frame_lens[idx];
        if flen == 0 {
            None
        } else {
            Some((self.wal_offsets[idx], flen))
        }
    }

    /// Counts pages currently holding non-empty raw token or feature buffers in RAM (`F-B17`).
    #[must_use]
    pub fn retained_aux_payload_pages(&self) -> usize {
        self.aux
            .iter()
            .filter(|a| !a.features.is_empty() || !a.tokens.is_empty() || a.cold_tokens.is_some())
            .count()
    }

    #[must_use]
    pub fn extract_micro_anchor_from_tokens(
        &self,
        tokens: &[TokenId],
        max_tokens: usize,
    ) -> Option<Vec<TokenId>> {
        if max_tokens == 0 || self.config.micro_anchor_tokens == 0 || tokens.is_empty() {
            return None;
        }
        let anchor_cap = max_tokens.min(self.config.micro_anchor_tokens);
        let n_docs = self.descriptors.len();
        let mut unique_toks: Vec<(TokenId, usize, f32)> = Vec::with_capacity(tokens.len());
        for (pos, &tok) in tokens.iter().enumerate() {
            if self.config.stop_tokens.contains(&tok) {
                continue;
            }
            if !unique_toks.iter().any(|&(t, _, _)| t == tok) {
                let h = hash_token(tok);
                let w = self.idf_weight_of_hash_with_n(h, n_docs);
                unique_toks.push((tok, pos, w));
            }
        }
        if unique_toks.is_empty() {
            return None;
        }
        let first = unique_toks[0];
        let mut rest = unique_toks[1..].to_vec();
        rest.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
        let mut chosen = Vec::with_capacity(anchor_cap.min(unique_toks.len()));
        chosen.push((first.0, first.1));
        for item in rest.into_iter().take(anchor_cap.saturating_sub(1)) {
            chosen.push((item.0, item.1));
        }
        chosen.sort_unstable_by_key(|&(_, pos)| pos);
        Some(chosen.into_iter().map(|(t, _)| t).collect())
    }

    /// Re-scores candidate pages using on-demand WAL `(tokens, utf8_text)` records so SSD-backed
    /// low-RAM mode achieves 100% ranking parity with full in-memory mode (`#138`, `F-B20`).
    pub fn rescore_candidates_with_records(
        &self,
        candidates: &[(PageId, &[TokenId], Option<&str>)],
        query_tokens: &[TokenId],
        query_text: Option<&str>,
        query_key_sketch: Option<[u64; 2]>,
        now_unix_ts: i64,
    ) -> Vec<(PageId, f32)> {
        if self.descriptors.is_empty() || candidates.is_empty() {
            return Vec::new();
        }
        let active_qk = query_key_sketch.filter(|&qk| qk != [0, 0]);
        let raw_feats = extract_all_features(
            query_tokens,
            query_text,
            &self.config.stop_tokens,
            self.config.collapse_adjacent_duplicates,
        );
        if raw_feats.is_empty() && active_qk.is_none() {
            return Vec::new();
        }
        let n_docs = self.descriptors.len();
        let mut query_numeric = Vec::new();
        let mut raw_weighted: Vec<(u64, f32)> = Vec::with_capacity(raw_feats.len());
        for f in raw_feats {
            let w = self.query_idf_weight_of_hash_with_n(f.hash, n_docs) * f.weight_mult;
            raw_weighted.push((f.hash, w));
            if f.is_numeric {
                query_numeric.push(f.hash);
            }
        }
        query_numeric.sort_unstable();
        query_numeric.dedup();
        raw_weighted.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
        raw_weighted.dedup_by_key(|x| x.0);
        raw_weighted.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let salient_cap = self.config.salient_query_cap.max(4);
        let denom: f32 = raw_weighted
            .iter()
            .take(salient_cap)
            .map(|&(_, w)| w)
            .sum::<f32>();
        if denom <= 0.0 && active_qk.is_none() {
            return Vec::new();
        }
        let mut query_minhash = [u64::MAX; MINHASH_SKETCHES];
        let eval_cap = (salient_cap * 2).max(24);
        let mut query_probes: Vec<(u64, f32)> =
            Vec::with_capacity(raw_weighted.len().min(eval_cap));
        for (idx_f, (h, w)) in raw_weighted.into_iter().enumerate() {
            update_minhash_weighted(&mut query_minhash, h, w);
            if idx_f < eval_cap {
                query_probes.push((h, w));
            }
        }
        let alpha = self.config.key_sketch_weight.clamp(0.0, 0.8);
        let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
        let effective_qk = if self.has_any_key_sketch {
            active_qk
        } else {
            None
        };

        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(candidates.len());
        for &(pid, p_toks, p_text) in candidates {
            let Some(&idx) = self.index.get(&pid) else {
                continue;
            };
            let desc = &self.descriptors[idx];
            let p_feats_raw = extract_all_features(
                p_toks,
                p_text,
                &self.config.stop_tokens,
                self.config.collapse_adjacent_duplicates,
            );
            let mut p_feats: Vec<(u64, f32)> = Vec::with_capacity(p_feats_raw.len());
            let mut p_nums: Vec<u64> = Vec::new();
            for f in &p_feats_raw {
                p_feats.push((f.hash, f.weight_mult));
                if f.is_numeric {
                    p_nums.push(f.hash);
                }
            }
            p_feats.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
            p_feats.dedup_by_key(|x| x.0);
            p_nums.sort_unstable();
            p_nums.dedup();

            let key_sim = effective_qk.and_then(|qk| {
                let pk = self.key_sketches[idx];
                if pk == [0, 0] {
                    None
                } else {
                    Some(crate::hierarchical::key_sketch_similarity(qk, pk))
                }
            });
            let bypass_bloom = key_sim.is_some_and(|ks| ks > KEY_SIM_BYPASS_THRESHOLD);
            let mut matched_w = 0.0_f32;
            for &(qh, qw) in &query_probes {
                if p_feats.binary_search_by_key(&qh, |&(fh, _)| fh).is_ok() {
                    matched_w += qw;
                }
            }
            let overlap = (matched_w * inv_denom).min(1.0);
            if !overlap.is_finite() || (!bypass_bloom && overlap < self.config.min_bloom_overlap) {
                continue;
            }
            let mut mh_matches = 0u32;
            if overlap > 0.0 {
                let page_mh = if n_docs < 4 || p_feats.is_empty() {
                    desc.minhash
                } else {
                    let mut sk = [u64::MAX; MINHASH_SKETCHES];
                    for &(h, mult) in &p_feats {
                        let w = self.idf_weight_of_hash_with_n(h, n_docs) * mult;
                        update_minhash_weighted(&mut sk, h, w);
                    }
                    sk
                };
                for (a, b) in page_mh.iter().zip(query_minhash.iter()) {
                    if *a != u64::MAX && a == b {
                        mh_matches += 1;
                    }
                }
            }
            let jaccard = mh_matches as f32 / MINHASH_SKETCHES as f32;
            let attn_prior =
                bounded_attention_prior(desc.attention_score, self.config.attention_scale);
            let recency = recency_decay(
                desc.unix_ts,
                now_unix_ts,
                self.config.recency_half_life_secs,
            );
            let lex_score = self.config.bloom_weight * overlap
                + self.config.minhash_weight * jaccard
                + self.config.attention_weight * attn_prior
                + self.config.recency_weight * recency;
            if !lex_score.is_finite() || (!bypass_bloom && lex_score < self.config.min_score) {
                continue;
            }
            let numeric_bonus = if !query_numeric.is_empty()
                && !p_nums.is_empty()
                && query_numeric
                    .iter()
                    .any(|h| p_nums.binary_search(h).is_ok())
            {
                EXACT_NUMERIC_BONUS
            } else {
                0.0
            };
            let final_score = match key_sim {
                Some(ks) => (1.0 - alpha) * lex_score + alpha * ks + numeric_bonus,
                None => lex_score + numeric_bonus,
            };
            if final_score.is_finite() && (bypass_bloom || final_score >= self.config.min_score) {
                scored.push((idx, final_score));
            }
        }
        scored.sort_by(|a, b| {
            b.1.total_cmp(&a.1).then_with(|| {
                self.descriptors[b.0]
                    .unix_ts
                    .cmp(&self.descriptors[a.0].unix_ts)
            })
        });
        scored
            .into_iter()
            .map(|(idx, score)| (self.page_ids[idx], score))
            .collect()
    }

    /// Fast synthetic page registration for billion-token scale benchmarks (`F-B13`, `F-B15`),
    /// populating descriptor, bloom, DF, MacroBlock, and SalientAnchorPostings without allocating
    /// full per-page token/feature buffers.
    pub fn register_synthetic_indexed_page(
        &mut self,
        page_id: PageId,
        salient_hashes: &[u64],
        numeric_hashes: &[u64],
        attention_score: f32,
        unix_ts: i64,
        key_sketch: [u64; 2],
    ) {
        let mut wide = [0u64; 32];
        let mut bloom64 = 0u64;
        let mut minhash = [u64::MAX; MINHASH_SKETCHES];
        for &h in salient_hashes {
            insert_bloom(&mut wide, h);
            bloom64 |= bloom64_bits(h);
            update_minhash_weighted(&mut minhash, h, 1.0);
        }
        for &nh in numeric_hashes {
            insert_bloom(&mut wide, nh);
            bloom64 |= bloom64_bits(nh);
            update_minhash_weighted(&mut minhash, nh, NUMERIC_ANCHOR_BOOST);
        }
        self.df_table.add_page_hashes(salient_hashes);
        if !numeric_hashes.is_empty() {
            self.df_table.add_page_hashes(numeric_hashes);
        }
        if key_sketch != [0, 0] {
            self.has_any_key_sketch = true;
        }
        let idx = self.descriptors.len();
        self.descriptors.push(PageDescriptor {
            minhash,
            bloom64,
            unix_ts,
            attention_score,
            tier: TierState::ColdTok,
        });
        self.wides.push(wide);
        self.key_sketches.push(key_sketch);
        let mut feats: Vec<(u64, f32)> = salient_hashes.iter().map(|&h| (h, 1.0)).collect();
        for &nh in numeric_hashes {
            feats.push((nh, NUMERIC_ANCHOR_BOOST));
        }
        feats.sort_unstable_by_key(|a| a.0);
        feats.dedup_by_key(|x| x.0);
        let mut nums = numeric_hashes.to_vec();
        nums.sort_unstable();
        nums.dedup();
        self.aux.push(PageAux {
            features: feats.into_boxed_slice(),
            numeric_hashes: if nums.is_empty() {
                Box::default()
            } else {
                nums.into_boxed_slice()
            },
            tokens: Box::default(),
            cold_tokens: None,
        });
        self.wal_offsets.push(0);
        self.wal_frame_lens.push(0);
        self.page_ids.push(page_id);
        self.index.insert(page_id, idx);

        let mb_id = idx / MACRO_BLOCK_PAGES;
        while self.macro_blocks.len() <= mb_id {
            self.macro_blocks.push(MacroBlockDescriptor::new());
        }
        let mb = &mut self.macro_blocks[mb_id];
        mb.absorb_page(salient_hashes, attention_score, unix_ts, key_sketch);
        if !numeric_hashes.is_empty() {
            mb.absorb_page(numeric_hashes, attention_score, unix_ts, [0, 0]);
        }
        let mb_u32 = mb_id as u32;
        for &nh in numeric_hashes {
            self.anchor_postings.insert(nh, mb_u32);
        }
        for &sh in salient_hashes.iter().take(SALIENT_ANCHORS_PER_PAGE) {
            self.anchor_postings.insert(sh, mb_u32);
        }
    }

    #[must_use]
    pub fn idf_weight_of_token(&self, token: TokenId) -> f32 {
        let h = hash_token(token);
        self.idf_weight_of_hash_with_n(h, self.descriptors.len())
    }

    fn maybe_auto_upgrade_df_table(&mut self) {
        if !self.on_disk_backed
            && self.config.df_profile == DfProfile::Auto
            && matches!(self.df_table, DfTable::Compact16K(_))
            && self.descriptors.len() >= AUTO_DF_UPGRADE_PAGE_THRESHOLD
        {
            let mut upgraded = DfTable::from_profile(DfProfile::CountMin256K);
            for aux in &self.aux {
                let hashes: Vec<u64> = aux.features.iter().map(|&(h, _)| h).collect();
                upgraded.add_page_hashes(&hashes);
            }
            self.df_table = upgraded;
        }
    }

    #[must_use]
    pub fn extract_micro_anchor(&self, page_id: PageId, max_tokens: usize) -> Option<Vec<TokenId>> {
        let &idx = self.index.get(&page_id)?;
        self.extract_micro_anchor_from_tokens(&self.aux[idx].tokens, max_tokens)
    }

    #[inline]
    fn compute_page_minhash_by_idx(
        &self,
        idx: usize,
        fallback: &[u64; MINHASH_SKETCHES],
    ) -> [u64; MINHASH_SKETCHES] {
        let n_docs = self.descriptors.len();
        if n_docs < 4 {
            return *fallback;
        }
        let feats = &self.aux[idx].features;
        if feats.is_empty() {
            return *fallback;
        }
        let mut sketches = [u64::MAX; MINHASH_SKETCHES];
        for &(h, mult) in &**feats {
            let w = self.idf_weight_of_hash_with_n(h, n_docs) * mult;
            update_minhash_weighted(&mut sketches, h, w);
        }
        sketches
    }

    #[inline]
    fn score_lexical_descriptor(
        &self,
        idx: usize,
        desc: &PageDescriptor,
        bloom_overlap: f32,
        query_minhash: &[u64; MINHASH_SKETCHES],
        now_unix_ts: i64,
        allow_below_bloom_cutoff: bool,
    ) -> Option<f32> {
        if !bloom_overlap.is_finite()
            || (!allow_below_bloom_cutoff && bloom_overlap < self.config.min_bloom_overlap)
        {
            return None;
        }

        let mut mh_matches = 0u32;
        if bloom_overlap > 0.0 {
            let page_mh = self.compute_page_minhash_by_idx(idx, &desc.minhash);
            for (a, b) in page_mh.iter().zip(query_minhash.iter()) {
                if *a != u64::MAX && a == b {
                    mh_matches += 1;
                }
            }
        }
        let jaccard = mh_matches as f32 / MINHASH_SKETCHES as f32;
        let attn_prior = bounded_attention_prior(desc.attention_score, self.config.attention_scale);
        let recency = recency_decay(
            desc.unix_ts,
            now_unix_ts,
            self.config.recency_half_life_secs,
        );

        let score = self.config.bloom_weight * bloom_overlap
            + self.config.minhash_weight * jaccard
            + self.config.attention_weight * attn_prior
            + self.config.recency_weight * recency;

        if !score.is_finite() || (!allow_below_bloom_cutoff && score < self.config.min_score) {
            return None;
        }
        Some(score)
    }

    /// Keep identities through scoring, even for cold pages and pages below
    /// the selection cutoff. Only materialize tokens for accepted plans.
    pub fn rank_pages(&self, query_tokens: &[TokenId], now_unix_ts: i64) -> Vec<(PageId, f32)> {
        self.rank_pages_hybrid(query_tokens, None, None, now_unix_ts)
    }

    pub fn rank_pages_with_text(
        &self,
        query_tokens: &[TokenId],
        query_text: Option<&str>,
        now_unix_ts: i64,
    ) -> Vec<(PageId, f32)> {
        self.rank_pages_hybrid(query_tokens, query_text, None, now_unix_ts)
    }

    pub fn rank_pages_hybrid(
        &self,
        query_tokens: &[TokenId],
        query_text: Option<&str>,
        query_key_sketch: Option<[u64; 2]>,
        now_unix_ts: i64,
    ) -> Vec<(PageId, f32)> {
        if self.descriptors.is_empty() {
            return Vec::new();
        }
        let active_qk = query_key_sketch.filter(|&qk| qk != [0, 0]);
        let raw_feats = extract_all_features(
            query_tokens,
            query_text,
            &self.config.stop_tokens,
            self.config.collapse_adjacent_duplicates,
        );
        if raw_feats.is_empty() && active_qk.is_none() {
            return Vec::new();
        }

        let n_docs = self.descriptors.len();
        let mut query_numeric = Vec::new();
        let mut raw_weighted: Vec<(u64, f32)> = Vec::with_capacity(raw_feats.len());
        for f in raw_feats {
            let w = self.query_idf_weight_of_hash_with_n(f.hash, n_docs) * f.weight_mult;
            raw_weighted.push((f.hash, w));
            if f.is_numeric {
                query_numeric.push(f.hash);
            }
        }
        query_numeric.sort_unstable();
        query_numeric.dedup();

        raw_weighted.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
        raw_weighted.dedup_by_key(|x| x.0);
        raw_weighted.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let salient_cap = self.config.salient_query_cap.max(4);
        let denom: f32 = raw_weighted
            .iter()
            .take(salient_cap)
            .map(|&(_, w)| w)
            .sum::<f32>();

        if denom <= 0.0 && active_qk.is_none() {
            return Vec::new();
        }

        #[derive(Clone, Copy)]
        struct QueryProbe {
            hash: u64,
            weight: f32,
            w0: u8,
            m0: u64,
            w1: u8,
            m1: u64,
        }

        let mut query_minhash = [u64::MAX; MINHASH_SKETCHES];
        let eval_cap = (salient_cap * 2).max(24);
        let mut query_wide: WideBloom = [0u64; 32];
        let mut query_probes: Vec<QueryProbe> =
            Vec::with_capacity(raw_weighted.len().min(eval_cap));
        for (idx_f, (h, w)) in raw_weighted.into_iter().enumerate() {
            update_minhash_weighted(&mut query_minhash, h, w);
            if idx_f < eval_cap {
                let ha = splitmix64(h ^ BLOOM_SEED_A) as usize;
                let hb = splitmix64(h ^ BLOOM_SEED_B) as usize;
                let w0 = ((ha >> 6) & 31) as u8;
                let m0 = 1u64 << (ha & 63);
                let w1 = ((hb >> 6) & 31) as u8;
                let m1 = 1u64 << (hb & 63);
                query_wide[w0 as usize] |= m0;
                query_wide[w1 as usize] |= m1;
                query_probes.push(QueryProbe {
                    hash: h,
                    weight: w,
                    w0,
                    m0,
                    w1,
                    m1,
                });
            }
        }

        let alpha = self.config.key_sketch_weight.clamp(0.0, 0.8);
        let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
        let min_matched_w = self.config.min_bloom_overlap * denom;
        let mut rem_max_w = Vec::with_capacity(query_probes.len());
        {
            let mut running_rem = query_probes.iter().map(|qp| qp.weight).sum::<f32>();
            for qp in &query_probes {
                rem_max_w.push(running_rem);
                running_rem = (running_rem - qp.weight).max(0.0);
            }
        }
        let mut scored: Vec<(usize, f32)> = Vec::new();

        let effective_qk = if self.has_any_key_sketch {
            active_qk
        } else {
            None
        };

        // Phase 20: Two-stage hierarchical selection when page count exceeds threshold (`#134`, `F-B15`)
        let candidate_ranges: Vec<(usize, usize)> = if self.descriptors.len()
            > self.hierarchical_threshold
            && !self.macro_blocks.is_empty()
        {
            let mut rescued_blocks: Vec<u32> = Vec::new();
            for &nh in &query_numeric {
                if let Some(blks) = self.anchor_postings.lookup(nh) {
                    rescued_blocks.extend_from_slice(blks);
                }
            }
            for qp in query_probes.iter().take(SALIENT_ANCHORS_PER_PAGE * 2) {
                if let Some(blks) = self.anchor_postings.lookup(qp.hash) {
                    rescued_blocks.extend_from_slice(blks);
                }
            }

            let stage1_probes: Vec<(u8, u64, u8, u64, f32)> = query_probes
                .iter()
                .take(12)
                .map(|qp| {
                    let (mw0, mm0, mw1, mm1) = macro_bloom_positions(qp.hash);
                    (mw0, mm0, mw1, mm1, qp.weight)
                })
                .collect();

            let mut mb_scores: Vec<(u32, f32)> = Vec::with_capacity(STAGE1_TOP_MACRO_BLOCKS * 2);
            for (mb_idx, mb) in self.macro_blocks.iter().enumerate() {
                let mut lex_hit = 0.0_f32;
                for &(mw0, mm0, mw1, mm1, w) in &stage1_probes {
                    if (mb.wide_bloom[mw0 as usize] & mm0) != 0
                        && (mb.wide_bloom[mw1 as usize] & mm1) != 0
                    {
                        lex_hit += w;
                    }
                }
                let key_hit = effective_qk.map_or(0.0, |qk| mb.max_key_similarity(qk));
                let combined = if effective_qk.is_some() {
                    (1.0 - alpha) * (lex_hit * inv_denom).min(1.0) + alpha * key_hit
                } else {
                    (lex_hit * inv_denom).min(1.0)
                };
                if combined > 0.0 {
                    mb_scores.push((mb_idx as u32, combined));
                }
            }

            if mb_scores.len() > STAGE1_TOP_MACRO_BLOCKS {
                mb_scores.select_nth_unstable_by(STAGE1_TOP_MACRO_BLOCKS, |a, b| {
                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                });
                mb_scores.truncate(STAGE1_TOP_MACRO_BLOCKS);
            }
            for (mb_id, _) in mb_scores {
                rescued_blocks.push(mb_id);
            }
            rescued_blocks.sort_unstable();
            rescued_blocks.dedup();

            let total_pages = self.descriptors.len();
            rescued_blocks
                .into_iter()
                .filter_map(|mb_id| {
                    let start = (mb_id as usize).checked_mul(MACRO_BLOCK_PAGES)?;
                    if start < total_pages {
                        Some((start, (start + MACRO_BLOCK_PAGES).min(total_pages)))
                    } else {
                        None
                    }
                })
                .collect()
        } else {
            vec![(0, self.descriptors.len())]
        };

        for (range_start, range_end) in candidate_ranges {
            for idx in range_start..range_end {
                let desc = &self.descriptors[idx];
                let key_sim = effective_qk.and_then(|qk| {
                    let pk = self.key_sketches[idx];
                    if pk == [0, 0] {
                        return None;
                    }
                    let d_full = (qk[0] ^ pk[0]).count_ones() + (qk[1] ^ pk[1]).count_ones();
                    let s_full = (std::f32::consts::PI * (d_full as f32) / 128.0)
                        .cos()
                        .max(0.0);
                    let s_hi = if qk[0] != 0 && pk[0] != 0 {
                        (std::f32::consts::PI * ((qk[0] ^ pk[0]).count_ones() as f32) / 64.0)
                            .cos()
                            .max(0.0)
                    } else {
                        0.0
                    };
                    let s_lo = if qk[1] != 0 && pk[1] != 0 {
                        (std::f32::consts::PI * ((qk[1] ^ pk[1]).count_ones() as f32) / 64.0)
                            .cos()
                            .max(0.0)
                    } else {
                        0.0
                    };
                    Some((0.35 * s_full + 0.65 * s_hi.max(s_lo)).clamp(0.0, 1.0))
                });
                let bypass_bloom = key_sim.is_some_and(|ks| ks > KEY_SIM_BYPASS_THRESHOLD);

                let overlap = if query_probes.is_empty() || denom <= 0.0 {
                    0.0
                } else {
                    let wide = &self.wides[idx];
                    let mut any_word = 0u64;
                    for w_i in 0..32 {
                        any_word |= wide[w_i] & query_wide[w_i];
                    }
                    if any_word == 0 {
                        0.0
                    } else {
                        let mut matched_w = 0.0_f32;
                        let mut feats_ref: Option<&[(u64, f32)]> = None;
                        for (p_idx, qp) in query_probes.iter().enumerate() {
                            if !bypass_bloom && matched_w + rem_max_w[p_idx] < min_matched_w {
                                break;
                            }
                            if (wide[qp.w0 as usize] & qp.m0) != 0
                                && (wide[qp.w1 as usize] & qp.m1) != 0
                            {
                                let feats =
                                    *feats_ref.get_or_insert_with(|| &self.aux[idx].features);
                                if feats.is_empty()
                                    || feats.binary_search_by_key(&qp.hash, |&(fh, _)| fh).is_ok()
                                {
                                    matched_w += qp.weight;
                                }
                            }
                        }
                        (matched_w * inv_denom).min(1.0)
                    }
                };

                let Some(lex_score) = self.score_lexical_descriptor(
                    idx,
                    desc,
                    overlap,
                    &query_minhash,
                    now_unix_ts,
                    bypass_bloom,
                ) else {
                    continue;
                };

                let numeric_bonus = if !query_numeric.is_empty() {
                    let pnums = &self.aux[idx].numeric_hashes;
                    if !pnums.is_empty()
                        && query_numeric.iter().any(|h| pnums.binary_search(h).is_ok())
                    {
                        EXACT_NUMERIC_BONUS
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                let final_score = match key_sim {
                    Some(ks) => (1.0 - alpha) * lex_score + alpha * ks + numeric_bonus,
                    None => lex_score + numeric_bonus,
                };

                if final_score.is_finite() && (bypass_bloom || final_score >= self.config.min_score)
                {
                    scored.push((idx, final_score));
                }
            }
        }

        scored.sort_by(|a, b| {
            b.1.total_cmp(&a.1).then_with(|| {
                self.descriptors[b.0]
                    .unix_ts
                    .cmp(&self.descriptors[a.0].unix_ts)
            })
        });

        scored
            .into_iter()
            .map(|(idx, score)| (self.page_ids[idx], score))
            .collect()
    }

    pub fn page_candidate(&self, id: PageId, score: f32) -> Option<MountCandidate> {
        let idx = *self.index.get(&id)?;
        Some(self.to_candidate(idx, id, self.descriptors[idx].tier, score))
    }

    #[inline]
    fn to_candidate(
        &self,
        idx: usize,
        page_id: PageId,
        tier: TierState,
        score: f32,
    ) -> MountCandidate {
        if self.config.emit_synth_for_cold && tier == TierState::ColdTok {
            if let Some(ref tokens) = self.aux[idx].cold_tokens {
                return MountCandidate::SynthSpan {
                    tokens: tokens.to_vec(),
                    score,
                };
            }
        }
        MountCandidate::RawPage { page_id, score }
    }

    pub fn on_page_evicted_with_text(
        &mut self,
        page_id: PageId,
        tokens: &[TokenId],
        utf8_text: Option<&str>,
        attention_score: f32,
        tier: TierState,
        unix_ts: i64,
    ) {
        let existing_idx = self.index.get(&page_id).copied();
        if let Some(idx) = existing_idx {
            let old_hashes: Vec<u64> = self.aux[idx].features.iter().map(|&(h, _)| h).collect();
            self.df_table.remove_page_hashes(&old_hashes);
        }

        let feats = extract_all_features(
            tokens,
            utf8_text,
            &self.config.stop_tokens,
            self.config.collapse_adjacent_duplicates,
        );

        let mut compact_feats: Vec<(u64, f32)> = Vec::with_capacity(feats.len());
        let mut numeric_hashes = Vec::new();
        for f in &feats {
            compact_feats.push((f.hash, f.weight_mult));
            if f.is_numeric {
                numeric_hashes.push(f.hash);
            }
        }
        compact_feats.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
        compact_feats.dedup_by_key(|x| x.0);
        numeric_hashes.sort_unstable();
        numeric_hashes.dedup();

        let mut unique_hashes = Vec::with_capacity(compact_feats.len());
        let mut wide = [0u64; 32];
        let mut bloom64 = 0u64;
        let mut minhash = [u64::MAX; MINHASH_SKETCHES];
        let need_fallback_mh = self.on_disk_backed || self.descriptors.len() < 4;

        for &(h, mult) in &compact_feats {
            unique_hashes.push(h);
            insert_bloom(&mut wide, h);
            bloom64 |= bloom64_bits(h);
            if need_fallback_mh {
                update_minhash_weighted(&mut minhash, h, mult);
            }
        }

        if existing_idx.is_some() && self.on_disk_backed {
            // Avoid double-counting hashes already observed, while ensuring brand-new hashes
            // introduced on re-evict do not remain at df == 0 (#160).
            let novel_hashes: Vec<u64> = unique_hashes
                .iter()
                .copied()
                .filter(|&h| self.df_table.estimate(h) == 0)
                .collect();
            if !novel_hashes.is_empty() {
                self.df_table.add_page_hashes(&novel_hashes);
            }
        } else {
            self.df_table.add_page_hashes(&unique_hashes);
        }

        let desc = PageDescriptor {
            minhash,
            bloom64,
            unix_ts,
            attention_score,
            tier,
        };

        let cold_toks = if tier == TierState::ColdTok {
            Some(
                self.orphan_cold_tokens
                    .remove(&page_id)
                    .map_or_else(|| tokens.to_vec().into_boxed_slice(), Vec::into_boxed_slice),
            )
        } else {
            self.orphan_cold_tokens.remove(&page_id);
            None
        };

        let preserved_sketch = existing_idx
            .map(|i| self.key_sketches[i])
            .filter(|&sk| sk != [0, 0])
            .or_else(|| self.orphan_key_sketches.remove(&page_id))
            .unwrap_or([0, 0]);
        if preserved_sketch != [0, 0] {
            self.has_any_key_sketch = true;
        }

        let page_numeric_for_postings = numeric_hashes;
        let new_aux = if self.on_disk_backed {
            PageAux {
                features: Box::default(),
                numeric_hashes: Box::default(),
                tokens: Box::default(),
                cold_tokens: None,
            }
        } else {
            PageAux {
                features: compact_feats.into_boxed_slice(),
                numeric_hashes: if page_numeric_for_postings.is_empty() {
                    Box::default()
                } else {
                    page_numeric_for_postings.clone().into_boxed_slice()
                },
                tokens: tokens.to_vec().into_boxed_slice(),
                cold_tokens: cold_toks,
            }
        };

        let target_idx = if let Some(idx) = existing_idx {
            self.descriptors[idx] = desc;
            self.wides[idx] = wide;
            self.key_sketches[idx] = preserved_sketch;
            self.aux[idx] = new_aux;
            self.wal_offsets[idx] = 0;
            self.wal_frame_lens[idx] = 0;
            idx
        } else {
            let idx = self.descriptors.len();
            self.descriptors.push(desc);
            self.wides.push(wide);
            self.key_sketches.push(preserved_sketch);
            self.aux.push(new_aux);
            self.wal_offsets.push(0);
            self.wal_frame_lens.push(0);
            self.page_ids.push(page_id);
            self.index.insert(page_id, idx);
            self.maybe_auto_upgrade_df_table();
            idx
        };

        let mb_id = target_idx / MACRO_BLOCK_PAGES;
        while self.macro_blocks.len() <= mb_id {
            self.macro_blocks.push(MacroBlockDescriptor::new());
        }
        self.macro_blocks[mb_id].absorb_page(
            &unique_hashes,
            attention_score,
            unix_ts,
            preserved_sketch,
        );
        let mb_u32 = mb_id as u32;
        for &nh in &page_numeric_for_postings {
            self.anchor_postings.insert(nh, mb_u32);
        }
        // Register top-4 highest-IDF shingles for O(1) rare-needle rescue (`#133`, `F-B13`)
        let n_docs_now = self.descriptors.len();
        let mut top_salient: [(u64, f32); SALIENT_ANCHORS_PER_PAGE] =
            [(0, -1.0); SALIENT_ANCHORS_PER_PAGE];
        for &h in &unique_hashes {
            let w = self.idf_weight_of_hash_with_n(h, n_docs_now);
            let mut min_pos = 0usize;
            for j in 1..SALIENT_ANCHORS_PER_PAGE {
                if top_salient[j].1 < top_salient[min_pos].1 {
                    min_pos = j;
                }
            }
            if w > top_salient[min_pos].1 {
                top_salient[min_pos] = (h, w);
            }
        }
        for &(h, w) in &top_salient {
            if w > 0.0 {
                self.anchor_postings.insert(h, mb_u32);
            }
        }
    }
}

impl PageSelector for BuiltinMinHashSelector {
    fn on_page_evicted(
        &mut self,
        page_id: PageId,
        tokens: &[TokenId],
        attention_score: f32,
        tier: TierState,
        unix_ts: i64,
    ) {
        self.on_page_evicted_with_text(page_id, tokens, None, attention_score, tier, unix_ts);
    }

    fn update_tier(&mut self, page_id: PageId, new_tier: TierState) {
        if let Some(&idx) = self.index.get(&page_id) {
            self.descriptors[idx].tier = new_tier;
        }
    }

    fn select(
        &self,
        query_tokens: &[TokenId],
        max_results: usize,
        now_unix_ts: i64,
    ) -> Vec<MountCandidate> {
        if max_results == 0 {
            return Vec::new();
        }
        self.rank_pages(query_tokens, now_unix_ts)
            .into_iter()
            .take(max_results)
            .filter_map(|(id, score)| self.page_candidate(id, score))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn still_rank_matching_phrases_above_recent_noise() {
        let mut selector = BuiltinMinHashSelector::new();
        let query: Vec<_> = (10000..10016).collect();
        let mut page: Vec<_> = (0..512).collect();
        page[250..266].copy_from_slice(&query);
        selector.on_page_evicted(0, &page, 1.0, TierState::ColdTok, 100);
        for id in 1..64 {
            let noise: Vec<_> = (0..512).map(|i| i + id * 1000 + 20000).collect();
            selector.on_page_evicted(id.into(), &noise, 1.0, TierState::ColdTok, 101);
        }
        assert_eq!(selector.rank_pages(&query, 102)[0].0, 0);
    }

    #[test]
    fn descriptor_fits_in_cache_line_and_recalls_10k_needle() {
        assert!(std::mem::size_of::<PageDescriptor>() <= 64);
        let mut selector = BuiltinMinHashSelector::new();
        let needle_tokens: Vec<TokenId> = (500_000..500_032).collect();
        let now_ts = 1_700_000_000;

        for i in 0..10_000_u64 {
            if i == 6_421 {
                selector.on_page_evicted(i, &needle_tokens, 1.0, TierState::WarmKv, now_ts - 60);
            } else {
                let base = (i * 37) as TokenId;
                let page_tokens: Vec<TokenId> = (0..32).map(|k| base.wrapping_add(k * 3)).collect();
                selector.on_page_evicted(i, &page_tokens, 1.0, TierState::WarmKv, now_ts - 120);
            }
        }

        let results = selector.select(&needle_tokens, 5, now_ts);
        assert!(matches!(
            results.first(),
            Some(MountCandidate::RawPage { page_id: 6_421, .. })
        ));
    }

    #[test]
    fn warm_vs_cold_and_stale_cold_tokens_refresh() {
        let now_ts = 1_700_000_000;
        let old_toks = vec![10, 11, 12];
        let new_toks = vec![201, 202, 203, 204];
        let mut selector = BuiltinMinHashSelector::new();
        selector.on_page_evicted(7, &old_toks, 1.0, TierState::ColdTok, now_ts - 10);
        selector.on_page_evicted(7, &new_toks, 3.0, TierState::ColdTok, now_ts);
        let res = selector.select(&new_toks, 1, now_ts);
        assert_eq!(
            res,
            vec![MountCandidate::SynthSpan {
                tokens: new_toks.clone(),
                score: match &res[0] {
                    MountCandidate::SynthSpan { score, .. } => *score,
                    _ => 0.0,
                }
            }]
        );
    }

    #[test]
    fn fw01_fw02_fw03_online_idf_resists_boilerplate_dilution_and_reeviction() {
        let mut sel = BuiltinMinHashSelector::new();
        // F-W03: small session N=1..3 stability
        sel.on_page_evicted(0, &[1, 2, 3], 1.0, TierState::WarmKv, 100);
        assert!((sel.idf_weight_of_token(1) - 1.0).abs() < 1e-6);
        assert_eq!(sel.rank_pages(&[1], 101)[0].0, 0);

        // F-W02: re-evicting same PageId 100 times must NOT inflate len() or DF counts
        let mut sel2 = BuiltinMinHashSelector::new();
        for k in 0..10 {
            sel2.on_page_evicted(k, &[50, 51, 52 + k as u32], 1.0, TierState::WarmKv, 100);
        }
        let idf_before = sel2.idf_weight_of_token(50);
        for _ in 0..100 {
            sel2.on_page_evicted(3, &[50, 51, 55], 1.0, TierState::WarmKv, 105);
        }
        assert_eq!(sel2.len(), 10);
        assert!((sel2.idf_weight_of_token(50) - idf_before).abs() < 1e-6);

        // F-W01: 1,000 pages all share 40 common boilerplate tokens (1..=40);
        // only page 777 contains rare target IDs (900_001, 900_002).
        let mut big = BuiltinMinHashSelector::new();
        let boiler: Vec<TokenId> = (1..=40).collect();
        for pid in 0..1_000u64 {
            let mut toks = boiler.clone();
            if pid == 777 {
                // Only half of boilerplate + the 2 rare target IDs
                toks.truncate(15);
                toks.push(900_001);
                toks.push(900_002);
            } else {
                toks.push(10_000 + pid as u32);
            }
            big.on_page_evicted(pid, &toks, 1.0, TierState::WarmKv, 1_000 + pid as i64);
        }
        let mut long_query = boiler;
        long_query.push(900_001);
        long_query.push(900_002);
        let ranked = big.rank_pages(&long_query, 3_000);
        assert_eq!(
            ranked[0].0, 777,
            "F-W01: rare target IDs must outrank 40-token boilerplate pages"
        );
    }

    #[test]
    fn fw04_fw05_utf8_subword_and_normalized_numeric_recall() {
        let mut sel = BuiltinMinHashSelector::new();
        for pid in 0..32u64 {
            if pid == 19 {
                // Distinct TokenIds [101, 102, 103] with comma-formatted number
                sel.on_page_evicted_with_text(
                    pid,
                    &[101, 102, 103],
                    Some("公称上限は 278,528 トークンに設定されています"),
                    1.0,
                    TierState::WarmKv,
                    1_000,
                );
            } else {
                sel.on_page_evicted_with_text(
                    pid,
                    &[200 + pid as u32, 300 + pid as u32],
                    Some("通常の会議議事録フィラーテキスト 100,000 件"),
                    1.0,
                    TierState::WarmKv,
                    1_005,
                );
            }
        }

        // Query uses completely disjoint TokenIds [991, 992] and unformatted "278528トークン"
        let ranked = sel.rank_pages_with_text(&[991, 992], Some("278528トークン"), 1_010);
        assert_eq!(
            ranked[0].0, 19,
            "F-W04: normalized numeric + UTF-8 3-gram must recall page 19"
        );

        // F-W05: replacement chars / arbitrary unicode scalars never panic
        sel.on_page_evicted_with_text(
            99,
            &[777],
            Some("\u{FFFD}あ\u{FFFD}"),
            1.0,
            TierState::ColdTok,
            1_010,
        );
        assert!(!sel
            .rank_pages_with_text(&[777], Some("\u{FFFD}"), 1_011)
            .is_empty());
    }

    #[test]
    fn fw06_fw07_long_thinking_query_preserves_sharp_needle_score() {
        assert!(std::mem::size_of::<PageDescriptor>() <= 64);
        let mut sel = BuiltinMinHashSelector::new();
        let common_think: Vec<TokenId> = (1..=60).collect();
        for pid in 0..200u64 {
            let mut toks: Vec<TokenId> = (1..=30).collect();
            if pid == 42 {
                toks.extend_from_slice(&[888_101, 888_102, 888_103]);
            } else {
                toks.push(50_000 + pid as u32);
            }
            sel.on_page_evicted(pid, &toks, 1.0, TierState::WarmKv, 1_000);
        }

        // 300-token <think> stream containing common thinking tokens + the 3 needle tokens
        let mut think_query = Vec::with_capacity(303);
        for round in 0..5u32 {
            for &t in &common_think {
                think_query.push(t + (round % 2) * 1000);
            }
        }
        think_query.extend_from_slice(&[888_101, 888_102, 888_103]);
        let ranked = sel.rank_pages(&think_query, 1_005);
        assert_eq!(ranked[0].0, 42);
        assert!(
            ranked[0].1 > 0.25,
            "F-W07: Top-M salient normalization must prevent score collapse on 300-tok query"
        );
    }

    #[test]
    fn fw13_fw14_key_sketch_hybrid_rescue_and_numeric_priority() {
        let cfg = SelectorConfig {
            min_bloom_overlap: 0.20,
            ..SelectorConfig::default()
        };
        let mut sel = BuiltinMinHashSelector::with_config(cfg);

        // Page 10: zero token overlap with query, but matching 128-bit key sketch
        sel.on_page_evicted_with_text(
            10,
            &[10, 11],
            Some("契約金額 2024年 1500"),
            1.0,
            TierState::WarmKv,
            100,
        );
        sel.attach_key_sketch(10, [0xAAAA_5555_F0F0_0F0F, 0x1234_5678_9ABC_DEF0]);

        // Page 11: identical key sketch, AND matching numeric anchor "3700"
        sel.on_page_evicted_with_text(
            11,
            &[12, 13],
            Some("契約金額 2026年 3,700"),
            1.0,
            TierState::WarmKv,
            100,
        );
        sel.attach_key_sketch(11, [0xAAAA_5555_F0F0_0F0F, 0x1234_5678_9ABC_DEF0]);

        // F-W13: Disjoint tokens [999] with matching key sketch rescues semantic matches despite min_bloom_overlap=0.20
        let res_sem = sel.rank_pages_hybrid(
            &[999],
            None,
            Some([0xAAAA_5555_F0F0_0F0F, 0x1234_5678_9ABC_DEF0]),
            105,
        );
        assert!(
            !res_sem.is_empty(),
            "F-W13: key sketch similarity must bypass min_bloom_overlap"
        );

        // F-W14: Exact normalized numeric match ("3700" vs "3,700") breaks semantic tie in favor of Page 11
        let res_num = sel.rank_pages_hybrid(
            &[999],
            Some("最新額 3700"),
            Some([0xAAAA_5555_F0F0_0F0F, 0x1234_5678_9ABC_DEF0]),
            105,
        );
        assert_eq!(
            res_num[0].0, 11,
            "F-W14: exact numeric match must win over semantically similar wrong-year page"
        );
    }

    #[test]
    fn fb06_fb07_countmin_df_no_saturation_at_100k_pages_and_reevict_idempotency() {
        let mut df = DfTable::from_profile(DfProfile::CountMin256K);
        let common_hash = hash_token(42);
        let rare_hash = hash_token(9_999_991);
        for _ in 0..100_000u32 {
            df.add_page_hashes(&[common_hash]);
        }
        df.add_page_hashes(&[rare_hash]);

        let common_df = df.estimate(common_hash);
        let rare_df = df.estimate(rare_hash);
        assert!(
            common_df >= 100_000,
            "F-B06: common token DF saturated at {common_df} (< 100,000)"
        );
        assert_eq!(rare_df, 1);
        let common_idf = idf_weight_from_df_and_n(common_df, 100_001, 1.0);
        let rare_idf = idf_weight_from_df_and_n(rare_df, 100_001, 1.0);
        assert!(
            rare_idf > common_idf * 10.0,
            "F-B06: rare IDF ({rare_idf}) must strictly exceed common IDF ({common_idf})"
        );

        // F-B07: Re-evicting the same PageId 100 times must not inflate Count-Min DF
        let cfg = SelectorConfig {
            df_profile: DfProfile::CountMin256K,
            ..SelectorConfig::default()
        };
        let mut sel = BuiltinMinHashSelector::with_config(cfg);
        let page_toks = [101u32, 202, 303, 404];
        for r in 0..100i64 {
            sel.on_page_evicted(7, &page_toks, 1.0, TierState::WarmKv, 1000 + r);
        }
        assert_eq!(sel.len(), 1);
        assert_eq!(
            sel.df_estimate_of_token(101),
            1,
            "F-B07: Count-Min DF inflated across 100 re-evictions of PageId 7"
        );
    }

    #[test]
    fn fb08_fb09_high_cardinality_collision_resistance_and_extreme_idf_safety() {
        // F-B08: 500,000 unique background features + high-frequency noise; single needle DF <= 2 & Recall@1 = 100%
        let mut df_cm = DfTable::from_profile(DfProfile::CountMin256K);
        let mut batch = Vec::with_capacity(1000);
        for i in 0..500_000u64 {
            batch.push(splitmix64(i.wrapping_add(0x1000)));
            if batch.len() == 1000 {
                df_cm.add_page_hashes(&batch);
                batch.clear();
            }
        }
        let needle_hash = splitmix64(0xDEAD_BEEF_9999_1111);
        df_cm.add_page_hashes(&[needle_hash]);
        let est = df_cm.estimate(needle_hash);
        assert!(
            est <= 2,
            "F-B08: CountMin256K needle DF estimate ({est}) exceeded 2 under 500k background features"
        );

        // End-to-end selector needle recall@1 with CountMin256K
        let cfg = SelectorConfig {
            df_profile: DfProfile::CountMin256K,
            ..SelectorConfig::default()
        };
        let mut sel = BuiltinMinHashSelector::with_config(cfg);
        for pid in 0..200u64 {
            let mut toks = vec![10u32, 11, 12, 13, 14, 15];
            toks.push(10_000 + pid as u32);
            sel.on_page_evicted(pid, &toks, 1.0, TierState::WarmKv, 1000 + pid as i64);
        }
        let needle_toks = [10u32, 11, 888_777, 888_778, 12, 13];
        sel.on_page_evicted_with_text(
            999,
            &needle_toks,
            Some("order_id=987654321 err_code=E_MUGEN_404"),
            1.0,
            TierState::WarmKv,
            1500,
        );
        let ranked = sel.rank_pages_with_text(
            &[10u32, 11, 888_777, 888_778],
            Some("order 987,654,321 E_MUGEN_404"),
            2000,
        );
        assert_eq!(ranked.first().map(|&(p, _)| p), Some(999));

        // F-B09: Extreme values (u32::MAX, 0) produce finite non-negative IDF
        for &(raw_df, n_docs) in &[
            (0u32, 0u64),
            (0, 1),
            (0, u64::from(u32::MAX)),
            (1, u64::from(u32::MAX)),
            (u32::MAX, u64::from(u32::MAX)),
            (u32::MAX, 100),
        ] {
            let w = idf_weight_from_df_and_n(raw_df, n_docs, 1.0);
            assert!(
                w.is_finite() && w >= 0.0,
                "F-B09: non-finite/neg IDF for df={raw_df}, n={n_docs}: {w}"
            );
            let boosted = w * NUMERIC_ANCHOR_BOOST;
            assert!(boosted.is_finite() && boosted >= 0.0);
        }
    }

    #[test]
    fn fb10_selector_df_profile_auto_switch_by_window_and_page_threshold() {
        assert_eq!(
            SelectorConfig::for_physical_window(8_192).df_profile,
            DfProfile::Auto
        );
        assert_eq!(
            SelectorConfig::for_physical_window(65_536).df_profile,
            DfProfile::CountMin256K
        );
        assert_eq!(
            SelectorConfig::for_physical_window(1_048_576).df_profile,
            DfProfile::CountMin256K
        );
        let sel_big =
            BuiltinMinHashSelector::with_config(SelectorConfig::for_physical_window(262_144));
        assert_eq!(sel_big.df_profile_active(), DfProfile::CountMin256K);
    }

    #[test]
    fn fb13_fb15_hierarchical_two_stage_o1_needle_rescue_and_linear_parity() {
        // Test 1: Full eviction parity between 2-stage hierarchical and linear scan across 5,000 pages
        let cfg = SelectorConfig {
            df_profile: DfProfile::CountMin256K,
            ..SelectorConfig::default()
        };
        let mut sel = BuiltinMinHashSelector::with_config(cfg);
        for pid in 0..5_000u64 {
            let toks = [
                100u32,
                101,
                102,
                200 + (pid % 50) as u32,
                300 + ((pid * 7) % 97) as u32,
            ];
            sel.on_page_evicted(pid, &toks, 1.0, TierState::ColdTok, 1_000 + pid as i64);
        }
        // Inject a rare order/numeric needle at page 1234
        sel.on_page_evicted_with_text(
            1_234,
            &[100, 101, 777_111, 777_222, 777_333],
            Some("invoice_id=429496729 token=MUGEN_ALPHA_99"),
            1.0,
            TierState::ColdTok,
            2_234,
        );
        // Hierarchical path (len 5000 > 4096)
        let hier = sel.rank_pages_with_text(
            &[100, 777_111, 777_222],
            Some("invoice 429,496,729 MUGEN_ALPHA_99"),
            10_000,
        );
        assert_eq!(
            hier.first().map(|&(p, _)| p),
            Some(1_234),
            "F-B13: hierarchical must recall needle Top-1"
        );

        // Compare against forced linear scan
        sel.set_hierarchical_threshold(100_000);
        let linear = sel.rank_pages_with_text(
            &[100, 777_111, 777_222],
            Some("invoice 429,496,729 MUGEN_ALPHA_99"),
            10_000,
        );
        assert_eq!(linear.first().map(|&(p, _)| p), Some(1_234));
        assert_eq!(
            hier.first().map(|&(p, _)| p),
            linear.first().map(|&(p, _)| p)
        );
    }

    #[test]
    fn fb16_fb17_resident_soa_84b_invariant_and_bounded_ram_over_50k_evictions() {
        // F-B16: PageDescriptor <= 64B, total resident SoA <= 96B (exact 84B), 2M pages < 200 MiB
        assert!(
            std::mem::size_of::<PageDescriptor>() <= 64,
            "F-B16: PageDescriptor exceeded 64B"
        );
        let resident = std::hint::black_box(RESIDENT_SOA_BYTES_PER_PAGE);
        assert!(
            resident <= 96,
            "F-B16: RESIDENT_SOA_BYTES_PER_PAGE ({resident}) > 96B"
        );
        assert_eq!(RESIDENT_SOA_BYTES_PER_PAGE, 84);
        assert!(resident * 2_000_000 < 200 * 1024 * 1024);

        // F-B17: Evicting 50,000 pages in on_disk_backed mode retains 0 raw token/feature payloads in RAM
        let cfg = SelectorConfig {
            df_profile: DfProfile::CountMin256K,
            ..SelectorConfig::default()
        };
        let mut sel = BuiltinMinHashSelector::with_config(cfg);
        sel.set_on_disk_backed(true);
        for pid in 0..50_000u64 {
            let toks = [
                10u32,
                20,
                (pid % 1024) as u32 + 100,
                (pid / 1024) as u32 + 5000,
            ];
            sel.on_page_evicted(pid, &toks, 1.0, TierState::ColdTok, 1_000 + pid as i64);
            sel.set_wal_location(pid, 8 + pid * 128, 128);
        }
        assert_eq!(sel.len(), 50_000);
        assert_eq!(
            sel.retained_aux_payload_pages(),
            0,
            "F-B17: on_disk_backed selector must retain 0 raw token/feature payloads in RAM"
        );
        assert_eq!(sel.get_wal_location(49_999), Some((8 + 49_999 * 128, 128)));
    }

    #[test]
    fn p0_checkpoint_restore_set_on_disk_preserves_compact_df_and_reevict_resets_wal() {
        let mut sel = BuiltinMinHashSelector::new();
        sel.on_page_evicted_with_text(
            0,
            &[101, 202, 303],
            Some("alpha 12345"),
            0.5,
            TierState::WarmKv,
            10,
        );
        sel.on_page_evicted_with_text(
            1,
            &[404, 505, 606],
            Some("beta 67890"),
            0.5,
            TierState::WarmKv,
            20,
        );
        sel.set_wal_location(0, 4096, 128);
        let snap = sel.export_checkpoint_snapshot();

        let mut restored =
            BuiltinMinHashSelector::from_checkpoint_snapshot(SelectorConfig::default(), snap)
                .expect("restore");
        let df_before = restored.idf_weight_of_token(101);
        assert!(df_before > 0.05);
        restored.set_on_disk_backed(true);
        assert_eq!(
            restored.idf_weight_of_token(101),
            df_before,
            "DF table must not be zero-wiped"
        );

        // Re-evict page 0 with a new token 99999: WAL location resets and new token gets DF >= 1.
        restored.on_page_evicted_with_text(
            0,
            &[99999],
            Some("gamma 99999"),
            0.7,
            TierState::WarmKv,
            30,
        );
        assert_eq!(restored.get_wal_location(0), None);
        assert!(restored.idf_weight_of_token(99999) > 0.05);
    }
}
