#![forbid(unsafe_code)]

//! Phase 3-1 & Phase 7: Zero-dependency built-in page selector with 32 KiB online BM25/IDF,
//! UTF-8 3-gram & normalized numeric subword shingles, Top-M salient query normalization,
//! weighted MinHash, deterministic micro-anchors, and optional 128-bit Key SimHash fusion.

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

use crate::types::{MountCandidate, PageId, TierState, TokenId};

pub const MINHASH_SKETCHES: usize = 4;
pub const DF_BUCKETS: usize = 16_384;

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
fn bloom_contains(bloom: &WideBloom, shingle_hash: u64) -> bool {
    for seed in [BLOOM_SEED_A, BLOOM_SEED_B] {
        let hash = splitmix64(shingle_hash ^ seed) as usize;
        if (bloom[(hash >> 6) % bloom.len()] & (1u64 << (hash & 63))) == 0 {
            return false;
        }
    }
    true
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
    let w = f64::from(weight.max(0.05));
    for (slot, &seed) in sketches.iter_mut().zip(MINHASH_SEEDS.iter()) {
        let permuted = splitmix64(shingle_hash ^ seed);
        let u = ((permuted >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
        let exp_score = -u.ln() / w;
        let quantized = (exp_score * 1e12).min(u64::MAX as f64) as u64;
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

fn zero_df_table() -> Box<[u16; DF_BUCKETS]> {
    vec![0u16; DF_BUCKETS]
        .into_boxed_slice()
        .try_into()
        .expect("DF_BUCKETS exact size")
}

#[derive(Clone, Debug)]
pub struct BuiltinMinHashSelector {
    config: SelectorConfig,
    descriptors: Vec<PageDescriptor>,
    wide_filters: HashMap<PageId, WideBloom>,
    page_ids: Vec<PageId>,
    index: HashMap<PageId, usize>,
    cold_tokens: HashMap<PageId, Vec<TokenId>>,
    df_counts: Box<[u16; DF_BUCKETS]>,
    page_df_buckets: HashMap<PageId, Box<[u16]>>,
    page_features: HashMap<PageId, Box<[(u64, f32)]>>,
    page_numeric_hashes: HashMap<PageId, Box<[u64]>>,
    micro_anchors: HashMap<PageId, Box<[TokenId]>>,
    key_sketches: HashMap<PageId, [u64; 2]>,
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
        Self {
            config,
            descriptors: Vec::new(),
            wide_filters: HashMap::new(),
            page_ids: Vec::new(),
            index: HashMap::new(),
            cold_tokens: HashMap::new(),
            df_counts: zero_df_table(),
            page_df_buckets: HashMap::new(),
            page_features: HashMap::new(),
            page_numeric_hashes: HashMap::new(),
            micro_anchors: HashMap::new(),
            key_sketches: HashMap::new(),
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

    pub fn attach_cold_tokens(&mut self, page_id: PageId, tokens: Vec<TokenId>) {
        self.cold_tokens.insert(page_id, tokens);
    }

    pub fn attach_key_sketch(&mut self, page_id: PageId, sketch: [u64; 2]) {
        if sketch == [0, 0] {
            self.key_sketches.remove(&page_id);
        } else {
            self.key_sketches.insert(page_id, sketch);
        }
    }

    #[must_use]
    pub fn get_key_sketch(&self, page_id: PageId) -> Option<[u64; 2]> {
        self.key_sketches.get(&page_id).copied()
    }

    #[inline]
    fn idf_weight_of_bucket_with_n(&self, bucket: usize, n_docs: usize) -> f32 {
        if n_docs < 4 {
            return 1.0;
        }
        let df = f64::from(self.df_counts[bucket & (DF_BUCKETS - 1)]).min(n_docs as f64);
        let idf = (1.0 + ((n_docs as f64 - df).max(0.0) + 0.5) / (df + 0.5)).ln() as f32;
        idf.max(0.05).powf(self.config.idf_gamma)
    }

    #[inline]
    fn query_idf_weight_of_bucket_with_n(&self, bucket: usize, n_docs: usize) -> f32 {
        if n_docs < 4 {
            return 1.0;
        }
        let raw_df = self.df_counts[bucket & (DF_BUCKETS - 1)];
        if raw_df == 0 {
            // Features absent from 100% of evicted pages cannot match any historical page;
            // keep a minimal floor so unseen <think> tokens never crowd out df>=1 needles.
            return 0.05;
        }
        self.idf_weight_of_bucket_with_n(bucket, n_docs)
    }

    #[must_use]
    pub fn idf_weight_of_token(&self, token: TokenId) -> f32 {
        let h = hash_token(token);
        self.idf_weight_of_bucket_with_n(bucket_of_hash(h), self.descriptors.len())
    }

    #[must_use]
    pub fn extract_micro_anchor(&self, page_id: PageId, max_tokens: usize) -> Option<Vec<TokenId>> {
        if max_tokens == 0 {
            return None;
        }
        self.micro_anchors
            .get(&page_id)
            .map(|toks| toks.iter().copied().take(max_tokens).collect())
    }

    #[inline]
    fn compute_page_minhash(
        &self,
        page_id: PageId,
        fallback: &[u64; MINHASH_SKETCHES],
    ) -> [u64; MINHASH_SKETCHES] {
        let n_docs = self.descriptors.len();
        if n_docs < 4 {
            return *fallback;
        }
        let Some(feats) = self.page_features.get(&page_id) else {
            return *fallback;
        };
        let mut sketches = [u64::MAX; MINHASH_SKETCHES];
        for &(h, mult) in &**feats {
            let w = self.idf_weight_of_bucket_with_n(bucket_of_hash(h), n_docs) * mult;
            update_minhash_weighted(&mut sketches, h, w);
        }
        sketches
    }

    #[inline]
    fn score_lexical_descriptor(
        &self,
        page_id: PageId,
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
            let page_mh = self.compute_page_minhash(page_id, &desc.minhash);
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
        let mut dedup: HashMap<u64, (f32, bool)> = HashMap::with_capacity(raw_feats.len());
        let mut query_numeric = Vec::new();
        for f in raw_feats {
            let w = self.query_idf_weight_of_bucket_with_n(bucket_of_hash(f.hash), n_docs)
                * f.weight_mult;
            dedup
                .entry(f.hash)
                .and_modify(|e| {
                    if w > e.0 {
                        e.0 = w;
                    }
                    e.1 |= f.is_numeric;
                })
                .or_insert((w, f.is_numeric));
            if f.is_numeric {
                query_numeric.push(f.hash);
            }
        }
        query_numeric.sort_unstable();
        query_numeric.dedup();

        let mut query_features: Vec<(u64, f32)> =
            dedup.into_iter().map(|(h, (w, _))| (h, w)).collect();
        query_features.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let salient_cap = self.config.salient_query_cap.max(4);
        let denom: f32 = query_features
            .iter()
            .take(salient_cap)
            .map(|&(_, w)| w)
            .sum::<f32>();

        if denom <= 0.0 && active_qk.is_none() {
            return Vec::new();
        }

        let mut query_minhash = [u64::MAX; MINHASH_SKETCHES];
        let mut query_bloom64 = 0u64;
        for &(h, w) in &query_features {
            update_minhash_weighted(&mut query_minhash, h, w);
            query_bloom64 |= bloom64_bits(h);
        }

        let alpha = self.config.key_sketch_weight.clamp(0.0, 0.8);
        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(self.descriptors.len());

        for (idx, desc) in self.descriptors.iter().enumerate() {
            let page_id = self.page_ids[idx];
            let overlap = if query_features.is_empty() || denom <= 0.0 {
                0.0
            } else if let Some(filter) = self.wide_filters.get(&page_id) {
                let exact_feats = self.page_features.get(&page_id);
                let mut matched_w = 0.0_f32;
                for &(h, w) in &query_features {
                    if bloom_contains(filter, h)
                        && exact_feats.map_or(true, |ef| {
                            ef.binary_search_by_key(&h, |&(fh, _)| fh).is_ok()
                        })
                    {
                        matched_w += w;
                    }
                }
                (matched_w / denom).min(1.0)
            } else if query_bloom64 == 0 {
                0.0
            } else {
                (desc.bloom64 & query_bloom64).count_ones() as f32
                    / query_bloom64.count_ones() as f32
            };

            let key_sim = active_qk.and_then(|qk| {
                self.key_sketches
                    .get(&page_id)
                    .copied()
                    .filter(|&pk| pk != [0, 0])
                    .map(|pk| {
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
                        (0.35 * s_full + 0.65 * s_hi.max(s_lo)).clamp(0.0, 1.0)
                    })
            });

            let bypass_bloom = key_sim.is_some_and(|ks| ks > KEY_SIM_BYPASS_THRESHOLD);
            let Some(lex_score) = self.score_lexical_descriptor(
                page_id,
                desc,
                overlap,
                &query_minhash,
                now_unix_ts,
                bypass_bloom,
            ) else {
                continue;
            };

            let numeric_bonus = if !query_numeric.is_empty() {
                self.page_numeric_hashes.get(&page_id).map_or(0.0, |pnums| {
                    if query_numeric.iter().any(|h| pnums.binary_search(h).is_ok()) {
                        EXACT_NUMERIC_BONUS
                    } else {
                        0.0
                    }
                })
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

    pub fn page_candidate(&self, id: PageId, score: f32) -> Option<MountCandidate> {
        let idx = *self.index.get(&id)?;
        Some(self.to_candidate(id, self.descriptors[idx].tier, score))
    }

    #[inline]
    fn to_candidate(&self, page_id: PageId, tier: TierState, score: f32) -> MountCandidate {
        if self.config.emit_synth_for_cold && tier == TierState::ColdTok {
            if let Some(tokens) = self.cold_tokens.get(&page_id) {
                return MountCandidate::SynthSpan {
                    tokens: tokens.clone(),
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
        if let Some(old_buckets) = self.page_df_buckets.remove(&page_id) {
            for &b in &*old_buckets {
                let idx = b as usize;
                self.df_counts[idx] = self.df_counts[idx].saturating_sub(1);
            }
        }

        let feats = extract_all_features(
            tokens,
            utf8_text,
            &self.config.stop_tokens,
            self.config.collapse_adjacent_duplicates,
        );

        let mut unique_buckets = Vec::with_capacity(feats.len());
        let mut unique_feats: HashMap<u64, f32> = HashMap::with_capacity(feats.len());
        let mut numeric_hashes = Vec::new();
        let mut wide = [0u64; 32];
        let mut bloom64 = 0u64;
        let mut minhash = [u64::MAX; MINHASH_SKETCHES];

        for f in &feats {
            unique_buckets.push(bucket_of_hash(f.hash) as u16);
            unique_feats
                .entry(f.hash)
                .and_modify(|m| {
                    if f.weight_mult > *m {
                        *m = f.weight_mult;
                    }
                })
                .or_insert(f.weight_mult);
            if f.is_numeric {
                numeric_hashes.push(f.hash);
            }
            insert_bloom(&mut wide, f.hash);
            bloom64 |= bloom64_bits(f.hash);
            update_minhash_weighted(&mut minhash, f.hash, f.weight_mult);
        }

        unique_buckets.sort_unstable();
        unique_buckets.dedup();
        numeric_hashes.sort_unstable();
        numeric_hashes.dedup();

        for &b in &unique_buckets {
            let idx = b as usize;
            self.df_counts[idx] = self.df_counts[idx].saturating_add(1);
        }

        let mut compact_feats: Vec<(u64, f32)> = unique_feats.into_iter().collect();
        compact_feats.sort_unstable_by_key(|&(h, _)| h);

        let desc = PageDescriptor {
            minhash,
            bloom64,
            unix_ts,
            attention_score,
            tier,
        };

        if let Some(&idx) = self.index.get(&page_id) {
            self.descriptors[idx] = desc;
        } else {
            let idx = self.descriptors.len();
            self.descriptors.push(desc);
            self.page_ids.push(page_id);
            self.index.insert(page_id, idx);
        }

        self.wide_filters.insert(page_id, wide);
        self.page_df_buckets
            .insert(page_id, unique_buckets.into_boxed_slice());
        self.page_features
            .insert(page_id, compact_feats.into_boxed_slice());

        if numeric_hashes.is_empty() {
            self.page_numeric_hashes.remove(&page_id);
        } else {
            self.page_numeric_hashes
                .insert(page_id, numeric_hashes.into_boxed_slice());
        }

        // Deterministic micro-anchor preserving first boundary token + highest-IDF tokens in chronological order.
        let anchor_cap = self.config.micro_anchor_tokens;
        if anchor_cap > 0 && !tokens.is_empty() {
            let n_docs = self.descriptors.len();
            let mut seen = HashSet::new();
            let mut unique_toks: Vec<(TokenId, usize, f32)> = Vec::new();
            for (pos, &tok) in tokens.iter().enumerate() {
                if self.config.stop_tokens.contains(&tok) {
                    continue;
                }
                if seen.insert(tok) {
                    let h = hash_token(tok);
                    let w = self.idf_weight_of_bucket_with_n(bucket_of_hash(h), n_docs);
                    unique_toks.push((tok, pos, w));
                }
            }
            if !unique_toks.is_empty() {
                let first = unique_toks[0];
                let mut rest = unique_toks[1..].to_vec();
                rest.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
                let mut chosen = Vec::with_capacity(anchor_cap.min(unique_toks.len()));
                chosen.push((first.0, first.1));
                for item in rest.into_iter().take(anchor_cap.saturating_sub(1)) {
                    chosen.push((item.0, item.1));
                }
                chosen.sort_unstable_by_key(|&(_, pos)| pos);
                self.micro_anchors.insert(
                    page_id,
                    chosen
                        .into_iter()
                        .map(|(t, _)| t)
                        .collect::<Vec<_>>()
                        .into_boxed_slice(),
                );
            }
        }

        if tier == TierState::ColdTok {
            self.cold_tokens.insert(page_id, tokens.to_vec());
        } else {
            self.cold_tokens.remove(&page_id);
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
}
