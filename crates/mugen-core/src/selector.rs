#![forbid(unsafe_code)]

//! Phase 3-1 zero-dependency built-in page selector.

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

use crate::types::{MountCandidate, PageId, TierState, TokenId};

pub const MINHASH_SKETCHES: usize = 4;

const MINHASH_SEEDS: [u64; MINHASH_SKETCHES] = [
    0x9E37_79B9_7F4A_7C15,
    0xBF58_476D_1CE4_E5B9,
    0x94D0_49BB_1331_11EB,
    0xD6E8_FEB8_6659_FD93,
];

const BLOOM_SEED_A: u64 = 0x517C_C1B7_2722_0A95;
const BLOOM_SEED_B: u64 = 0x2545_F491_4F6C_DD1D;
const BIGRAM_MIX_SEED: u64 = 0xA076_1D64_78BD_642F;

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
fn mix_bigram(prev_hash: u64, curr_hash: u64) -> u64 {
    splitmix64(prev_hash.rotate_left(17) ^ curr_hash ^ BIGRAM_MIX_SEED)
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
fn update_minhash(sketches: &mut [u64; MINHASH_SKETCHES], shingle_hash: u64) {
    for (slot, &seed) in sketches.iter_mut().zip(MINHASH_SEEDS.iter()) {
        let permuted = splitmix64(shingle_hash ^ seed);
        if permuted < *slot {
            *slot = permuted;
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
            let p_bg = splitmix64(bg ^ MINHASH_SEEDS[0]);
            if p_bg < min_val {
                min_val = p_bg;
            }
        }
        prev_hash = Some(h);
    }
    min_val
}

fn compute_sketch(
    tokens: &[TokenId],
    stop_tokens: &HashSet<TokenId>,
    collapse_adjacent_duplicates: bool,
) -> (WideBloom, [u64; MINHASH_SKETCHES]) {
    let mut bloom = WideBloom::default();
    let mut sketches = [u64::MAX; MINHASH_SKETCHES];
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
        insert_bloom(&mut bloom, h);
        update_minhash(&mut sketches, h);

        if let Some(ph) = prev_hash {
            let bg = mix_bigram(ph, h);
            insert_bloom(&mut bloom, bg);
            update_minhash(&mut sketches, bg);
        }

        prev_tok = Some(tok);
        prev_hash = Some(h);
    }

    (bloom, sketches)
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

#[derive(Clone, Debug, Default)]
pub struct BuiltinMinHashSelector {
    config: SelectorConfig,
    descriptors: Vec<PageDescriptor>,
    wide_filters: HashMap<PageId, WideBloom>,
    page_ids: Vec<PageId>,
    index: HashMap<PageId, usize>,
    cold_tokens: HashMap<PageId, Vec<TokenId>>,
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
            ..Self::default()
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

    #[inline]
    fn score_descriptor(
        &self,
        desc: &PageDescriptor,
        bloom_overlap: f32,
        query_minhash: &[u64; MINHASH_SKETCHES],
        now_unix_ts: i64,
    ) -> Option<f32> {
        if !bloom_overlap.is_finite() || bloom_overlap < self.config.min_bloom_overlap {
            return None;
        }

        let mut mh_matches = 0u32;
        for (a, b) in desc.minhash.iter().zip(query_minhash.iter()) {
            if a == b {
                mh_matches += 1;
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

        if !score.is_finite() || score < self.config.min_score {
            return None;
        }
        Some(score)
    }

    /// Keep identities through scoring, even for cold pages and pages below
    /// the selection cutoff. Only materialize tokens for accepted plans.
    pub fn rank_pages(&self, query_tokens: &[TokenId], now_unix_ts: i64) -> Vec<(PageId, f32)> {
        if self.descriptors.is_empty() || query_tokens.is_empty() {
            return Vec::new();
        }

        let (query_bloom, query_minhash) = compute_sketch(
            query_tokens,
            &self.config.stop_tokens,
            self.config.collapse_adjacent_duplicates,
        );
        let query_bloom_pop: u32 = query_bloom.iter().map(|w| w.count_ones()).sum();
        if query_bloom_pop == 0 {
            return Vec::new();
        }
        let folded = query_bloom.iter().fold(0, |acc, word| acc | word);

        let mut scored: Vec<(usize, f32)> = Vec::new();
        for (idx, desc) in self.descriptors.iter().enumerate() {
            let overlap = if let Some(filter) = self.wide_filters.get(&self.page_ids[idx]) {
                let hits: u32 = filter
                    .iter()
                    .zip(&query_bloom)
                    .map(|(page, query)| (page & query).count_ones())
                    .sum();
                hits as f32 / query_bloom_pop as f32
            } else {
                (desc.bloom64 & folded).count_ones() as f32 / folded.count_ones() as f32
            };
            if let Some(score) = self.score_descriptor(desc, overlap, &query_minhash, now_unix_ts) {
                scored.push((idx, score));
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
        let (bloom, minhash) = compute_sketch(
            tokens,
            &self.config.stop_tokens,
            self.config.collapse_adjacent_duplicates,
        );
        let bloom64 = bloom.iter().fold(0, |acc, word| acc | word);
        if tokens.len() > 64 {
            self.wide_filters.insert(page_id, bloom);
        } else {
            self.wide_filters.remove(&page_id);
        }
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

        // Falsification F05: always replace or purge stale cold_tokens on re-eviction
        if tier == TierState::ColdTok && self.config.emit_synth_for_cold {
            self.cold_tokens.insert(page_id, tokens.to_vec());
        } else {
            self.cold_tokens.remove(&page_id);
        }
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
    fn saturated_pages_still_rank_matching_phrases_above_recent_noise() {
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
        // Falsification F05 regression test
        let now_ts = 1_700_000_000;
        let old_toks = vec![10, 11, 12];
        let new_toks = vec![201, 202, 203, 204];
        let mut selector = BuiltinMinHashSelector::new();
        selector.on_page_evicted(7, &old_toks, 1.0, TierState::ColdTok, now_ts - 10);
        // Re-evict same page_id with fresh tokens as ColdTok -> must replace stale old_toks!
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
}
