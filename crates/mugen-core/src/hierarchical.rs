#![forbid(unsafe_code)]

//! Phase 20: Two-stage hierarchical selector index (`#132`, `#133`, `#134`, `F-B11`..`F-B15`).
//!
//! Groups 64 consecutive micro-pages into a `MacroBlockDescriptor` (4,096-bit union Bloom,
//! 8-lane exact union MinHash, `K = 4` Key SimHash medoids with outlier preservation) paired
//! with bounded `SalientAnchorPostings` for O(1) rare-needle rescue at billion-token scale.

use std::collections::HashMap;

pub const MACRO_BLOCK_PAGES: usize = 64;
pub const MACRO_WIDE_BLOOM_WORDS: usize = 64;
pub const MACRO_MINHASH_LANES: usize = 8;
pub const MACRO_KEY_MEDOIDS: usize = 4;
pub const MAX_ANCHOR_POSTING_LEN: usize = 64;
pub const SALIENT_ANCHORS_PER_PAGE: usize = 4;
pub const HIERARCHICAL_THRESHOLD_PAGES: usize = 4_096;
pub const STAGE1_TOP_MACRO_BLOCKS: usize = 64;

const MACRO_BLOOM_SEED_A: u64 = 0x517C_C1B7_2722_0A95;
const MACRO_BLOOM_SEED_B: u64 = 0x2545_F491_4F6C_DD1D;

const MACRO_MINHASH_SEEDS: [u64; MACRO_MINHASH_LANES] = [
    0x9E37_79B9_7F4A_7C15,
    0xBF58_476D_1CE4_E5B9,
    0x94D0_49BB_1331_11EB,
    0xD6E8_FEB8_6659_FD93,
    0xA076_1D64_78BD_642F,
    0xE703_7ED1_A0B4_28DB,
    0x8EBC_6AF0_9C88_C6E3,
    0xD1B5_4A32_D192_ED03,
];

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
#[must_use]
pub fn macro_bloom_positions(shingle_hash: u64) -> (u8, u64, u8, u64) {
    let ha = splitmix64(shingle_hash ^ MACRO_BLOOM_SEED_A) as usize;
    let hb = splitmix64(shingle_hash ^ MACRO_BLOOM_SEED_B) as usize;
    let w0 = ((ha >> 6) & (MACRO_WIDE_BLOOM_WORDS - 1)) as u8;
    let m0 = 1u64 << (ha & 63);
    let w1 = ((hb >> 6) & (MACRO_WIDE_BLOOM_WORDS - 1)) as u8;
    let m1 = 1u64 << (hb & 63);
    (w0, m0, w1, m1)
}

#[inline]
#[must_use]
pub fn key_sketch_hamming(a: [u64; 2], b: [u64; 2]) -> u32 {
    (a[0] ^ b[0]).count_ones() + (a[1] ^ b[1]).count_ones()
}

#[inline]
#[must_use]
pub fn key_sketch_similarity(qk: [u64; 2], pk: [u64; 2]) -> f32 {
    if qk == [0, 0] || pk == [0, 0] {
        return 0.0;
    }
    let d_full = key_sketch_hamming(qk, pk);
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
}

/// 64-page MacroBlock coarse descriptor (`#132`, `F-B11`, `F-B12`).
///
/// Memory footprint is `<= 672 B` per block (`< 21 MiB` for `30,518` blocks = `1B` tokens at 512 tok/page).
#[derive(Clone, Debug, PartialEq)]
pub struct MacroBlockDescriptor {
    pub wide_bloom: [u64; MACRO_WIDE_BLOOM_WORDS],
    pub minhash: [u64; MACRO_MINHASH_LANES],
    pub key_medoids: [[u64; 2]; MACRO_KEY_MEDOIDS],
    pub max_unix_ts: i64,
    pub max_attention_score: f32,
    pub medoid_count: u8,
}

impl Default for MacroBlockDescriptor {
    fn default() -> Self {
        Self::new()
    }
}

impl MacroBlockDescriptor {
    #[must_use]
    pub fn new() -> Self {
        Self {
            wide_bloom: [0u64; MACRO_WIDE_BLOOM_WORDS],
            minhash: [u64::MAX; MACRO_MINHASH_LANES],
            key_medoids: [[0, 0]; MACRO_KEY_MEDOIDS],
            max_unix_ts: i64::MIN,
            max_attention_score: 0.0,
            medoid_count: 0,
        }
    }

    /// Incrementally absorbs a page's shingle hashes, attention score, timestamp, and optional
    /// 128-bit Key SimHash into this MacroBlock in `O(features)` / `O(1)` medoid update.
    pub fn absorb_page(
        &mut self,
        feature_hashes: &[u64],
        attention_score: f32,
        unix_ts: i64,
        key_sketch: [u64; 2],
    ) {
        for &h in feature_hashes {
            let (w0, m0, w1, m1) = macro_bloom_positions(h);
            self.wide_bloom[w0 as usize] |= m0;
            self.wide_bloom[w1 as usize] |= m1;
            for (slot, &seed) in self.minhash.iter_mut().zip(MACRO_MINHASH_SEEDS.iter()) {
                let p = splitmix64(h ^ seed);
                if p < *slot {
                    *slot = p;
                }
            }
        }
        if attention_score.is_finite() && attention_score > self.max_attention_score {
            self.max_attention_score = attention_score;
        }
        if unix_ts > self.max_unix_ts {
            self.max_unix_ts = unix_ts;
        }
        self.absorb_key_sketch(key_sketch);
    }

    /// Maintains up to `K = 4` diverse 128-bit Key SimHash medoids via O(1) farthest-point
    /// outlier preservation so a single semantic needle in 63 noise pages is never diluted (`F-B11`).
    pub fn absorb_key_sketch(&mut self, sketch: [u64; 2]) {
        if sketch == [0, 0] {
            return;
        }
        let cnt = usize::from(self.medoid_count).min(MACRO_KEY_MEDOIDS);
        for existing in &self.key_medoids[..cnt] {
            if *existing == sketch {
                return;
            }
        }
        if cnt < MACRO_KEY_MEDOIDS {
            self.key_medoids[cnt] = sketch;
            self.medoid_count = (cnt + 1) as u8;
            return;
        }
        // All 4 medoid slots are occupied: compute min distance of `sketch` to current medoids
        // and compare against the closest existing medoid pair `(a, b)`.
        let mut d_new = u32::MAX;
        for m in &self.key_medoids {
            let d = key_sketch_hamming(sketch, *m);
            if d < d_new {
                d_new = d;
            }
        }
        let mut best_pair_dist = u32::MAX;
        let mut pair = (0usize, 1usize);
        for i in 0..MACRO_KEY_MEDOIDS {
            for j in (i + 1)..MACRO_KEY_MEDOIDS {
                let d = key_sketch_hamming(self.key_medoids[i], self.key_medoids[j]);
                if d < best_pair_dist {
                    best_pair_dist = d;
                    pair = (i, j);
                }
            }
        }
        // Replace whichever member of the closest pair is more redundant with the other medoids.
        let sum_dist = |slot: usize| -> u32 {
            (0..MACRO_KEY_MEDOIDS)
                .filter(|&k| k != slot)
                .map(|k| key_sketch_hamming(self.key_medoids[slot], self.key_medoids[k]))
                .sum()
        };
        let replace_slot = if sum_dist(pair.0) <= sum_dist(pair.1) {
            pair.0
        } else {
            pair.1
        };
        if d_new > best_pair_dist {
            self.key_medoids[replace_slot] = sketch;
        }
    }

    /// Evaluates `max_{k in 0..K} sim(query_key_sketch, medoid_k)`.
    #[inline]
    #[must_use]
    pub fn max_key_similarity(&self, query_key_sketch: [u64; 2]) -> f32 {
        let cnt = usize::from(self.medoid_count).min(MACRO_KEY_MEDOIDS);
        let mut best = 0.0_f32;
        for m in &self.key_medoids[..cnt] {
            let s = key_sketch_similarity(query_key_sketch, *m);
            if s > best {
                best = s;
            }
        }
        best
    }

    /// Computes query 8-lane MinHash signature for coarse MacroBlock overlap scoring.
    #[must_use]
    pub fn compute_query_minhash(query_hashes: &[u64]) -> [u64; MACRO_MINHASH_LANES] {
        let mut sig = [u64::MAX; MACRO_MINHASH_LANES];
        for &h in query_hashes {
            for (slot, &seed) in sig.iter_mut().zip(MACRO_MINHASH_SEEDS.iter()) {
                let p = splitmix64(h ^ seed);
                if p < *slot {
                    *slot = p;
                }
            }
        }
        sig
    }
}

/// Bounded posting bucket for `SalientAnchorPostings` (`#133`, `F-B13`, `F-B14`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AnchorPostingEntry {
    /// Active posting list holding up to `MAX_ANCHOR_POSTING_LEN` distinct `MacroBlockId`s.
    Blocks(Vec<u32>),
    /// Key exceeded `MAX_ANCHOR_POSTING_LEN` blocks and was demoted to stop-key (zero heap vec).
    Saturated,
}

/// Bounded inverted postings index for normalized numeric anchors and top-4 highest-IDF
/// shingles per page, guaranteeing O(1) single-needle rescue and bounded memory (`F-B13`, `F-B14`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SalientAnchorPostings {
    entries: HashMap<u64, AnchorPostingEntry>,
    max_posting_len: usize,
    saturated_keys: usize,
}

impl SalientAnchorPostings {
    #[must_use]
    pub fn new() -> Self {
        Self::with_max_posting_len(MAX_ANCHOR_POSTING_LEN)
    }

    #[must_use]
    pub fn with_max_posting_len(max_posting_len: usize) -> Self {
        Self {
            entries: HashMap::new(),
            max_posting_len: max_posting_len.max(1),
            saturated_keys: 0,
        }
    }

    #[inline]
    pub fn insert(&mut self, anchor_hash: u64, macro_block_id: u32) {
        match self.entries.get_mut(&anchor_hash) {
            Some(AnchorPostingEntry::Saturated) => {}
            Some(AnchorPostingEntry::Blocks(blocks)) => {
                if blocks.last() == Some(&macro_block_id) || blocks.contains(&macro_block_id) {
                    return;
                }
                if blocks.len() >= self.max_posting_len {
                    *self.entries.get_mut(&anchor_hash).expect("entry exists") =
                        AnchorPostingEntry::Saturated;
                    self.saturated_keys += 1;
                } else {
                    blocks.push(macro_block_id);
                }
            }
            None => {
                self.entries.insert(
                    anchor_hash,
                    AnchorPostingEntry::Blocks(vec![macro_block_id]),
                );
            }
        }
    }

    #[inline]
    #[must_use]
    pub fn lookup(&self, anchor_hash: u64) -> Option<&[u32]> {
        match self.entries.get(&anchor_hash) {
            Some(AnchorPostingEntry::Blocks(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[must_use]
    pub fn saturated_keys(&self) -> usize {
        self.saturated_keys
    }

    /// Exports all posting entries sorted by `anchor_hash` ascending for deterministic serialization.
    #[must_use]
    pub fn export_sorted_entries(&self) -> Vec<(u64, AnchorPostingEntry)> {
        let mut out: Vec<(u64, AnchorPostingEntry)> =
            self.entries.iter().map(|(&k, v)| (k, v.clone())).collect();
        out.sort_unstable_by_key(|(k, _)| *k);
        out
    }

    /// Rebuilds `SalientAnchorPostings` from validated checkpoint entries.
    #[must_use]
    pub fn from_entries(
        max_posting_len: usize,
        raw_entries: Vec<(u64, AnchorPostingEntry)>,
    ) -> Self {
        let mut entries = HashMap::with_capacity(raw_entries.len());
        let mut saturated_keys = 0usize;
        for (k, v) in raw_entries {
            if matches!(v, AnchorPostingEntry::Saturated) {
                saturated_keys += 1;
            }
            entries.insert(k, v);
        }
        Self {
            entries,
            max_posting_len: max_posting_len.max(1),
            saturated_keys,
        }
    }

    #[must_use]
    pub fn total_posting_elements(&self) -> usize {
        self.entries
            .values()
            .map(|e| match e {
                AnchorPostingEntry::Blocks(v) => v.len(),
                AnchorPostingEntry::Saturated => 0,
            })
            .sum()
    }

    #[must_use]
    pub fn entries(&self) -> &HashMap<u64, AnchorPostingEntry> {
        &self.entries
    }

    #[must_use]
    pub fn max_posting_len(&self) -> usize {
        self.max_posting_len
    }

    #[must_use]
    pub fn from_raw(entries: HashMap<u64, AnchorPostingEntry>, max_posting_len: usize) -> Self {
        let saturated_keys = entries
            .values()
            .filter(|e| matches!(e, AnchorPostingEntry::Saturated))
            .count();
        Self {
            entries,
            max_posting_len: max_posting_len.max(1),
            saturated_keys,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fb11_fb12_macro_block_medoid_outlier_survival_and_24mib_memory_cap() {
        // F-B12: 30,518 MacroBlocks (1B tokens at 512 tok/page) must be < 24 MiB
        let block_bytes = std::mem::size_of::<MacroBlockDescriptor>();
        let total_1b_bytes = block_bytes * 30_518;
        assert!(
            total_1b_bytes < 24 * 1024 * 1024,
            "F-B12: 30,518 MacroBlocks ({total_1b_bytes} B = {:.2} MiB) exceeded 24 MiB",
            total_1b_bytes as f64 / (1024.0 * 1024.0)
        );

        // F-B11: 63 similar noise pages + 1 zero-lexical-overlap semantic needle in one MacroBlock
        let mut mb = MacroBlockDescriptor::new();
        let noise_base = [0x0000_0000_0000_FFFFu64, 0x0000_0000_0000_FFFFu64];
        for i in 0..63u64 {
            // Perturb only 1-2 bits around noise_base
            let sk = [noise_base[0] ^ (1u64 << (i % 8)), noise_base[1]];
            mb.absorb_page(&[splitmix64(i + 1)], 1.0, 1000 + i as i64, sk);
        }
        // Semantic needle is far in Hamming space from noise_base
        let needle_sketch = [0xFFFF_FFFF_0000_0000u64, 0xFFFF_FFFF_0000_0000u64];
        mb.absorb_page(&[splitmix64(999_999)], 1.0, 2000, needle_sketch);

        let sim = mb.max_key_similarity(needle_sketch);
        assert!(
            sim > 0.99,
            "F-B11: semantic needle medoid was diluted inside 64-page MacroBlock (sim={sim})"
        );

        // Union MinHash preserves exact minimum across all 64 pages
        let needle_mh = MacroBlockDescriptor::compute_query_minhash(&[splitmix64(999_999)]);
        for (block_min, needle_min) in mb.minhash.iter().zip(needle_mh.iter()) {
            assert!(block_min <= needle_min);
        }
    }

    #[test]
    fn fb14_salient_anchor_postings_bounded_under_adversarial_corpus() {
        let mut postings = SalientAnchorPostings::new();
        let adversarial_num = splitmix64(0x1234_5678);
        for mb_id in 0..10_000u32 {
            postings.insert(adversarial_num, mb_id);
        }
        assert_eq!(postings.saturated_keys(), 1);
        assert!(postings.lookup(adversarial_num).is_none());
        assert_eq!(
            postings.total_posting_elements(),
            0,
            "F-B14: saturated high-frequency anchor must drop its posting vec"
        );
    }
}
