#![forbid(unsafe_code)]

//! Phase 8: 128-bit Pre-RoPE Key SimHash kernel (`splitmix64` zero-matrix hyperplane projection,
//! `RunningKeyCenter` anisotropy centering, and retrieval-band Mean / Signed-Max-Deviation dual pooling).

use std::f32::consts::PI;

/// Serialized byte length of a [`KeySimHash128`] sketch.
pub const KEY_SKETCH_BYTES: usize = 16;

/// Minimum squared L2 norm accepted for hyperplane projection (`F-W10`).
const MIN_NORM_SQ: f64 = 1e-12;

/// Orthogonal domain-separation seeds for 128-bit single-vector SimHash.
const SEED_HI: u64 = 0xD1B5_4A32_D192_ED03;
const SEED_LO: u64 = 0x94D0_49BB_1331_11EB;

/// Domain-separation seeds for dual-pooled page/query sketches.
const SEED_MEAN: u64 = 0xA24B_AED4_963E_E407;
const SEED_MAX_DEV: u64 = 0x9FB2_1C65_1E98_DF25;

/// Deterministic 64-bit mixer (`splitmix64`) with full bit avalanche.
#[inline]
#[must_use]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// 128-bit Key SimHash sketch packed as two little-endian `u64` words.
///
/// The all-zero value [`KeySimHash128::ZERO`] is reserved as an invalid/empty sentinel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KeySimHash128(pub [u64; 2]);

impl KeySimHash128 {
    /// Sentinel representing an invalid or uninitialized sketch.
    pub const ZERO: Self = Self([0, 0]);

    /// Returns `true` if the sketch is non-zero (valid).
    #[inline]
    #[must_use]
    pub fn is_valid(self) -> bool {
        self.0 != [0, 0]
    }

    /// Serializes the sketch into 16 little-endian bytes.
    #[inline]
    #[must_use]
    pub fn to_le_bytes(self) -> [u8; KEY_SKETCH_BYTES] {
        let mut out = [0u8; KEY_SKETCH_BYTES];
        out[..8].copy_from_slice(&self.0[0].to_le_bytes());
        out[8..].copy_from_slice(&self.0[1].to_le_bytes());
        out
    }

    /// Deserializes a sketch from 16 little-endian bytes.
    #[inline]
    #[must_use]
    pub fn from_le_bytes(bytes: [u8; KEY_SKETCH_BYTES]) -> Self {
        let mut w0 = [0u8; 8];
        let mut w1 = [0u8; 8];
        w0.copy_from_slice(&bytes[..8]);
        w1.copy_from_slice(&bytes[8..]);
        Self([u64::from_le_bytes(w0), u64::from_le_bytes(w1)])
    }

    /// Computes the Hamming distance (`0..=128`) between two sketches.
    #[inline]
    #[must_use]
    pub fn hamming_distance(self, other: Self) -> u32 {
        (self.0[0] ^ other.0[0]).count_ones() + (self.0[1] ^ other.0[1]).count_ones()
    }

    /// Estimates non-negative angular similarity `cos(pi * d_H / 128)`.
    ///
    /// Returns `0.0` if either sketch is invalid ([`Self::ZERO`]).
    #[inline]
    #[must_use]
    pub fn angular_similarity(self, other: Self) -> f32 {
        if !self.is_valid() || !other.is_valid() {
            return 0.0;
        }
        let d_h = self.hamming_distance(other);
        (PI * (d_h as f32) / 128.0).cos().max(0.0)
    }
}

/// Free-function wrapper for [`KeySimHash128::angular_similarity`].
#[inline]
#[must_use]
pub fn angular_similarity(a: KeySimHash128, b: KeySimHash128) -> f32 {
    a.angular_similarity(b)
}

/// Estimates non-negative angular similarity over a 64-bit sketch half.
#[inline]
#[must_use]
fn angular_similarity_64(a: u64, b: u64) -> f32 {
    if a == 0 || b == 0 {
        return 0.0;
    }
    let d_h = (a ^ b).count_ones();
    (PI * (d_h as f32) / 64.0).cos().max(0.0)
}

/// Online running mean accumulator to center anisotropic Key vectors (`F-W09`).
#[derive(Debug, Clone, Default)]
pub struct RunningKeyCenter {
    dim: usize,
    count: u64,
    mean: Vec<f32>,
}

impl RunningKeyCenter {
    /// Creates an empty running mean accumulator.
    #[must_use]
    pub fn new() -> Self {
        Self {
            dim: 0,
            count: 0,
            mean: Vec::new(),
        }
    }

    /// Incorporates a vector into the running mean.
    ///
    /// Empty slices, vectors containing non-finite values, or vectors whose
    /// length disagrees with previously observed vectors are safely ignored.
    pub fn observe(&mut self, vec: &[f32]) {
        if vec.is_empty() || !vec.iter().all(|v| v.is_finite()) {
            return;
        }
        if self.count == 0 {
            self.dim = vec.len();
            self.mean = vec.to_vec();
            self.count = 1;
            return;
        }
        if vec.len() != self.dim {
            return;
        }
        self.count += 1;
        let inv_n = 1.0 / (self.count as f64);
        for (m, &x) in self.mean.iter_mut().zip(vec.iter()) {
            let cur = f64::from(*m);
            let updated = cur + (f64::from(x) - cur) * inv_n;
            *m = updated as f32;
        }
    }

    /// Returns the current mean vector, or `None` if no valid vector was observed.
    #[inline]
    #[must_use]
    pub fn mean(&self) -> Option<&[f32]> {
        if self.count > 0 {
            Some(&self.mean)
        } else {
            None
        }
    }

    /// Returns the number of valid vectors incorporated so far.
    #[inline]
    #[must_use]
    pub fn count(&self) -> u64 {
        self.count
    }
}

/// Projects `vec` onto 64 deterministic Rademacher hyperplanes derived on the
/// fly from `splitmix64` (`#70`, `F-W09`, `F-W10`), allocating zero matrix memory.
#[must_use]
pub fn project_vector_64(
    vec: &[f32],
    mean_center: Option<&[f32]>,
    domain_seed: u64,
) -> Option<u64> {
    if vec.is_empty() {
        return None;
    }

    let mut acc = [0.0f64; 64];
    let mut norm_sq = 0.0f64;

    for (d, &x) in vec.iter().enumerate() {
        if !x.is_finite() {
            return None;
        }
        let mu = mean_center.and_then(|m| m.get(d)).copied().unwrap_or(0.0);
        if !mu.is_finite() {
            return None;
        }
        let c = f64::from(x) - f64::from(mu);
        if !c.is_finite() {
            return None;
        }
        norm_sq += c * c;
        if c == 0.0 {
            continue;
        }

        let signs = splitmix64(domain_seed ^ (d as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for (bit, slot) in acc.iter_mut().enumerate() {
            if ((signs >> bit) & 1) != 0 {
                *slot += c;
            } else {
                *slot -= c;
            }
        }
    }

    if !norm_sq.is_finite() || norm_sq <= MIN_NORM_SQ {
        return None;
    }

    let mut bits = 0u64;
    for (bit, &sum) in acc.iter().enumerate() {
        if sum >= 0.0 {
            bits |= 1u64 << bit;
        }
    }
    if bits == 0 {
        bits = 1;
    }
    Some(bits)
}

/// Projects `vec` into a 128-bit [`KeySimHash128`] using two orthogonal domain seeds.
#[must_use]
pub fn project_vector_128(vec: &[f32], mean_center: Option<&[f32]>) -> Option<KeySimHash128> {
    let hi = project_vector_64(vec, mean_center, SEED_HI)?;
    let lo = project_vector_64(vec, mean_center, SEED_LO)?;
    Some(KeySimHash128([hi, lo]))
}

/// Selects up to 4 evenly spaced retrieval-band layers in `[n_layer / 3, (3 * n_layer) / 4]` inclusive (`#71`).
#[must_use]
pub fn select_retrieval_layers(n_layer: u16) -> Vec<u16> {
    if n_layer == 0 {
        return Vec::new();
    }
    if n_layer <= 4 {
        return (0..n_layer).collect();
    }

    let lo = usize::from(n_layer / 3);
    let hi = (3 * usize::from(n_layer)) / 4;
    if hi <= lo {
        return vec![lo as u16];
    }

    let span = hi - lo;
    let mut layers = Vec::with_capacity(4);
    for i in 0..4usize {
        let layer = (lo + (i * span) / 3) as u16;
        if layers.last().copied() != Some(layer) {
            layers.push(layer);
        }
    }
    layers
}

/// Computes a dual-pooled 128-bit sketch for a page of token Key vectors (`#71`, `F-W11`).
#[must_use]
pub fn compute_dual_pooled_page_sketch(
    token_keys: &[&[f32]],
    mean_center: Option<&[f32]>,
) -> Option<KeySimHash128> {
    if token_keys.is_empty() {
        return None;
    }
    let dim = token_keys[0].len();
    if dim == 0 {
        return None;
    }

    let mut mean_acc = vec![0.0f64; dim];
    for tok in token_keys {
        if tok.len() != dim {
            return None;
        }
        for (d, &x) in tok.iter().enumerate() {
            if !x.is_finite() {
                return None;
            }
            mean_acc[d] += f64::from(x);
        }
    }
    if let Some(mc) = mean_center {
        if mc.iter().take(dim).any(|v| !v.is_finite()) {
            return None;
        }
    }

    let inv_t = 1.0 / (token_keys.len() as f64);
    let mean_vec: Vec<f32> = mean_acc.into_iter().map(|s| (s * inv_t) as f32).collect();
    let use_self_center = mean_center.is_none() && token_keys.len() >= 2;

    let mut max_dev_vec = vec![0.0f32; dim];
    let mut max_abs_dev = vec![-1.0f32; dim];
    for tok in token_keys {
        for (d, &x) in tok.iter().enumerate() {
            let mu = mean_center
                .and_then(|m| m.get(d))
                .copied()
                .unwrap_or(if use_self_center { mean_vec[d] } else { 0.0 });
            let dev_f64 =
                (f64::from(x) - f64::from(mu)).clamp(-f64::from(f32::MAX), f64::from(f32::MAX));
            let dev = dev_f64 as f32;
            let abs_dev = dev.abs();
            if abs_dev > max_abs_dev[d] {
                max_abs_dev[d] = abs_dev;
                max_dev_vec[d] = dev;
            }
        }
    }

    let hi_64 = project_vector_64(&mean_vec, mean_center, SEED_MEAN);
    let lo_64 = project_vector_64(&max_dev_vec, None, SEED_MAX_DEV);

    match (hi_64, lo_64) {
        (Some(hi), Some(lo)) => Some(KeySimHash128([hi, lo])),
        (Some(hi), None) => Some(KeySimHash128([hi, 0])),
        (None, Some(lo)) => Some(KeySimHash128([0, lo])),
        (None, None) => None,
    }
}

/// Computes a matching dual-pooled probe sketch from a flattened query Key buffer.
#[must_use]
pub fn compute_query_probe_sketch(
    query_keys_flat: &[f32],
    per_tok_dim: usize,
    mean_center: Option<&[f32]>,
) -> Option<KeySimHash128> {
    if per_tok_dim == 0
        || query_keys_flat.len() < per_tok_dim
        || query_keys_flat.len() % per_tok_dim != 0
    {
        return None;
    }
    let tokens: Vec<&[f32]> = query_keys_flat.chunks_exact(per_tok_dim).collect();
    compute_dual_pooled_page_sketch(&tokens, mean_center)
}

/// Computes needle-focused similarity between a dual-pooled query sketch and page sketch.
#[inline]
#[must_use]
pub fn needle_focused_similarity(query: KeySimHash128, page: KeySimHash128) -> f32 {
    if !query.is_valid() || !page.is_valid() {
        return 0.0;
    }
    let sim_full = query.angular_similarity(page);
    let sim_mean = angular_similarity_64(query.0[0], page.0[0]);
    let sim_max_dev = angular_similarity_64(query.0[1], page.0[1]);
    (0.35 * sim_full + 0.65 * sim_mean.max(sim_max_dev)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    struct TestRng(u64);

    impl TestRng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            splitmix64(self.0)
        }

        fn next_f32(&mut self) -> f32 {
            let bits = (self.next_u64() >> 40) as u32;
            let unit = (bits as f32) / ((1u32 << 24) as f32);
            unit * 2.0 - 1.0
        }
    }

    fn exact_cosine(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = f64::from(x);
            let yf = f64::from(y);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        let denom = (na * nb).sqrt();
        if denom <= 1e-12 {
            0.0
        } else {
            (dot / denom) as f32
        }
    }

    fn ranks(values: &[f32]) -> Vec<f64> {
        let mut idx: Vec<usize> = (0..values.len()).collect();
        idx.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
        let mut out = vec![0.0f64; values.len()];
        let mut i = 0;
        while i < idx.len() {
            let mut j = i + 1;
            while j < idx.len() && (values[idx[j]] - values[idx[i]]).abs() < 1e-12 {
                j += 1;
            }
            let avg_rank = 0.5 * ((i + j - 1) as f64);
            for k in i..j {
                out[idx[k]] = avg_rank;
            }
            i = j;
        }
        out
    }

    fn spearman(xs: &[f32], ys: &[f32]) -> f64 {
        let rx = ranks(xs);
        let ry = ranks(ys);
        let n = rx.len() as f64;
        let mx: f64 = rx.iter().sum::<f64>() / n;
        let my: f64 = ry.iter().sum::<f64>() / n;
        let mut num = 0.0f64;
        let mut dx = 0.0f64;
        let mut dy = 0.0f64;
        for (a, b) in rx.iter().zip(ry.iter()) {
            let ca = a - mx;
            let cb = b - my;
            num += ca * cb;
            dx += ca * ca;
            dy += cb * cb;
        }
        num / (dx * dy).sqrt()
    }

    #[test]
    fn fw09_anisotropic_centering_preserves_rank_correlation() {
        const DIM: usize = 128;
        const N_VECS: usize = 48;
        let mut rng = TestRng(0xCAFE_BABE_1234_5678);
        let bias: Vec<f32> = (0..DIM).map(|_| rng.next_f32() * 10.0).collect();

        let anchor_sig: Vec<f32> = (0..DIM).map(|_| rng.next_f32()).collect();
        let mut center = RunningKeyCenter::new();
        let mut vecs = Vec::with_capacity(N_VECS);
        // Sample background distribution so RunningKeyCenter learns the 10x anisotropic bias,
        // and generate graded query-key similarities alpha in [0, 1] buried under the 10x bias.
        for _ in 0..64 {
            let bg: Vec<f32> = (0..DIM).map(|d| bias[d] + rng.next_f32()).collect();
            center.observe(&bg);
        }
        let v0: Vec<f32> = (0..DIM).map(|d| bias[d] + anchor_sig[d]).collect();
        center.observe(&v0);
        vecs.push(v0);
        for i in 1..N_VECS {
            let alpha = (i as f32) / ((N_VECS - 1) as f32);
            let beta = (1.0 - alpha * alpha).max(0.0).sqrt();
            let v: Vec<f32> = (0..DIM)
                .map(|d| bias[d] + alpha * anchor_sig[d] + beta * rng.next_f32())
                .collect();
            center.observe(&v);
            vecs.push(v);
        }
        assert_eq!(center.count(), (64 + N_VECS) as u64);
        let mean = center.mean().expect("mean must exist");

        let uncentered_hashes: Vec<KeySimHash128> = vecs
            .iter()
            .map(|v| project_vector_128(v, None).expect("valid"))
            .collect();
        let avg_uncentered_dist: f64 = uncentered_hashes[1..]
            .iter()
            .map(|h| f64::from(uncentered_hashes[0].hamming_distance(*h)))
            .sum::<f64>()
            / ((N_VECS - 1) as f64);

        let centered_hashes: Vec<KeySimHash128> = vecs
            .iter()
            .map(|v| project_vector_128(v, Some(mean)).expect("valid"))
            .collect();
        let avg_centered_dist: f64 = centered_hashes[1..]
            .iter()
            .map(|h| f64::from(centered_hashes[0].hamming_distance(*h)))
            .sum::<f64>()
            / ((N_VECS - 1) as f64);
        assert!(
            avg_centered_dist > avg_uncentered_dist * 3.0,
            "centering must prevent bit collapse: centered={avg_centered_dist:.2} vs uncentered={avg_uncentered_dist:.2}"
        );

        let anchor_centered: Vec<f32> = vecs[0]
            .iter()
            .zip(mean.iter())
            .map(|(&x, &m)| x - m)
            .collect();

        let mut exact_sims = Vec::with_capacity(N_VECS - 1);
        let mut sketch_sims = Vec::with_capacity(N_VECS - 1);
        for i in 1..N_VECS {
            let vi_centered: Vec<f32> = vecs[i]
                .iter()
                .zip(mean.iter())
                .map(|(&x, &m)| x - m)
                .collect();
            let c = exact_cosine(&anchor_centered, &vi_centered).max(0.0);
            exact_sims.push(c);
            sketch_sims.push(angular_similarity(centered_hashes[0], centered_hashes[i]));
        }

        let rho = spearman(&exact_sims, &sketch_sims);
        assert!(
            rho > 0.85,
            "expected Spearman rho > 0.85 with RunningKeyCenter, got {rho:.4}"
        );
    }

    #[test]
    fn fw10_degenerate_and_non_finite_inputs_are_safe() {
        let zeros = [0.0f32; 16];
        let tiny = [1e-20f32; 16];
        let mut with_nan = [1.0f32; 16];
        with_nan[5] = f32::NAN;
        let mut with_inf = [1.0f32; 16];
        with_inf[3] = f32::INFINITY;
        let mut with_neg_inf = [1.0f32; 16];
        with_neg_inf[7] = f32::NEG_INFINITY;

        assert_eq!(project_vector_64(&[], None, SEED_HI), None);
        assert_eq!(project_vector_64(&zeros, None, SEED_HI), None);
        assert_eq!(project_vector_64(&tiny, None, SEED_HI), None);
        assert_eq!(project_vector_64(&with_nan, None, SEED_HI), None);
        assert_eq!(project_vector_64(&with_inf, None, SEED_HI), None);
        assert_eq!(project_vector_64(&with_neg_inf, None, SEED_HI), None);

        assert_eq!(project_vector_128(&zeros, None), None);
        assert_eq!(project_vector_128(&tiny, None), None);
        assert_eq!(project_vector_128(&with_nan, None), None);
        assert_eq!(project_vector_128(&with_inf, None), None);

        let unit = [1.0f32; 16];
        assert_eq!(project_vector_64(&unit, Some(&with_nan), SEED_HI), None);

        let valid = project_vector_128(&unit, None).expect("valid");
        assert!(valid.is_valid());
        assert!(!KeySimHash128::ZERO.is_valid());
        assert_eq!(KeySimHash128::ZERO.angular_similarity(valid), 0.0);
        assert_eq!(valid.angular_similarity(KeySimHash128::ZERO), 0.0);
        assert_eq!(needle_focused_similarity(KeySimHash128::ZERO, valid), 0.0);

        let mut center = RunningKeyCenter::new();
        center.observe(&[]);
        center.observe(&with_nan);
        center.observe(&with_inf);
        assert_eq!(center.count(), 0);
        assert_eq!(center.mean(), None);

        center.observe(&unit);
        assert_eq!(center.count(), 1);
        center.observe(&[1.0f32; 8]);
        assert_eq!(center.count(), 1);
    }

    #[test]
    fn fw11_single_needle_in_64_token_page_ranks_first() {
        const DIM: usize = 64;
        const PAGE_TOKENS: usize = 64;
        const BG_PAGES: usize = 50;
        let mut rng = TestRng(0xDEAD_BEEF_0042_0071);

        let bias: Vec<f32> = (0..DIM).map(|_| rng.next_f32() * 5.0).collect();
        let needle_dir: Vec<f32> = (0..DIM).map(|_| rng.next_f32()).collect();
        let needle_tok: Vec<f32> = (0..DIM).map(|d| bias[d] + 6.0 * needle_dir[d]).collect();

        let mut bg_pages: Vec<Vec<Vec<f32>>> = Vec::with_capacity(BG_PAGES);
        let mut center = RunningKeyCenter::new();
        for _ in 0..BG_PAGES {
            let mut page = Vec::with_capacity(PAGE_TOKENS);
            for _ in 0..PAGE_TOKENS {
                let tok: Vec<f32> = (0..DIM).map(|d| bias[d] + 0.25 * rng.next_f32()).collect();
                center.observe(&tok);
                page.push(tok);
            }
            bg_pages.push(page);
        }

        let mut needle_page: Vec<Vec<f32>> = Vec::with_capacity(PAGE_TOKENS);
        for _ in 0..(PAGE_TOKENS - 1) {
            needle_page.push((0..DIM).map(|d| bias[d] + 0.25 * rng.next_f32()).collect());
        }
        needle_page.push(needle_tok.clone());

        let mean = center.mean();
        let query_sketch =
            compute_query_probe_sketch(&needle_tok, DIM, mean).expect("query sketch must succeed");

        let needle_refs: Vec<&[f32]> = needle_page.iter().map(Vec::as_slice).collect();
        let needle_sketch = compute_dual_pooled_page_sketch(&needle_refs, mean)
            .expect("needle page sketch must succeed");
        let needle_score = needle_focused_similarity(query_sketch, needle_sketch);

        let mut max_bg_score = 0.0f32;
        for page in &bg_pages {
            let refs: Vec<&[f32]> = page.iter().map(Vec::as_slice).collect();
            let bg_sketch = compute_dual_pooled_page_sketch(&refs, mean)
                .expect("background page sketch must succeed");
            let score = needle_focused_similarity(query_sketch, bg_sketch);
            if score > max_bg_score {
                max_bg_score = score;
            }
        }

        assert!(
            needle_score > max_bg_score,
            "needle page must rank #1: needle_score={needle_score:.4} vs max_bg_score={max_bg_score:.4}"
        );
        assert!(
            needle_score > 0.6,
            "expected high needle similarity score, got {needle_score:.4}"
        );
    }

    #[test]
    fn fw12_layer_selection_roundtrip_and_latency_sanity() {
        assert!(select_retrieval_layers(0).is_empty());
        assert_eq!(select_retrieval_layers(1), vec![0]);
        assert_eq!(select_retrieval_layers(4), vec![0, 1, 2, 3]);

        let layers_32 = select_retrieval_layers(32);
        assert!(!layers_32.is_empty() && layers_32.len() <= 4);
        assert!(layers_32.iter().all(|&l| (10..=24).contains(&l)));

        let layers_80 = select_retrieval_layers(80);
        assert_eq!(layers_80.len(), 4);
        assert_eq!(layers_80.first().copied(), Some(26));
        assert_eq!(layers_80.last().copied(), Some(60));

        let sample = KeySimHash128([0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210]);
        let bytes = sample.to_le_bytes();
        assert_eq!(bytes.len(), KEY_SKETCH_BYTES);
        assert_eq!(KeySimHash128::from_le_bytes(bytes), sample);

        let other = KeySimHash128([0x1111_2222_3333_4444, 0x5555_6666_7777_8888]);
        let expected = sample.angular_similarity(other);
        let start = Instant::now();
        let mut acc = 0.0f32;
        for i in 0..100_000u64 {
            let s = KeySimHash128([sample.0[0] ^ i.wrapping_mul(0), sample.0[1]]);
            acc += black_box(s.angular_similarity(black_box(other)));
        }
        let elapsed = start.elapsed();
        assert!((acc / 100_000.0 - expected).abs() < 1e-2);
        assert!(
            elapsed.as_secs() < 5,
            "100k KeySimHash128 comparisons took unexpectedly long: {elapsed:?}"
        );
    }
}
