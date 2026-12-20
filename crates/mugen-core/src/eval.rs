#![forbid(unsafe_code)]

//! Phase 6-1 & 6-2: Long-Context Needle-in-a-Haystack Benchmark & Attention KL-Divergence Suite.

use std::time::Instant;

use crate::allocator::{ThreeZoneAllocator, Zone2StepAction};
use crate::config::MugenConfig;
use crate::error::Result;
use crate::quant::{cosine_similarity, dequantize_tensor, quantize_tensor};
use crate::rope::RopeTable;
use crate::selector::{BuiltinMinHashSelector, PageSelector};
use crate::types::{MountCandidate, PageId, QuantType, RopeStyle, TierState, TokenId};

#[derive(Debug, Clone)]
pub struct NeedleBenchmarkReport {
    pub total_logical_tokens: u64,
    pub configured_window: u32,
    pub peak_vram_slots: u32,
    pub evicted_pages: u64,
    pub planted_needles: usize,
    pub recalled_needles: usize,
    /// `None` when `planted_needles == 0` (e.g., `total_logical_tokens <= w_ring` with 0 evictions, Devin `D18`).
    pub recall_rate: Option<f32>,
    pub select_p50_us: u64,
    pub select_p99_us: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct KlEvalMetrics {
    pub quant: QuantType,
    pub kl_divergence: f64,
    pub output_cosine_sim: f32,
    pub max_abs_diff: f32,
}

/// Streams `total_logical_tokens` through a fixed physical window `W`, verifying
/// constant $O(W)$ VRAM slot bound and measuring Needle-in-a-Haystack recall.
pub fn run_needle_benchmark(
    config: &MugenConfig,
    total_logical_tokens: u64,
    n_needles: usize,
    top_k: usize,
) -> Result<NeedleBenchmarkReport> {
    let mut alloc = ThreeZoneAllocator::new(config)?;
    let mut selector = BuiltinMinHashSelector::new();
    let page_tokens = u64::from(config.geometry.page_tokens);
    let total_pages = (total_logical_tokens / page_tokens).max(1);

    let needle_count = n_needles.max(1);
    let stride = (total_pages / (needle_count as u64 + 1)).max(1);
    let mut planted: Vec<(PageId, Vec<TokenId>)> = Vec::new();
    for idx in 0..needle_count {
        let target_page = ((idx as u64 + 1) * stride).min(total_pages.saturating_sub(1));
        let base_tok = 900_000_u32 + (idx as u32) * 100;
        let needle_toks: Vec<TokenId> = (0..u32::from(config.geometry.page_tokens))
            .map(|k| base_tok + k)
            .collect();
        planted.push((target_page, needle_toks));
    }

    let mut peak_vram_slots = alloc.anchor_used();
    let mut evicted_pages = 0u64;
    let mut pushed = 0u64;
    let step_size = u32::from(config.geometry.page_tokens) * config.evict_batch_pages;

    while pushed < total_logical_tokens {
        let chunk = (total_logical_tokens - pushed).min(u64::from(step_size)) as u32;
        let actions = alloc.append_ring_tokens(chunk)?;
        for act in actions {
            if let Zone2StepAction::EvictAndShift {
                evicted_pages: batch,
                ..
            } = act
            {
                for ev in batch {
                    evicted_pages += 1;
                    let page_toks: Vec<TokenId> = if let Some((_, needle)) =
                        planted.iter().find(|(pid, _)| *pid == ev.page_id)
                    {
                        needle.clone()
                    } else {
                        let b = (ev.page_id as u32).wrapping_mul(131);
                        (0..u32::from(config.geometry.page_tokens))
                            .map(|k| b.wrapping_add(k * 7) % 500_000)
                            .collect()
                    };
                    selector.on_page_evicted(
                        ev.page_id,
                        &page_toks,
                        1.0,
                        TierState::WarmKv,
                        1_700_000_000 + ev.page_id as i64,
                    );
                }
            }
        }
        let active_slots = alloc.anchor_used() + alloc.zone1_used() + alloc.ring_used();
        peak_vram_slots = peak_vram_slots.max(active_slots);
        pushed += u64::from(chunk);
    }

    let mut eligible = 0usize;
    let mut hits = 0usize;
    let mut latencies_us = Vec::new();

    for (pid, needle_toks) in &planted {
        if *pid < evicted_pages {
            eligible += 1;
            let t0 = Instant::now();
            let cands = selector.select(needle_toks, top_k.max(1), 1_700_500_000);
            latencies_us.push(t0.elapsed().as_micros() as u64);

            let matched = cands.iter().any(|c| match c {
                MountCandidate::RawPage { page_id, .. } => page_id == pid,
                MountCandidate::SynthSpan { tokens, .. } => tokens == needle_toks,
            });
            if matched {
                hits += 1;
            }
        }
    }

    latencies_us.sort_unstable();
    let p50 = latencies_us
        .get(latencies_us.len() / 2)
        .copied()
        .unwrap_or(0);
    let p99 = latencies_us
        .get(latencies_us.len().saturating_mul(99) / 100)
        .copied()
        .unwrap_or(0);

    let recall_rate = if eligible == 0 {
        None
    } else {
        Some(hits as f32 / eligible as f32)
    };

    Ok(NeedleBenchmarkReport {
        total_logical_tokens,
        configured_window: config.total_window(),
        peak_vram_slots,
        evicted_pages,
        planted_needles: eligible,
        recalled_needles: hits,
        recall_rate,
        select_p50_us: p50,
        select_p99_us: p99,
    })
}

fn softmax(logits: &[f32]) -> Vec<f64> {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f64> = logits.iter().map(|&x| f64::from(x - max_l).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

/// Evaluates Attention Softmax KL-divergence `KL(P_full || P_quant)` and output
/// cosine similarity after Pre-RoPE block quantization + Re-RoPE remounting.
pub fn evaluate_attention_kl(
    seq_len: usize,
    head_dim: u16,
    quant: QuantType,
) -> Result<KlEvalMetrics> {
    let hd = usize::from(head_dim);
    let n_tokens = seq_len.max(4);
    let rope = RopeTable::new(
        (n_tokens as u32) + 64,
        head_dim,
        10_000.0,
        1.0,
        RopeStyle::NeoXHalfSplit,
    )?;

    let mut seed = 0x1234_5678_9ABC_DEF0_u64;
    let mut next_f32 = || -> f32 {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    };

    let mut q_vec: Vec<f32> = (0..hd).map(|_| next_f32()).collect();
    rope.apply_in_place(&mut q_vec, 1, n_tokens as u32)?;

    let k_pre_flat: Vec<f32> = (0..n_tokens * hd).map(|_| next_f32()).collect();
    let v_flat: Vec<f32> = (0..n_tokens * hd).map(|_| next_f32()).collect();

    // Reference unquantized rotated K
    let mut k_ref = k_pre_flat.clone();
    rope.apply_page_in_place(&mut k_ref, n_tokens as u16, 1, 0)?;

    // Quantized Pre-RoPE -> Dequantized -> Re-RoPE
    let k_q_bytes = quantize_tensor(&k_pre_flat, quant)?;
    let v_q_bytes = quantize_tensor(&v_flat, quant)?;
    let mut k_hat = vec![0.0f32; k_pre_flat.len()];
    let mut v_hat = vec![0.0f32; v_flat.len()];
    dequantize_tensor(&k_q_bytes, k_pre_flat.len(), quant, &mut k_hat)?;
    dequantize_tensor(&v_q_bytes, v_flat.len(), quant, &mut v_hat)?;
    rope.apply_page_in_place(&mut k_hat, n_tokens as u16, 1, 0)?;

    let scale = 1.0f32 / (hd as f32).sqrt();
    let logits_ref: Vec<f32> = k_ref
        .chunks_exact(hd)
        .map(|k| k.iter().zip(&q_vec).map(|(a, b)| a * b).sum::<f32>() * scale)
        .collect();
    let logits_hat: Vec<f32> = k_hat
        .chunks_exact(hd)
        .map(|k| k.iter().zip(&q_vec).map(|(a, b)| a * b).sum::<f32>() * scale)
        .collect();

    let p_ref = softmax(&logits_ref);
    let p_hat = softmax(&logits_hat);

    let kl: f64 = p_ref
        .iter()
        .zip(&p_hat)
        .map(|(&p, &q)| {
            if p > 1e-12 {
                p * (p / q.max(1e-12)).ln()
            } else {
                0.0
            }
        })
        .sum::<f64>()
        .max(0.0);

    let mut out_ref = vec![0.0f32; hd];
    let mut out_hat = vec![0.0f32; hd];
    for (t, (&pr, &ph)) in p_ref.iter().zip(&p_hat).enumerate() {
        let vr = &v_flat[t * hd..(t + 1) * hd];
        let vh = &v_hat[t * hd..(t + 1) * hd];
        for d in 0..hd {
            out_ref[d] += (pr as f32) * vr[d];
            out_hat[d] += (ph as f32) * vh[d];
        }
    }

    let max_abs_diff = out_ref
        .iter()
        .zip(&out_hat)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    Ok(KlEvalMetrics {
        quant,
        kl_divergence: kl,
        output_cosine_sim: cosine_similarity(&out_ref, &out_hat),
        max_abs_diff,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn needle_benchmark_constant_vram_and_full_recall() {
        let cfg = MugenConfig::default_8b_8k();
        let report = run_needle_benchmark(&cfg, 262_144, 16, 5).unwrap();
        assert!(report.peak_vram_slots <= cfg.total_window());
        assert_eq!(report.recall_rate, Some(1.0));

        // Devin D18 regression: tokens <= w_ring causes 0 evictions -> recall_rate MUST be None (not 100%)
        let no_evict = run_needle_benchmark(&cfg, 4_096, 16, 5).unwrap();
        assert_eq!(no_evict.evicted_pages, 0);
        assert_eq!(no_evict.planted_needles, 0);
        assert_eq!(no_evict.recall_rate, None);
    }

    #[test]
    fn attention_kl_pareto_ordering() {
        let fp16 = evaluate_attention_kl(64, 128, QuantType::Fp16).unwrap();
        let q8 = evaluate_attention_kl(64, 128, QuantType::Q8_0).unwrap();
        let q4 = evaluate_attention_kl(64, 128, QuantType::Q4_0).unwrap();

        assert!(fp16.kl_divergence < q8.kl_divergence);
        assert!(q8.kl_divergence < q4.kl_divergence);
        assert!(q4.output_cosine_sim > 0.99);
    }
}
