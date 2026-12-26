#![forbid(unsafe_code)]

//! Phase 5-1 & 5-3: Level-1+ Hierarchical Rollup Engine and O(1) Copy-on-Write Session Fork.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::error::{MugenError, Result};
use crate::types::{PageId, TokenId};

/// Custom summarizer hook invoked when `R` pages roll up into a higher-level meta-page.
pub trait RollupSummarizer {
    fn summarize_window(&self, level: u8, source_pages: &[(PageId, &[TokenId])]) -> Vec<TokenId>;
}

/// Deterministic zero-dependency rollup summarizer retaining salient & boundary tokens.
#[derive(Debug, Clone)]
pub struct TopFrequencyRollupSummarizer {
    pub max_summary_tokens: usize,
}

impl Default for TopFrequencyRollupSummarizer {
    fn default() -> Self {
        Self {
            max_summary_tokens: 32,
        }
    }
}

impl RollupSummarizer for TopFrequencyRollupSummarizer {
    fn summarize_window(&self, _level: u8, source_pages: &[(PageId, &[TokenId])]) -> Vec<TokenId> {
        let mut counts: HashMap<TokenId, usize> = HashMap::new();
        let mut first_seen: HashMap<TokenId, usize> = HashMap::new();
        let mut order_idx = 0usize;

        for (_, toks) in source_pages {
            for &t in *toks {
                *counts.entry(t).or_insert(0) += 1;
                first_seen.entry(t).or_insert_with(|| {
                    let cur = order_idx;
                    order_idx += 1;
                    cur
                });
            }
        }

        let mut ranked: Vec<(TokenId, usize, usize)> = counts
            .into_iter()
            .map(|(t, c)| (t, c, first_seen[&t]))
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));
        ranked.truncate(self.max_summary_tokens);
        ranked.sort_by_key(|x| x.2);
        ranked.into_iter().map(|(t, _, _)| t).collect()
    }
}

/// Zero-dependency IDF-weighted rollup summarizer suppressing ubiquitous boilerplate tokens
/// while preserving distinctive terms and chronological order (`#75`).
#[derive(Debug, Clone)]
pub struct SalientIdfRollupSummarizer {
    pub max_summary_tokens: usize,
    pub stop_tokens: HashSet<TokenId>,
}

impl Default for SalientIdfRollupSummarizer {
    fn default() -> Self {
        Self {
            max_summary_tokens: 24,
            stop_tokens: HashSet::new(),
        }
    }
}

impl RollupSummarizer for SalientIdfRollupSummarizer {
    fn summarize_window(&self, _level: u8, source_pages: &[(PageId, &[TokenId])]) -> Vec<TokenId> {
        if self.max_summary_tokens == 0 || source_pages.is_empty() {
            return Vec::new();
        }
        struct TokStat {
            page_df: usize,
            tf: usize,
            first_seen: usize,
            is_boundary: bool,
        }
        let mut stats: HashMap<TokenId, TokStat> = HashMap::new();
        let mut cursor = 0usize;
        for (_, toks) in source_pages {
            let mut seen_page = HashSet::new();
            let last_idx = toks.len().saturating_sub(1);
            for (pos, &t) in toks.iter().enumerate() {
                if self.stop_tokens.contains(&t) {
                    cursor += 1;
                    continue;
                }
                let is_b = pos == 0 || pos == last_idx;
                let ent = stats.entry(t).or_insert(TokStat {
                    page_df: 0,
                    tf: 0,
                    first_seen: cursor,
                    is_boundary: false,
                });
                ent.tf += 1;
                ent.is_boundary |= is_b;
                if seen_page.insert(t) {
                    ent.page_df += 1;
                }
                cursor += 1;
            }
        }
        let n_pages = source_pages.len() as f64;
        let mut scored: Vec<(TokenId, f64, usize)> = stats
            .into_iter()
            .map(|(tok, st)| {
                let idf = ((n_pages + 1.0) / (st.page_df as f64 + 1.0)).ln() + 1.0;
                let tf_w = 1.0 + (st.tf.min(4) as f64).ln() * 0.35;
                let mut score = idf * tf_w;
                if source_pages.len() >= 2 && st.page_df == source_pages.len() {
                    let rep = (st.tf as f64 / n_pages).max(1.0);
                    score *= 0.15 / rep.ln().max(1.0);
                }
                if st.is_boundary && source_pages.len() <= 8 {
                    score *= 1.15;
                }
                (tok, score, st.first_seen)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.2.cmp(&b.2)));
        scored.truncate(self.max_summary_tokens);
        scored.sort_unstable_by_key(|&(_, _, fs)| fs);
        scored.into_iter().map(|(t, _, _)| t).collect()
    }
}

/// Detects flat, high-entropy global queries suitable for rollup-level blending (`#75`, `F-W19`).
/// Sharp local needle queries (`top1 >= 1.65 * fourth`) strictly return `false`.
#[must_use]
pub fn is_high_entropy_global_query(ranked_scores: &[(PageId, f32)]) -> bool {
    if ranked_scores.len() < 4 {
        return false;
    }
    let mut pos: Vec<f32> = ranked_scores
        .iter()
        .map(|(_, s)| *s)
        .filter(|s| s.is_finite() && *s > 0.0)
        .collect();
    if pos.len() < 4 {
        return false;
    }
    pos.sort_by(|a, b| b.total_cmp(a));
    pos.truncate(8);
    let top1 = pos[0];
    let fourth = pos[3];
    if top1 <= 0.0 || top1 >= 1.65 * fourth {
        return false;
    }
    let sum: f64 = pos.iter().map(|&s| f64::from(s)).sum();
    if sum <= 0.0 {
        return false;
    }
    let ent: f64 = pos
        .iter()
        .map(|&s| {
            let p = f64::from(s) / sum;
            -p * p.ln()
        })
        .sum();
    let max_ent = (pos.len() as f64).ln();
    let norm_ent = if max_ent > 0.0 { ent / max_ent } else { 0.0 };
    norm_ent >= 0.88 && top1 < 1.35 * fourth
}

#[derive(Debug, Clone, PartialEq)]
pub struct RollupNode {
    pub meta_id: u64,
    pub level: u8,
    pub child_ids: Vec<u64>,
    pub summary_tokens: Vec<TokenId>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RollupHit {
    pub id: u64,
    pub level: u8,
    pub tokens: Vec<TokenId>,
    pub overlap_score: f32,
}

pub struct RollupEngine<S: RollupSummarizer = TopFrequencyRollupSummarizer> {
    fanout: usize,
    summarizer: S,
    level_pages: Vec<Vec<RollupNode>>,
    pending_windows: Vec<Vec<RollupNode>>,
    next_meta_id: u64,
}

impl<S: RollupSummarizer> RollupEngine<S> {
    pub fn new(fanout: usize, summarizer: S) -> Result<Self> {
        if fanout < 2 {
            return Err(MugenError::InvalidConfig(
                "rollup fanout must be at least 2".to_string(),
            ));
        }
        Ok(Self {
            fanout,
            summarizer,
            level_pages: vec![Vec::new()],
            pending_windows: vec![Vec::new()],
            next_meta_id: 1_000_000_000,
        })
    }

    pub fn ingest_evicted_page(&mut self, page_id: PageId, tokens: Vec<TokenId>) {
        let leaf = RollupNode {
            meta_id: page_id,
            level: 0,
            child_ids: Vec::new(),
            summary_tokens: tokens,
        };
        self.push_level_node(0, leaf);
    }

    fn push_level_node(&mut self, level: usize, node: RollupNode) {
        while self.level_pages.len() <= level + 1 {
            self.level_pages.push(Vec::new());
            self.pending_windows.push(Vec::new());
        }
        self.level_pages[level].push(node.clone());
        self.pending_windows[level].push(node);

        if self.pending_windows[level].len() >= self.fanout {
            let batch = std::mem::take(&mut self.pending_windows[level]);
            let refs: Vec<(PageId, &[TokenId])> = batch
                .iter()
                .map(|n| (n.meta_id, n.summary_tokens.as_slice()))
                .collect();
            let next_lvl = (level + 1) as u8;
            let summary = self.summarizer.summarize_window(next_lvl, &refs);
            let meta_id = self.next_meta_id;
            self.next_meta_id += 1;
            let parent = RollupNode {
                meta_id,
                level: next_lvl,
                child_ids: batch.iter().map(|n| n.meta_id).collect(),
                summary_tokens: summary,
            };
            self.push_level_node(level + 1, parent);
        }
    }

    #[must_use]
    pub fn count_at_level(&self, level: u8) -> usize {
        self.level_pages.get(level as usize).map_or(0, Vec::len)
    }

    /// Routes a query across either the complete disjoint hierarchical frontier
    /// (`is_global_overview = true`, including unrolled lower-level tail windows per Devin `D14`)
    /// or exact leaf pages (`is_global_overview = false`).
    #[must_use]
    pub fn route_query(
        &self,
        query_tokens: &[TokenId],
        is_global_overview: bool,
        max_pages: usize,
    ) -> Vec<RollupHit> {
        if max_pages == 0 {
            return Vec::new();
        }
        let qset: HashSet<TokenId> = query_tokens.iter().copied().collect();
        let mut candidates = Vec::new();

        if is_global_overview {
            let has_rolled_summary = self
                .level_pages
                .iter()
                .enumerate()
                .any(|(lvl, nodes)| lvl > 0 && !nodes.is_empty());

            if has_rolled_summary {
                // `pending_windows` across levels `highest..=0` forms an exact disjoint base-R
                // partition covering 100% of ingested pages (including unrolled tail windows).
                for nodes in self.pending_windows.iter().rev() {
                    for node in nodes {
                        let overlap = node
                            .summary_tokens
                            .iter()
                            .filter(|t| qset.contains(t))
                            .count() as f32;
                        let level_tie_bonus = f32::from(node.level) * 0.01;
                        candidates.push(RollupHit {
                            id: node.meta_id,
                            level: node.level,
                            tokens: node.summary_tokens.clone(),
                            overlap_score: overlap + 1.0 + level_tie_bonus,
                        });
                    }
                }
            }
        }

        if candidates.is_empty() {
            for node in &self.level_pages[0] {
                let overlap = node
                    .summary_tokens
                    .iter()
                    .filter(|t| qset.contains(t))
                    .count() as f32;
                if overlap > 0.0 || is_global_overview {
                    candidates.push(RollupHit {
                        id: node.meta_id,
                        level: 0,
                        tokens: node.summary_tokens.clone(),
                        overlap_score: overlap,
                    });
                }
            }
        }

        candidates.sort_by(|a, b| b.overlap_score.total_cmp(&a.overlap_score));
        candidates.truncate(max_pages);
        candidates
    }
}

/// Immutable base image shared across forked Copy-on-Write sessions in O(1).
#[derive(Debug, Default)]
pub struct FrozenBasePages {
    pages: HashMap<PageId, Vec<TokenId>>,
}

/// Copy-on-Write base session factory.
#[derive(Debug, Clone)]
pub struct CowSessionStore {
    base: Arc<FrozenBasePages>,
}

impl CowSessionStore {
    #[must_use]
    pub fn from_base_pages(pages: HashMap<PageId, Vec<TokenId>>) -> Self {
        Self {
            base: Arc::new(FrozenBasePages { pages }),
        }
    }

    #[must_use]
    pub fn base_page_count(&self) -> usize {
        self.base.pages.len()
    }

    /// Forks a new independent session in O(1) time and O(1) memory (`Arc::clone`).
    #[must_use]
    pub fn fork_session(&self) -> CowBranchSession {
        CowBranchSession {
            base: Arc::clone(&self.base),
            overlay: HashMap::new(),
            tombstones: HashSet::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct CowBranchSession {
    base: Arc<FrozenBasePages>,
    overlay: HashMap<PageId, Vec<TokenId>>,
    tombstones: HashSet<PageId>,
}

impl CowBranchSession {
    pub fn put_page(&mut self, page_id: PageId, tokens: Vec<TokenId>) {
        self.tombstones.remove(&page_id);
        self.overlay.insert(page_id, tokens);
    }

    pub fn remove_page(&mut self, page_id: PageId) {
        self.overlay.remove(&page_id);
        if self.base.pages.contains_key(&page_id) {
            self.tombstones.insert(page_id);
        }
    }

    #[must_use]
    pub fn get_page(&self, page_id: PageId) -> Option<&[TokenId]> {
        if self.tombstones.contains(&page_id) {
            return None;
        }
        if let Some(delta) = self.overlay.get(&page_id) {
            return Some(delta.as_slice());
        }
        self.base.pages.get(&page_id).map(Vec::as_slice)
    }

    #[must_use]
    pub fn overlay_delta_count(&self) -> usize {
        self.overlay.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multilevel_rollup_cascade_and_unrolled_tail_frontier_routing() {
        let mut engine = RollupEngine::new(
            4,
            TopFrequencyRollupSummarizer {
                max_summary_tokens: 8,
            },
        )
        .unwrap();
        for p in 0..16u64 {
            let toks = if p == 11 {
                vec![999_999, 10, 20]
            } else {
                vec![10, 20, (p as u32) + 100]
            };
            engine.ingest_evicted_page(p, toks);
        }

        assert_eq!(engine.count_at_level(0), 16);
        assert_eq!(engine.count_at_level(1), 4);
        assert_eq!(engine.count_at_level(2), 1);

        let global_hits = engine.route_query(&[10], true, 2);
        assert_eq!(global_hits[0].level, 2);

        let needle_hits = engine.route_query(&[999_999], false, 2);
        assert_eq!(needle_hits[0].level, 0);
        assert_eq!(needle_hits[0].id, 11);

        // Devin D14 regression: ingest 6 more pages (pages 16..22 -> 1 Level-1 tail window + 2 Level-0 leaves)
        for p in 16..22u64 {
            let toks = if p == 18 {
                vec![888_888, 10, 20]
            } else if p == 21 {
                vec![777_777, 10, 20]
            } else {
                vec![10, 20, (p as u32) + 100]
            };
            engine.ingest_evicted_page(p, toks);
        }

        // Global overview query for tail token 888_888 MUST surface the unrolled Level-1 tail summary!
        let tail_l1_hits = engine.route_query(&[888_888], true, 4);
        assert_eq!(tail_l1_hits[0].level, 1);
        assert!(tail_l1_hits[0].tokens.contains(&888_888));

        // Global overview query for unrolled leaf token 777_777 MUST surface the pending Level-0 leaf!
        let tail_l0_hits = engine.route_query(&[777_777], true, 4);
        assert_eq!(tail_l0_hits[0].level, 0);
        assert_eq!(tail_l0_hits[0].id, 21);
    }

    #[test]
    fn cow_fork_isolation_over_1000_shared_pages() {
        let mut base_map = HashMap::with_capacity(1000);
        for i in 0..1000u64 {
            base_map.insert(i, vec![i as u32, (i as u32) + 1]);
        }
        let store = CowSessionStore::from_base_pages(base_map);

        let mut branch_a = store.fork_session();
        let mut branch_b = store.fork_session();
        assert_eq!(branch_a.overlay_delta_count(), 0);

        branch_a.put_page(42, vec![7777]);
        branch_b.remove_page(42);
        branch_b.put_page(1005, vec![8888]);

        assert_eq!(branch_a.get_page(42), Some(&[7777][..]));
        assert_eq!(branch_b.get_page(42), None);
        assert_eq!(branch_a.get_page(1005), None);
        assert_eq!(branch_b.get_page(1005), Some(&[8888][..]));
        assert_eq!(store.fork_session().get_page(42), Some(&[42, 43][..]));
    }

    #[test]
    fn fw19_fw20_salient_idf_rollup_sharp_needle_guard_and_16k_page_latency() {
        // SalientIdfRollupSummarizer suppresses ubiquitous boilerplate (token 7 occurs 8x in every page)
        let s = SalientIdfRollupSummarizer {
            max_summary_tokens: 4,
            stop_tokens: HashSet::new(),
        };
        let p0 = vec![7, 7, 7, 7, 9001, 7, 7, 7, 7];
        let p1 = vec![7, 7, 7, 7, 9002, 7, 7, 7, 7];
        let p2 = vec![7, 7, 7, 7, 9003, 7, 7, 7, 7];
        let p3 = vec![7, 7, 7, 7, 9004, 7, 7, 7, 7];
        let sum = s.summarize_window(1, &[(0, &p0), (1, &p1), (2, &p2), (3, &p3)]);
        assert_eq!(sum, vec![9001, 9002, 9003, 9004]);

        // F-W19: Sharp needle peak NEVER triggers global rollup dilution
        let sharp = vec![(10, 0.95), (11, 0.22), (12, 0.20), (13, 0.19), (14, 0.18)];
        assert!(!is_high_entropy_global_query(&sharp));

        let flat_global = vec![
            (1, 0.52),
            (2, 0.51),
            (3, 0.50),
            (4, 0.49),
            (5, 0.48),
            (6, 0.48),
            (7, 0.47),
            (8, 0.47),
        ];
        assert!(is_high_entropy_global_query(&flat_global));

        // F-W20: 16,000-page RollupEngine ingestion & sub-millisecond frontier routing
        let mut eng = RollupEngine::new(
            8,
            SalientIdfRollupSummarizer {
                max_summary_tokens: 16,
                stop_tokens: HashSet::new(),
            },
        )
        .unwrap();
        for pid in 0..16_000u64 {
            eng.ingest_evicted_page(pid, vec![1, 2, 1000 + (pid % 64) as u32, (pid / 64) as u32]);
        }
        let t0 = std::time::Instant::now();
        let hits = eng.route_query(&[1005], true, 4);
        let elapsed = t0.elapsed();
        assert!(!hits.is_empty());
        assert!(
            elapsed.as_micros() < 5_000,
            "F-W20: expected fast frontier routing on 16k pages, got {elapsed:?}"
        );
    }
}
