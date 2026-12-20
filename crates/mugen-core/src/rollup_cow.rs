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
        self.tombstones.insert(page_id);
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
}
