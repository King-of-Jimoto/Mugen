#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};

use crate::error::{MugenError, Result};
use crate::types::{MountCandidate, PageId, TokenId};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SanitizeConfig {
    pub max_candidates: usize,
    pub known_max_page_id: Option<PageId>,
    pub strict_plugin_mode: bool,
}

impl Default for SanitizeConfig {
    fn default() -> Self {
        Self {
            max_candidates: 1024,
            known_max_page_id: None,
            strict_plugin_mode: true,
        }
    }
}

pub fn sanitize_plugin_candidates(
    candidates: Vec<MountCandidate>,
    config: SanitizeConfig,
) -> Result<Vec<MountCandidate>> {
    if candidates.len() > config.max_candidates && config.strict_plugin_mode {
        return Err(MugenError::PluginFault(format!(
            "plugin returned {} candidates, exceeding limit {}",
            candidates.len(),
            config.max_candidates
        )));
    }

    let mut sanitized: Vec<MountCandidate> =
        Vec::with_capacity(candidates.len().min(config.max_candidates));
    let mut page_index: HashMap<PageId, usize> = HashMap::new();

    for candidate in candidates.into_iter().take(config.max_candidates) {
        match candidate {
            MountCandidate::RawPage { page_id, score } => {
                if !score.is_finite() {
                    if config.strict_plugin_mode {
                        return Err(MugenError::PluginFault(format!(
                            "non-finite score ({score}) for RawPage {page_id}"
                        )));
                    }
                    continue;
                }

                if let Some(max_id) = config.known_max_page_id {
                    if page_id > max_id {
                        if config.strict_plugin_mode {
                            return Err(MugenError::PluginFault(format!(
                                "RawPage {page_id} exceeds known max page id {max_id}"
                            )));
                        }
                        continue;
                    }
                }

                if let Some(&idx) = page_index.get(&page_id) {
                    if let MountCandidate::RawPage {
                        score: existing_score,
                        ..
                    } = &mut sanitized[idx]
                    {
                        if score.total_cmp(existing_score).is_gt() {
                            *existing_score = score;
                        }
                    }
                } else {
                    let idx = sanitized.len();
                    page_index.insert(page_id, idx);
                    sanitized.push(MountCandidate::RawPage { page_id, score });
                }
            }
            MountCandidate::SynthSpan { tokens, score } => {
                if !score.is_finite() {
                    if config.strict_plugin_mode {
                        return Err(MugenError::PluginFault(format!(
                            "non-finite score ({score}) for SynthSpan"
                        )));
                    }
                    continue;
                }

                if tokens.is_empty() {
                    if config.strict_plugin_mode {
                        return Err(MugenError::PluginFault(
                            "plugin returned empty SynthSpan".to_string(),
                        ));
                    }
                    continue;
                }

                sanitized.push(MountCandidate::SynthSpan { tokens, score });
            }
        }
    }

    Ok(sanitized)
}

#[derive(Debug, Clone, PartialEq)]
pub struct HybridPackPlan {
    pub raw_pages: Vec<PageId>,
    pub synth_tokens: Vec<TokenId>,
    pub total_tokens: u32,
    pub total_score: f32,
}

pub fn pack_hybrid_budget(
    candidates: &[MountCandidate],
    w_swap_tokens: u32,
    page_tokens: u16,
) -> Result<HybridPackPlan> {
    if page_tokens == 0 {
        return Err(MugenError::InvalidConfig(
            "page_tokens must be greater than 0".to_string(),
        ));
    }

    let mut best_pages: HashMap<PageId, f32> = HashMap::new();
    let mut spans: Vec<(&[TokenId], f32)> = Vec::new();

    for candidate in candidates {
        match candidate {
            MountCandidate::RawPage { page_id, score } => {
                if !score.is_finite() {
                    continue;
                }
                best_pages
                    .entry(*page_id)
                    .and_modify(|existing| {
                        if score.total_cmp(existing).is_gt() {
                            *existing = *score;
                        }
                    })
                    .or_insert(*score);
            }
            MountCandidate::SynthSpan { tokens, score } => {
                if !score.is_finite() || tokens.is_empty() {
                    continue;
                }
                spans.push((tokens.as_slice(), *score));
            }
        }
    }

    enum Ranked<'a> {
        Page(PageId, f32),
        Span(&'a [TokenId], f32),
    }

    impl Ranked<'_> {
        fn score(&self) -> f32 {
            match self {
                Self::Page(_, s) | Self::Span(_, s) => *s,
            }
        }

        fn kind_rank(&self) -> u8 {
            match self {
                Self::Page(..) => 0,
                Self::Span(..) => 1,
            }
        }
    }

    let mut ranked: Vec<Ranked<'_>> = Vec::with_capacity(best_pages.len() + spans.len());
    for (page_id, score) in best_pages {
        ranked.push(Ranked::Page(page_id, score));
    }
    for (tokens, score) in spans {
        ranked.push(Ranked::Span(tokens, score));
    }

    ranked.sort_unstable_by(|a, b| {
        b.score()
            .total_cmp(&a.score())
            .then_with(|| a.kind_rank().cmp(&b.kind_rank()))
            .then_with(|| match (a, b) {
                (Ranked::Page(pa, _), Ranked::Page(pb, _)) => pa.cmp(pb),
                (Ranked::Span(sa, _), Ranked::Span(sb, _)) => sa.len().cmp(&sb.len()),
                _ => std::cmp::Ordering::Equal,
            })
    });

    let page_cost = u32::from(page_tokens);
    let mut remaining = w_swap_tokens;
    let mut raw_pages: Vec<PageId> = Vec::new();
    let mut synth_tokens: Vec<TokenId> = Vec::new();
    let mut total_score = 0.0_f64;

    for item in ranked {
        if remaining == 0 {
            break;
        }
        match item {
            Ranked::Page(page_id, score) => {
                if page_cost <= remaining {
                    raw_pages.push(page_id);
                    remaining -= page_cost;
                    total_score += f64::from(score);
                }
            }
            Ranked::Span(tokens, score) => {
                let Ok(span_cost) = u32::try_from(tokens.len()) else {
                    continue;
                };
                if span_cost <= remaining {
                    synth_tokens.extend_from_slice(tokens);
                    remaining -= span_cost;
                    total_score += f64::from(score);
                }
            }
        }
    }

    raw_pages.sort_unstable();
    let total_tokens = w_swap_tokens - remaining;

    Ok(HybridPackPlan {
        raw_pages,
        synth_tokens,
        total_tokens,
        total_score: (total_score.clamp(f64::from(f32::MIN), f64::from(f32::MAX))) as f32,
    })
}

/// Default score delta within which a newer [`PageId`] supersedes an older page
/// during tight slot selection (`#77`, `F-W23`).
pub const DEFAULT_SUPERSESSION_TIE_EPS: f32 = 0.02;

/// Borrowed micro-anchor candidate extracted from an unmounted page (`#74`).
#[derive(Debug, Clone)]
pub struct MicroAnchorCandidate<'a> {
    pub page_id: PageId,
    pub tokens: &'a [TokenId],
    pub score: f32,
}

/// Picks the index of the highest-scoring `(PageId, f32)` candidate, breaking near-ties
/// within `tie_eps` in favor of the newest (largest) [`PageId`] (`#77`, `F-W23`).
#[must_use]
pub fn select_top_pages_with_supersession(
    ranked: &[(PageId, f32)],
    max_pages: usize,
    tie_eps: f32,
) -> Vec<(PageId, f32)> {
    if max_pages == 0 || ranked.is_empty() {
        return Vec::new();
    }
    let eps = if tie_eps.is_finite() && tie_eps >= 0.0 {
        tie_eps
    } else {
        0.0
    };
    let mut pool: Vec<(PageId, f32)> = ranked
        .iter()
        .copied()
        .filter(|(_, s)| s.is_finite())
        .collect();
    let mut out = Vec::with_capacity(max_pages.min(pool.len()));
    while out.len() < max_pages && !pool.is_empty() {
        let Some(max_s) = pool.iter().map(|(_, s)| *s).max_by(f32::total_cmp) else {
            break;
        };
        let mut best_idx = 0usize;
        let mut best_found = false;
        for (idx, &(pid, s)) in pool.iter().enumerate() {
            if (max_s - s).abs() <= eps
                && (!best_found
                    || pid > pool[best_idx].0
                    || (pid == pool[best_idx].0 && s > pool[best_idx].1))
            {
                best_idx = idx;
                best_found = true;
            }
        }
        out.push(pool.swap_remove(best_idx));
    }
    out
}

/// Packs raw pages, explicit synthesized spans, and residual micro-anchors into `w_swap_tokens`
/// with near-tie latest-page supersession (`F-W23`), chronological physical mount ordering (`F-W23`),
/// and zero self-duplication of mounted raw pages (`F-W17`, `F-W18`).
pub fn pack_hybrid_budget_with_micro_anchors(
    candidates: &[MountCandidate],
    micro_anchors: &[MicroAnchorCandidate<'_>],
    w_swap_tokens: u32,
    page_tokens: u16,
    reserve_micro_tokens: u32,
    supersession_tie_eps: f32,
) -> Result<HybridPackPlan> {
    if page_tokens == 0 {
        return Err(MugenError::InvalidConfig(
            "page_tokens must be greater than 0".to_string(),
        ));
    }
    if !supersession_tie_eps.is_finite() || supersession_tie_eps < 0.0 {
        return Err(MugenError::InvalidConfig(
            "supersession_tie_eps must be finite and non-negative".to_string(),
        ));
    }

    let page_cost = u32::from(page_tokens);
    let effective_reserve = if micro_anchors.is_empty() {
        0
    } else {
        reserve_micro_tokens.min(w_swap_tokens / 4)
    };
    let raw_budget = w_swap_tokens.saturating_sub(effective_reserve);

    let mut best_raw: HashMap<PageId, f32> = HashMap::new();
    let mut synth_candidates: Vec<(usize, f32, &[TokenId])> = Vec::new();
    for (idx, cand) in candidates.iter().enumerate() {
        match cand {
            MountCandidate::RawPage { page_id, score } => {
                if score.is_finite() {
                    best_raw
                        .entry(*page_id)
                        .and_modify(|e| {
                            if score.total_cmp(e).is_gt() {
                                *e = *score;
                            }
                        })
                        .or_insert(*score);
                }
            }
            MountCandidate::SynthSpan { tokens, score } => {
                if score.is_finite() && !tokens.is_empty() {
                    synth_candidates.push((idx, *score, tokens.as_slice()));
                }
            }
        }
    }

    let raw_pool: Vec<(PageId, f32)> = best_raw.into_iter().collect();
    let max_stage1_pages = (raw_budget / page_cost) as usize;
    let stage1_chosen =
        select_top_pages_with_supersession(&raw_pool, max_stage1_pages, supersession_tie_eps);

    let mut raw_pages: Vec<PageId> = Vec::with_capacity(stage1_chosen.len());
    let mut mounted_raw_set: HashSet<PageId> = HashSet::with_capacity(stage1_chosen.len());
    let mut used_raw_tokens = 0u32;
    let mut total_score = 0.0_f64;
    for (pid, s) in stage1_chosen {
        raw_pages.push(pid);
        mounted_raw_set.insert(pid);
        used_raw_tokens = used_raw_tokens.saturating_add(page_cost);
        total_score += f64::from(s);
    }

    let mut remaining_raw: Vec<(PageId, f32)> = raw_pool
        .into_iter()
        .filter(|(pid, _)| !mounted_raw_set.contains(pid))
        .collect();

    let mut remaining = w_swap_tokens.saturating_sub(used_raw_tokens);
    let mut synth_tokens: Vec<TokenId> = Vec::new();

    synth_candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (_, s, toks) in synth_candidates {
        let Ok(cost) = u32::try_from(toks.len()) else {
            continue;
        };
        if cost <= remaining {
            synth_tokens.extend_from_slice(toks);
            remaining -= cost;
            total_score += f64::from(s);
        }
    }

    let mut best_micro: HashMap<PageId, (f32, &[TokenId])> = HashMap::new();
    for ma in micro_anchors {
        if mounted_raw_set.contains(&ma.page_id) {
            continue;
        }
        if !ma.score.is_finite() || ma.score <= 0.0 || ma.tokens.is_empty() {
            continue;
        }
        best_micro
            .entry(ma.page_id)
            .and_modify(|e| {
                if ma.score > e.0 {
                    *e = (ma.score, ma.tokens);
                }
            })
            .or_insert((ma.score, ma.tokens));
    }

    let mut pool_micro: Vec<(PageId, f32, &[TokenId])> = best_micro
        .into_iter()
        .map(|(pid, (s, t))| (pid, s, t))
        .collect();
    let mut chosen_micro: Vec<(PageId, f32, &[TokenId])> = Vec::new();

    while remaining > 0 {
        let max_s = pool_micro
            .iter()
            .filter(|(_, _, t)| u32::try_from(t.len()).is_ok_and(|l| l <= remaining))
            .map(|(_, s, _)| *s)
            .max_by(f32::total_cmp);
        let Some(ms) = max_s else {
            break;
        };
        let mut best_idx = 0usize;
        let mut found = false;
        for (idx, &(pid, s, t)) in pool_micro.iter().enumerate() {
            let fits = u32::try_from(t.len()).is_ok_and(|l| l <= remaining);
            if fits
                && (ms - s).abs() <= supersession_tie_eps
                && (!found
                    || pid > pool_micro[best_idx].0
                    || (pid == pool_micro[best_idx].0 && s > pool_micro[best_idx].1))
            {
                best_idx = idx;
                found = true;
            }
        }
        if !found {
            break;
        }
        let picked = pool_micro.swap_remove(best_idx);
        if let Ok(cost) = u32::try_from(picked.2.len()) {
            remaining -= cost;
            total_score += f64::from(picked.1);
            chosen_micro.push(picked);
        }
    }

    if !remaining_raw.is_empty() {
        let ordered_rem = select_top_pages_with_supersession(
            &remaining_raw,
            remaining_raw.len(),
            supersession_tie_eps,
        );
        for (pid, s) in ordered_rem {
            let micro_pos = chosen_micro.iter().position(|(mpid, _, _)| *mpid == pid);
            let refund = micro_pos
                .and_then(|pos| u32::try_from(chosen_micro[pos].2.len()).ok())
                .unwrap_or(0);
            if remaining.saturating_add(refund) >= page_cost {
                if let Some(pos) = micro_pos {
                    let removed = chosen_micro.swap_remove(pos);
                    remaining = remaining.saturating_add(refund);
                    total_score -= f64::from(removed.1);
                }
                raw_pages.push(pid);
                remaining -= page_cost;
                total_score += f64::from(s);
            }
        }
        remaining_raw.clear();
    }

    chosen_micro.sort_unstable_by_key(|(pid, _, _)| *pid);
    for (_, _, toks) in chosen_micro {
        synth_tokens.extend_from_slice(toks);
    }

    raw_pages.sort_unstable();
    let total_tokens = w_swap_tokens.saturating_sub(remaining);

    Ok(HybridPackPlan {
        raw_pages,
        synth_tokens,
        total_tokens,
        total_score: (total_score.clamp(f64::from(f32::MIN), f64::from(f32::MAX))) as f32,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepackTriggerReason {
    ThinkStart,
    ThinkEnd,
    Delimiter,
    NovelIdentifier,
}

#[derive(Debug, Clone)]
pub struct StreamRepackGate {
    cooldown_tokens: u32,
    min_score_gain: f32,
    tokens_since_last_trigger: u32,
    in_think_block: bool,
    answer_started: bool,
    seen_tokens: HashSet<TokenId>,
    tag_tail: String,
}

impl StreamRepackGate {
    const THINK_OPEN: &'static str = "<think>";
    const THINK_CLOSE: &'static str = "</think>";
    const MAX_TAG_TAIL_BYTES: usize = 32;

    pub fn new(cooldown_tokens: u32, min_score_gain: f32) -> Result<Self> {
        if !min_score_gain.is_finite() || min_score_gain < 0.0 {
            return Err(MugenError::InvalidConfig(format!(
                "min_score_gain must be finite and non-negative, got {min_score_gain}"
            )));
        }

        Ok(Self {
            cooldown_tokens,
            min_score_gain,
            tokens_since_last_trigger: cooldown_tokens,
            in_think_block: false,
            answer_started: false,
            seen_tokens: HashSet::new(),
            tag_tail: String::new(),
        })
    }

    #[must_use]
    pub fn in_think_block(&self) -> bool {
        self.in_think_block
    }

    #[must_use]
    pub fn can_repack_thinking(&self) -> bool {
        self.in_think_block && !self.answer_started
    }

    /// A trigger skipped before thinking did not run a selection. Keep
    /// the next opening tag eligible, including a partially received tag.
    pub fn cancel_pre_think_cooldown(&mut self) {
        if !self.in_think_block && !self.answer_started {
            self.tokens_since_last_trigger = self.cooldown_tokens;
        }
    }

    pub fn reset_session(&mut self) {
        self.answer_started = false;
        self.tokens_since_last_trigger = self.cooldown_tokens;
        self.in_think_block = false;
        self.seen_tokens.clear();
        self.tag_tail.clear();
    }

    pub fn observe(&mut self, token: TokenId, fragment: &str) -> Option<RepackTriggerReason> {
        self.observe_filtered(token, fragment, true)
    }

    /// Observes one streamed token while optionally suppressing `NovelIdentifier` triggers
    /// (`allow_novel_identifier == false`) without losing multi-token `<think>` / `</think>`
    /// tag assembly or double-counting cooldown ticks.
    pub fn observe_filtered(
        &mut self,
        token: TokenId,
        fragment: &str,
        allow_novel_identifier: bool,
    ) -> Option<RepackTriggerReason> {
        self.tokens_since_last_trigger = self.tokens_since_last_trigger.saturating_add(1);
        let is_novel = self.seen_tokens.insert(token) && allow_novel_identifier;

        self.tag_tail.push_str(fragment);
        let think_reason = self.detect_think_boundary();
        self.trim_tag_tail();

        let reason = if let Some(r) = think_reason {
            Some(r)
        } else if contains_delimiter(fragment) {
            Some(RepackTriggerReason::Delimiter)
        } else if is_novel && is_identifier_fragment(fragment) {
            Some(RepackTriggerReason::NovelIdentifier)
        } else {
            None
        }?;

        if matches!(reason, RepackTriggerReason::ThinkEnd)
            || self.tokens_since_last_trigger >= self.cooldown_tokens
        {
            self.tokens_since_last_trigger = 0;
            Some(reason)
        } else {
            None
        }
    }

    /// Overflow-safe `f64` hysteresis comparison (`F06`).
    #[must_use]
    pub fn should_swap(&self, current_mounted_score: f32, candidate_plan_score: f32) -> bool {
        current_mounted_score.is_finite()
            && candidate_plan_score.is_finite()
            && (f64::from(candidate_plan_score) - f64::from(current_mounted_score))
                >= f64::from(self.min_score_gain)
    }

    /// Consumes only up to the end of the latest matched `<think>` / `</think>` tag so any
    /// trailing prefix of a subsequent split tag (e.g. `"></"` followed by `"think>"`) remains
    /// buffered in `self.tag_tail` (`D52-8`).
    fn detect_think_boundary(&mut self) -> Option<RepackTriggerReason> {
        let open_end = self
            .tag_tail
            .rfind(Self::THINK_OPEN)
            .map(|o| o + Self::THINK_OPEN.len());
        let close_end = self
            .tag_tail
            .rfind(Self::THINK_CLOSE)
            .map(|c| c + Self::THINK_CLOSE.len());

        // A tag in the answer must not reopen paging, even if the first
        // closing boundary fell within the trigger cooldown.
        self.answer_started |= close_end.is_some();
        match (open_end, close_end) {
            (Some(oe), Some(ce)) if oe > ce => {
                self.in_think_block = true;
                self.tag_tail.drain(..oe);
                Some(RepackTriggerReason::ThinkStart)
            }
            (Some(_), Some(ce)) => {
                self.in_think_block = false;
                self.tag_tail.drain(..ce);
                Some(RepackTriggerReason::ThinkEnd)
            }
            (Some(oe), None) => {
                self.in_think_block = true;
                self.tag_tail.drain(..oe);
                Some(RepackTriggerReason::ThinkStart)
            }
            (None, Some(ce)) => {
                self.in_think_block = false;
                self.tag_tail.drain(..ce);
                Some(RepackTriggerReason::ThinkEnd)
            }
            (None, None) => None,
        }
    }

    fn trim_tag_tail(&mut self) {
        if self.tag_tail.len() <= Self::MAX_TAG_TAIL_BYTES {
            return;
        }
        let mut cut = self.tag_tail.len() - Self::MAX_TAG_TAIL_BYTES;
        while !self.tag_tail.is_char_boundary(cut) {
            cut += 1;
        }
        self.tag_tail.drain(..cut);
    }
}

fn contains_delimiter(fragment: &str) -> bool {
    fragment
        .chars()
        .any(|c| matches!(c, '\n' | '.' | '。' | ';' | '{' | '}'))
}

fn is_identifier_fragment(fragment: &str) -> bool {
    let trimmed = fragment.trim();
    !trimmed.is_empty() && trimmed.chars().all(|c| c.is_alphanumeric() || c == '_')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_hybrid_budget_and_sanitize_and_hysteresis() {
        let candidates = vec![
            MountCandidate::RawPage {
                page_id: 42,
                score: 0.90,
            },
            MountCandidate::SynthSpan {
                tokens: vec![101, 102, 103],
                score: 0.85,
            },
            MountCandidate::RawPage {
                page_id: 7,
                score: 0.95,
            },
        ];
        let plan = pack_hybrid_budget(&candidates, 15, 4).unwrap();
        assert_eq!(plan.raw_pages, vec![7, 42]);
        assert_eq!(plan.synth_tokens, vec![101, 102, 103]);
        assert_eq!(plan.total_tokens, 11);

        assert!(sanitize_plugin_candidates(
            vec![MountCandidate::RawPage {
                page_id: 1,
                score: f32::NAN
            }],
            SanitizeConfig::default()
        )
        .is_err());

        let mut gate = StreamRepackGate::new(3, 0.25).unwrap();
        assert_eq!(gate.observe(10, "<thi"), None);
        assert_eq!(
            gate.observe(11, "nk>"),
            Some(RepackTriggerReason::ThinkStart)
        );
        assert!(gate.in_think_block());
        // Cooldown advances 1 tick per observe_filtered call and suppresses novel-id when requested
        assert_eq!(gate.observe_filtered(12, "alpha_var", false), None);
        assert_eq!(gate.observe_filtered(13, "</thi", false), None);
        assert_eq!(
            gate.observe_filtered(14, "nk>", false),
            Some(RepackTriggerReason::ThinkEnd)
        );
        assert!(!gate.in_think_block());

        // Devin D52-8: Back-to-back tag sharing boundary fragment ("<think", "></", "think>")
        // during cooldown MUST preserve trailing "</" after matching "<think>"!
        let mut boundary_gate = StreamRepackGate::new(3, 0.25).unwrap();
        assert_eq!(
            boundary_gate.observe(20, "."),
            Some(RepackTriggerReason::Delimiter)
        );
        // Tick 1 (<3): "<think"
        assert_eq!(boundary_gate.observe(21, "<think"), None);
        // Tick 2 (<3): "></" -> completes "<think>" (suppressed by cooldown) and MUST keep "</"!
        assert_eq!(boundary_gate.observe(22, "></"), None);
        assert!(boundary_gate.in_think_block());
        // Tick 3 (==3): "think>" -> combines with preserved "</" to fire ThinkEnd!
        assert_eq!(
            boundary_gate.observe(23, "think>"),
            Some(RepackTriggerReason::ThinkEnd)
        );
        assert!(!boundary_gate.in_think_block());

        assert!(!gate.should_swap(1.0, 1.10));
        assert!(gate.should_swap(1.0, 1.30));
        // Overflow safety at f32::MAX
        assert!(!gate.should_swap(f32::MAX, f32::MAX));
    }

    #[test]
    fn fw17_fw18_fw23_micro_anchor_coverage_zero_dup_and_supersession() {
        // F-W17: 24 scattered evidence pages under an 8-page (256-token) w_swap budget
        let page_tokens = 32u16;
        let w_swap_tokens = 256u32;
        let mut candidates = Vec::new();
        let mut anchor_bufs: Vec<[TokenId; 3]> = Vec::new();
        for i in 0..24u64 {
            candidates.push(MountCandidate::RawPage {
                page_id: i + 1,
                score: 1.0 - (i as f32) * 0.01,
            });
            anchor_bufs.push([1000 + i as u32, 2000 + i as u32, 3000 + i as u32]);
        }
        let micro_anchors: Vec<MicroAnchorCandidate<'_>> = anchor_bufs
            .iter()
            .enumerate()
            .map(|(i, t)| MicroAnchorCandidate {
                page_id: (i as u64) + 1,
                tokens: t.as_slice(),
                score: 1.0 - (i as f32) * 0.01,
            })
            .collect();

        let plan = pack_hybrid_budget_with_micro_anchors(
            &candidates,
            &micro_anchors,
            w_swap_tokens,
            page_tokens,
            64,
            DEFAULT_SUPERSESSION_TIE_EPS,
        )
        .unwrap();
        assert_eq!(plan.raw_pages.len(), 6);
        assert!(plan.total_tokens <= w_swap_tokens);

        // F-W18: Zero duplication of mounted RawPage IDs in synth_tokens
        for &mounted_pid in &plan.raw_pages {
            let marker = 1000 + (mounted_pid - 1) as u32;
            assert!(!plan.synth_tokens.contains(&marker));
        }
        let mut covered = plan.raw_pages.len();
        for i in 0..24u64 {
            let marker = 1000 + i as u32;
            if !plan.raw_pages.contains(&(i + 1)) && plan.synth_tokens.contains(&marker) {
                covered += 1;
            }
        }
        assert!((covered as f32) / 24.0 > 0.90);

        // F-W23: Near-tie supersession under tight 1-slot budget + chronological ordering
        let tight = vec![
            MountCandidate::RawPage {
                page_id: 10,
                score: 0.900,
            },
            MountCandidate::RawPage {
                page_id: 500,
                score: 0.892,
            },
            MountCandidate::RawPage {
                page_id: 900,
                score: 0.885,
            },
        ];
        let tight_plan = pack_hybrid_budget_with_micro_anchors(
            &tight,
            &[],
            32,
            32,
            0,
            DEFAULT_SUPERSESSION_TIE_EPS,
        )
        .unwrap();
        assert_eq!(tight_plan.raw_pages, vec![900]);

        let three_slot = pack_hybrid_budget_with_micro_anchors(
            &tight,
            &[],
            96,
            32,
            0,
            DEFAULT_SUPERSESSION_TIE_EPS,
        )
        .unwrap();
        assert_eq!(three_slot.raw_pages, vec![10, 500, 900]);

        // Falsification F-W18 Stage-3 backfill: 8 pages under 8-page budget with reserve=64
        // MUST upgrade backfilled pages to full RawPages and purge their micro-anchors (0 self-dup)!
        let eight_raw: Vec<MountCandidate> = (1..=8u64)
            .map(|pid| MountCandidate::RawPage {
                page_id: pid,
                score: 1.0 - (pid as f32) * 0.01,
            })
            .collect();
        let eight_micro: Vec<MicroAnchorCandidate<'_>> = anchor_bufs[..8]
            .iter()
            .enumerate()
            .map(|(i, t)| MicroAnchorCandidate {
                page_id: (i as u64) + 1,
                tokens: t.as_slice(),
                score: 1.0 - ((i + 1) as f32) * 0.01,
            })
            .collect();
        let upgraded_plan = pack_hybrid_budget_with_micro_anchors(
            &eight_raw,
            &eight_micro,
            256,
            32,
            64,
            DEFAULT_SUPERSESSION_TIE_EPS,
        )
        .unwrap();
        assert_eq!(upgraded_plan.raw_pages.len(), 8);
        assert!(upgraded_plan.synth_tokens.is_empty());
    }
}
