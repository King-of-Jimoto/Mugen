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
            seen_tokens: HashSet::new(),
            tag_tail: String::new(),
        })
    }

    #[must_use]
    pub fn in_think_block(&self) -> bool {
        self.in_think_block
    }

    pub fn reset_session(&mut self) {
        self.tokens_since_last_trigger = self.cooldown_tokens;
        self.in_think_block = false;
        self.seen_tokens.clear();
        self.tag_tail.clear();
    }

    pub fn observe(&mut self, token: TokenId, fragment: &str) -> Option<RepackTriggerReason> {
        self.tokens_since_last_trigger = self.tokens_since_last_trigger.saturating_add(1);
        let is_novel = self.seen_tokens.insert(token);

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

        if self.tokens_since_last_trigger >= self.cooldown_tokens {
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

    fn detect_think_boundary(&mut self) -> Option<RepackTriggerReason> {
        let open_pos = self.tag_tail.rfind(Self::THINK_OPEN);
        let close_pos = self.tag_tail.rfind(Self::THINK_CLOSE);

        match (open_pos, close_pos) {
            (Some(o), Some(c)) if o > c => {
                self.in_think_block = true;
                self.tag_tail.clear();
                Some(RepackTriggerReason::ThinkStart)
            }
            (Some(_), Some(_)) => {
                self.in_think_block = false;
                self.tag_tail.clear();
                Some(RepackTriggerReason::ThinkEnd)
            }
            (Some(_), None) => {
                self.in_think_block = true;
                self.tag_tail.clear();
                Some(RepackTriggerReason::ThinkStart)
            }
            (None, Some(_)) => {
                self.in_think_block = false;
                self.tag_tail.clear();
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
        assert!(!gate.should_swap(1.0, 1.10));
        assert!(gate.should_swap(1.0, 1.30));
        // Overflow safety at f32::MAX
        assert!(!gate.should_swap(f32::MAX, f32::MAX));
    }
}
