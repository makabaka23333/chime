//! `BI-12L` Surprisal Anomaly Detection & Phonetically-Constrained Bayesian Voice Homophone
//! Rescue (`clade:RFC-99` P0).
//!
//! Unifies Chime's keyboard Pinyin-to-Character noisy channel with offline voice dictation:
//! 1. Single batched Metal prefill computes per-token negative log-likelihood (`-log P_LM`) over
//!    the Pass-1 voice draft (`2–4 ms`), exposing anomalous non-words / tone-collapsed homophones
//!    even when Pass-1's own quantized softmax was overconfident.
//! 2. Extracts low-surprisal intra-utterance content words (`照片`, `电脑`, `导到`, `竖着`) for
//!    both Route-A `session_entities` / phonetic-edit-1 dynamic bridging and Pass-2 `[CTX]`.
//! 3. Rescues anomalous CJK spans via Pinyin-constrained Route-A beam search + batched
//!    right-context bidirectional `BI-12L` rescoring under a strict Bayesian acceptance gate (`zero
//!    deletion`, `zero non-phonetic fabrication`).

use std::{
    collections::{HashMap, HashSet},
    time::Instant,
};

use chime_phonetics::{FuzzyConfig, ShuangpinScheme};
use pinyin::ToPinyinMulti;
use serde::{Deserialize, Serialize};

use crate::{NeuralError, SafetensorsReranker, ScoringMode};

/// Per-token surprisal (`-log P_LM(token | left_context)`) measured by `BI-12L`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenSurprisal {
    /// Start character index in the input draft.
    pub char_start: usize,
    /// Exclusive end character index in the input draft.
    pub char_end: usize,
    /// Token UTF-8 slice from the input draft.
    pub text: String,
    /// Negative log-probability in nats (`>= 0.0`, higher = more implausible).
    pub nll: f32,
}

/// Request payload for `BI-12L` voice surprisal analysis and phonetically-constrained homophone
/// rescue.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceLmRescueRequest {
    /// Optional read-only preceding text context before this utterance.
    #[serde(default)]
    pub left_context: String,
    /// Pass-1 acoustic transcript draft to analyze and rescue.
    pub draft: String,
    /// Known entities / RAG terms / hotwords that must never be overwritten.
    #[serde(default)]
    pub protect_terms: Vec<String>,
    /// Optional wall-clock budget in milliseconds (`0` = unbounded). When set, spans are
    /// prioritized by peak surprisal and remaining spans stop cleanly once the budget expires.
    #[serde(default)]
    pub time_budget_ms: u64,
}

/// One accepted phonetically-constrained homophone edit applied by `BI-12L`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceRescueEdit {
    /// Original anomalous CJK span from Pass-1.
    pub original: String,
    /// Bayesian-optimal phonetically grounded replacement.
    pub replacement: String,
    /// Start character index in the original draft.
    pub char_start: usize,
    /// Exclusive end character index in the original draft.
    pub char_end: usize,
    /// Mean per-character NLL of changed chars before rescue.
    pub raw_mean_nll: f32,
    /// Net Bayesian log-prob gain after phonetic and tone penalties.
    pub net_gain: f32,
}

/// Output of `BI-12L` voice surprisal analysis and phonetically-constrained rescue.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VoiceLmRescueResult {
    /// Draft after applying any high-confidence phonetically-constrained edits.
    pub rescued_draft: String,
    /// Highest unresolved anomalous span mean NLL (in nats) across unprotected CJK windows.
    pub max_span_nll: f32,
    /// Unresolved anomalous CJK spans (e.g. syllable-swallow `岛国来的`) that forbid
    /// `HIGH_CONF_SKIP_PASS2` and premature `prepolish` freezing.
    pub anomalous_spans: Vec<String>,
    /// High-confidence 2–4 char CJK content words extracted from this utterance for Pass-2 `[CTX]`
    /// intra-utterance consistency.
    pub intra_entities: Vec<String>,
    /// Accepted phonetically-constrained rescue edits for flight-recorder observability.
    pub edits: Vec<VoiceRescueEdit>,
    /// Total Metal GPU + beam search wall-clock latency in milliseconds.
    pub elapsed_ms: u64,
}

// --- Calibrated Bayesian constants (`clade:RFC-99` P0) ---

/// Single-character BPE token NLL anomaly threshold (nats) — shattered non-words (`格温`, `般`,
/// `书`, `点脑`, `再`) split into 1-char BPE tokens with sharp NLL spikes.
const T_SINGLE_CHAR_TOK_ANOMALY: f32 = 6.6;
/// Multi-character in-vocabulary BPE token per-char NLL anomaly threshold (nats) — protects
/// legitimate domain/rare words (`剪枝`, `幂等`, `轮询`, `屏显`, `评审会`) while still catching
/// blatantly wrong-context 2-char words (`岛国`, `上肢`, `叨叨`, `握把`, all >= 7.5 nats/char).
const T_MULTI_CHAR_TOK_ANOMALY: f32 = 7.4;
/// 2-character window mean NLL anomaly threshold (nats).
const T_WIN2_ANOMALY: f32 = 6.6;
/// 3-character window mean NLL anomaly threshold (nats).
const T_WIN3_ANOMALY: f32 = 6.2;
/// Minimum mean NLL of the actually changed characters in `S_raw` before any replacement is
/// allowed.
const MIN_RAW_CHANGED_NLL: f32 = 6.2;
/// Minimum individual character NLL required before an exact-pinyin character may be changed,
/// preventing fluent adjacent particles (`的` -> `得`/`地`) from being swept into a span edit.
const MIN_EXACT_CHAR_NLL: f32 = 3.8;
/// Minimum individual character NLL required before a fuzzy (non-exact-pinyin) mutation is allowed.
const MIN_FUZZY_CHAR_NLL: f32 = 7.2;
/// Peak NLL required before escalating from fast exact-pinyin rescue to fuzzy ASR rescue.
const FUZZY_ESCALATION_PEAK_NLL: f32 = 8.5;
/// Base Bayesian log-prob gain margin (nats) on top of per-changed-char margin.
const ACCEPT_BASE_MARGIN: f32 = 4.5;
/// Additional Bayesian log-prob gain margin per changed character (nats).
const ACCEPT_PER_CHAR_MARGIN: f32 = 2.0;
/// Small baseline cost for changing a character even to an exact same-tone homophone (Occam's
/// razor tie-breaker favoring fewer character mutations when LM scores tie closely).
const EXACT_HOMOPHONE_PENALTY: f32 = 0.40;
/// Soft penalty per tone-only mismatch (nats) — intentionally small to counteract 4-bit F0
/// collapse.
const TONE_DIFF_PENALTY: f32 = 0.75;
/// Penalty for an ASR consonant/nasal fuzzy syllable match (e.g. `z/zh`, `an/ang`, `n/l`).
const FUZZY_SYLLABLE_PENALTY: f32 = 2.0;
/// Penalty for a close same-initial vowel slip (e.g. `zhua` <-> `zhao`).
const VOWEL_SLIP_PENALTY: f32 = 3.0;
/// Hard reject sentinel for non-phonetic substitutions.
const NON_PHONETIC_PENALTY: f32 = 100.0;
/// Maximum CJK characters in one rescued span.
const MAX_SPAN_CHARS: usize = 6;
/// Number of right-context characters included in bidirectional rescoring.
const RIGHT_CTX_CHARS: usize = 6;
/// Maximum tokens per batched Metal surprisal prefill chunk (`plen + chunk <= 220 < 256`).
const SURPRISAL_CHUNK_TOKENS: usize = 136;
/// Overlap tokens carried into subsequent chunks as local left context.
const SURPRISAL_CHUNK_OVERLAP: usize = 48;
/// Maximum anomalous spans rescued per utterance to bound worst-case latency.
const MAX_RESCUE_SPANS: usize = 8;

const FUNCTION_WORD_STOPLIST: &[&str] = &[
    "的是",
    "没有",
    "可以",
    "但是",
    "如果",
    "这个",
    "那个",
    "就是",
    "而且",
    "那么",
    "这种",
    "怎么",
    "办法",
    "已经",
    "一个",
    "现在",
    "之后",
    "时候",
    "因为",
    "所以",
    "应该",
    "需要",
    "然后",
    "还是",
    "不是",
    "自己",
    "我们",
    "你们",
    "他们",
    "它们",
    "它是",
    "这是",
    "那是",
    "什么",
    "的话",
    "一样",
    "一下",
    "一点",
    "一些",
    "的话",
    "这里",
    "那里",
    "这样",
    "那样",
    "比较",
    "非常",
    "其实",
    "可能",
    "觉得",
    "知道",
    "看看",
    "好好",
    "直接",
    "完全",
    "或者",
    "虽然",
    "不过",
    "只要",
    "只有",
    "如果说",
    "没有办法",
    "是怎么",
    "为什么",
];

const TRAILING_MODAL_PARTICLES: &[char] = &['啊', '呢', '吧', '嘛', '啦', '哦', '呀', '哈', '喔'];

#[inline]
fn is_cjk(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
}

/// Returns all `(toneless_pinyin, tone_num)` readings for a CJK character (`tone_num` in `1..=5`,
/// `5` = neutral/unknown). Deduplicates identical readings while preserving primary reading first.
fn char_pinyin_readings(ch: char) -> Vec<(String, u8)> {
    let Some(multi) = ch.to_pinyin_multi() else {
        return Vec::new();
    };
    let mut out: Vec<(String, u8)> = Vec::new();
    for py in multi {
        let plain = py.plain().to_ascii_lowercase().replace('ü', "v");
        if plain.is_empty() || !plain.is_ascii() {
            continue;
        }
        let numbered = py.with_tone_num_end();
        let tone = numbered
            .bytes()
            .last()
            .and_then(|b| b.is_ascii_digit().then_some(b - b'0'))
            .unwrap_or(5);
        if !out.iter().any(|(p, t)| p == &plain && *t == tone) {
            out.push((plain, tone));
        }
    }
    out
}

/// Splits a toneless Mandarin pinyin syllable into `(initial, final)`.
fn split_pinyin_syllable(py: &str) -> (&str, &str) {
    for ini in ["zh", "ch", "sh"] {
        if let Some(rest) = py.strip_prefix(ini) {
            return (ini, rest);
        }
    }
    for ini in [
        "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r", "z", "c", "s",
        "y", "w",
    ] {
        if let Some(rest) = py.strip_prefix(ini) {
            return (ini, rest);
        }
    }
    ("", py)
}

fn is_fuzzy_initial_pair(a: &str, b: &str) -> bool {
    a == b
        || matches!(
            (a, b),
            ("z", "zh")
                | ("zh", "z")
                | ("c", "ch")
                | ("ch", "c")
                | ("s", "sh")
                | ("sh", "s")
                | ("n" | "r", "l")
                | ("l", "n" | "r")
                | ("f", "h")
                | ("h", "f")
        )
}

fn is_fuzzy_final_pair(a: &str, b: &str) -> bool {
    a == b
        || matches!(
            (a, b),
            ("an", "ang")
                | ("ang", "an")
                | ("en", "eng")
                | ("eng", "en")
                | ("in", "ing")
                | ("ing", "in")
                | ("ian", "iang")
                | ("iang", "ian")
                | ("uan", "uang")
                | ("uang", "uan")
                | ("ue", "ve")
                | ("ve", "ue")
        )
}

fn is_close_vowel_slip(a: &str, b: &str) -> bool {
    matches!(
        (a, b),
        ("ua" | "ou", "ao")
            | ("ao", "ua" | "ou")
            | ("uo" | "u", "ou")
            | ("ou" | "o", "uo")
            | ("uo", "o")
            | ("ou", "u")
            | ("ai" | "ie" | "ui", "ei")
            | ("ei", "ai" | "ie" | "ui")
            | ("a", "e")
            | ("e", "a")
    )
}

/// Computes the minimum acoustic-phonetic substitution cost between two CJK characters across
/// their heteronym readings (`0.0` = identical reading & tone; `NON_PHONETIC_PENALTY` = unrelated).
#[must_use]
pub(crate) fn char_phonetic_cost(raw_ch: char, cand_ch: char) -> f32 {
    if raw_ch == cand_ch {
        return 0.0;
    }
    let raw_r = char_pinyin_readings(raw_ch);
    let cand_r = char_pinyin_readings(cand_ch);
    if raw_r.is_empty() || cand_r.is_empty() {
        return NON_PHONETIC_PENALTY;
    }
    let mut best = NON_PHONETIC_PENALTY;
    for (rp, rt) in &raw_r {
        let (ri, rf) = split_pinyin_syllable(rp);
        for (cp, ct) in &cand_r {
            if rp == cp {
                let cost = if rt == ct {
                    EXACT_HOMOPHONE_PENALTY
                } else {
                    TONE_DIFF_PENALTY
                };
                best = best.min(cost);
                continue;
            }
            let (ci, cf) = split_pinyin_syllable(cp);
            if is_fuzzy_initial_pair(ri, ci) && is_fuzzy_final_pair(rf, cf) {
                let tone_pen = if rt == ct { 0.0 } else { TONE_DIFF_PENALTY };
                best = best.min(FUZZY_SYLLABLE_PENALTY + tone_pen);
            } else if ri == ci && is_close_vowel_slip(rf, cf) {
                let tone_pen = if rt == ct { 0.0 } else { TONE_DIFF_PENALTY };
                best = best.min(VOWEL_SLIP_PENALTY + tone_pen);
            }
        }
    }
    best
}

/// Computes total phonetic substitution cost between two equal-length CJK strings.
/// Returns `None` if any changed character is non-phonetic (`>= NON_PHONETIC_PENALTY`), if more
/// than 1 fuzzy/vowel-slip mutation occurs in the same span, or if a low-NLL character is
/// mutated via a fuzzy (non-exact) rule (`横般 -> 很棒` guard).
fn span_phonetic_cost_with_nll(
    raw_chars: &[char],
    cand_chars: &[char],
    span_nlls: Option<&[f32]>,
) -> Option<(f32, usize)> {
    if raw_chars.len() != cand_chars.len() {
        return None;
    }
    let mut total = 0.0_f32;
    let mut changed = 0usize;
    let mut fuzzy_or_vowel_slips = 0usize;
    for (idx, (&rc, &cc)) in raw_chars.iter().zip(cand_chars.iter()).enumerate() {
        if rc == cc {
            continue;
        }
        let c = char_phonetic_cost(rc, cc);
        if c >= NON_PHONETIC_PENALTY {
            return None;
        }
        if c >= FUZZY_SYLLABLE_PENALTY {
            fuzzy_or_vowel_slips += 1;
            if fuzzy_or_vowel_slips > 1 {
                return None;
            }
            if let Some(nlls) = span_nlls
                && nlls.get(idx).copied().unwrap_or(0.0) < MIN_FUZZY_CHAR_NLL
            {
                return None;
            }
        } else if let Some(nlls) = span_nlls
            && nlls.get(idx).copied().unwrap_or(0.0) < MIN_EXACT_CHAR_NLL
            && matches!(rc, '的' | '地' | '得' | '了' | '着' | '过')
        {
            // Never alter low-NLL structural particles (`的/地/得/了`) riding on a neighboring
            // error.
            return None;
        }
        total += c;
        changed += 1;
    }
    Some((total, changed))
}

fn compact_primary_pinyin(chars: &[char]) -> Option<String> {
    let mut out = String::with_capacity(chars.len() * 4);
    for &ch in chars {
        let readings = char_pinyin_readings(ch);
        let first = readings.first()?;
        out.push_str(&first.0);
    }
    (!out.is_empty()).then_some(out)
}

/// Generates up to 2 compact toneless pinyin queries for a CJK span (primary reading + at most 1
/// secondary heteronym reading when a character in the span has an alternate toneless reading).
fn span_pinyin_queries(chars: &[char]) -> Vec<String> {
    let mut primary_syllables: Vec<String> = Vec::with_capacity(chars.len());
    let mut alt_slot: Option<(usize, String)> = None;
    for (idx, &ch) in chars.iter().enumerate() {
        let readings = char_pinyin_readings(ch);
        let Some((first_py, _)) = readings.first() else {
            return Vec::new();
        };
        if alt_slot.is_none()
            && let Some((sec_py, _)) = readings.iter().find(|(p, _)| p != first_py)
        {
            alt_slot = Some((idx, sec_py.clone()));
        }
        primary_syllables.push(first_py.clone());
    }
    let mut queries = vec![primary_syllables.concat()];
    if let Some((slot_idx, alt_py)) = alt_slot {
        let mut alt = primary_syllables;
        alt[slot_idx] = alt_py;
        let alt_joined = alt.concat();
        if !queries.contains(&alt_joined) {
            queries.push(alt_joined);
        }
    }
    queries
}

fn asr_fuzzy_config() -> FuzzyConfig {
    FuzzyConfig {
        z_zh: true,
        c_ch: true,
        s_sh: true,
        n_l: false,
        f_h: false,
        r_l: false,
        an_ang: true,
        en_eng: true,
        in_ing: true,
        ian_iang: false,
        uan_uang: false,
        ue_ve: false,
        fuzzy_penalty: 0.9,
    }
}

/// Builds a boolean character mask marking characters protected from rescue (non-CJK or covered
/// by `protect_terms`).
fn build_protected_mask(draft: &str, chars: &[char], protect_terms: &[String]) -> Vec<bool> {
    let mut protected = vec![false; chars.len()];
    for (idx, &ch) in chars.iter().enumerate() {
        if !is_cjk(ch) {
            protected[idx] = true;
        }
    }
    if protect_terms.is_empty() {
        return protected;
    }
    let lower_draft = draft.to_lowercase();
    // Map byte offsets of `draft` to char indices (only valid when lowercasing preserves char
    // positions; for CJK and ASCII terms this holds cleanly).
    let mut byte_to_char: HashMap<usize, usize> = HashMap::with_capacity(chars.len() + 1);
    for (ci, (bi, _)) in draft.char_indices().enumerate() {
        byte_to_char.insert(bi, ci);
    }
    byte_to_char.insert(draft.len(), chars.len());

    for term in protect_terms {
        let clean = term.trim();
        if clean.is_empty() {
            continue;
        }
        if clean.chars().any(is_cjk) {
            let mut search_from = 0usize;
            while let Some(rel) = draft[search_from..].find(clean) {
                let start_b = search_from + rel;
                let end_b = start_b + clean.len();
                if let (Some(&c0), Some(&c1)) =
                    (byte_to_char.get(&start_b), byte_to_char.get(&end_b))
                {
                    for slot in &mut protected[c0..c1.min(chars.len())] {
                        *slot = true;
                    }
                }
                search_from = end_b;
            }
        } else {
            let needle = clean.to_lowercase();
            let mut search_from = 0usize;
            while let Some(rel) = lower_draft[search_from..].find(&needle) {
                let start_b = search_from + rel;
                let end_b = start_b + needle.len();
                if let (Some(&c0), Some(&c1)) =
                    (byte_to_char.get(&start_b), byte_to_char.get(&end_b))
                {
                    for slot in &mut protected[c0..c1.min(chars.len())] {
                        *slot = true;
                    }
                }
                search_from = end_b;
            }
        }
    }
    protected
}

/// Extracts high-confidence 2–4 char CJK content words from the utterance's token surprisals for
/// intra-utterance lexical grounding.
fn extract_intra_entities(surprisals: &[TokenSurprisal]) -> Vec<String> {
    let mut stats: HashMap<String, (usize, f32)> = HashMap::new();
    for tok in surprisals {
        let trimmed = tok.text.trim();
        let len = trimmed.chars().count();
        if !(2..=4).contains(&len) || !trimmed.chars().all(is_cjk) {
            continue;
        }
        #[allow(clippy::cast_precision_loss)]
        let per_char_nll = tok.nll / (len as f32);
        if per_char_nll > 3.2 || FUNCTION_WORD_STOPLIST.contains(&trimmed) {
            continue;
        }
        stats
            .entry(trimmed.to_string())
            .and_modify(|(cnt, min_nll)| {
                *cnt += 1;
                *min_nll = min_nll.min(per_char_nll);
            })
            .or_insert((1, per_char_nll));
    }
    let mut ranked: Vec<(String, usize, f32)> = stats
        .into_iter()
        .map(|(w, (cnt, min_nll))| (w, cnt, min_nll))
        .collect();
    ranked.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.0.chars().count().cmp(&a.0.chars().count()))
            .then_with(|| a.2.total_cmp(&b.2))
    });
    ranked.into_iter().take(8).map(|(w, _, _)| w).collect()
}

/// Detects anomalous unprotected CJK character spans `(start, end)` and computes the maximum
/// anomalous window NLL across the draft.
#[allow(clippy::too_many_lines)]
fn detect_anomalous_spans(
    chars: &[char],
    char_nll: &[f32],
    char_tok_len: &[usize],
    protected: &[bool],
) -> (Vec<(usize, usize)>, f32) {
    let n = chars.len();
    let mut hot = vec![false; n];
    let mut max_span_nll = 0.0_f32;

    let mut i = 0usize;
    while i < n {
        if protected[i] {
            i += 1;
            continue;
        }
        let seg_start = i;
        while i < n && !protected[i] {
            i += 1;
        }
        let seg_end = i;

        for pos in seg_start..seg_end {
            let base_thresh = if char_tok_len.get(pos).copied().unwrap_or(1) <= 1 {
                T_SINGLE_CHAR_TOK_ANOMALY
            } else {
                T_MULTI_CHAR_TOK_ANOMALY
            };
            // Utterance-initial position (`pos == 0`) has no left context so normal opening words
            // (`好`, `把`, `落霞`) naturally score 7–10 nats; require a higher threshold at pos 0.
            let char_thresh = if pos == 0 {
                base_thresh + 3.5
            } else {
                base_thresh
            };
            let trailing_modal = pos + 1 == seg_end
                && TRAILING_MODAL_PARTICLES.contains(&chars[pos])
                && seg_end.saturating_sub(seg_start) >= 2;
            if !trailing_modal && char_nll[pos] >= char_thresh {
                hot[pos] = true;
                max_span_nll = max_span_nll.max(char_nll[pos]);
            }
            if pos + 1 < seg_end && char_nll[pos] >= 5.0 && char_nll[pos + 1] >= 5.0 {
                let w2 = f32::midpoint(char_nll[pos], char_nll[pos + 1]);
                if w2 >= T_WIN2_ANOMALY {
                    hot[pos] = true;
                    hot[pos + 1] = true;
                    max_span_nll = max_span_nll.max(w2);
                }
            }
            if pos + 2 < seg_end && char_nll[pos] >= 4.8 && char_nll[pos + 2] >= 4.8 {
                let w3 = (char_nll[pos] + char_nll[pos + 1] + char_nll[pos + 2]) / 3.0;
                if w3 >= T_WIN3_ANOMALY {
                    hot[pos] = true;
                    hot[pos + 1] = true;
                    hot[pos + 2] = true;
                    max_span_nll = max_span_nll.max(w3);
                }
            }
        }
    }

    // Collect contiguous hot runs, expand by 1 unprotected non-particle CJK char on each side to
    // absorb word-boundary mis-gluing (`一格温题`, `上肢后`, `再叨叨`) without splitting a clean
    // multi-char BPE word (`意见` in `反溃意见`) or sweeping in fluent particles (`的/地/得/了`).
    let can_expand_into = |idx: usize| -> bool {
        if protected[idx] {
            return false;
        }
        if char_nll[idx] < 4.0 && matches!(chars[idx], '的' | '地' | '得' | '了') {
            return false;
        }
        if char_tok_len.get(idx).copied().unwrap_or(1) >= 2 && char_nll[idx] < 4.2 {
            return false;
        }
        true
    };
    let mut raw_runs: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0usize;
    while pos < n {
        if !hot[pos] {
            pos += 1;
            continue;
        }
        let mut s = pos;
        while pos < n && hot[pos] {
            pos += 1;
        }
        let mut e = pos;
        if s > 0 && can_expand_into(s - 1) {
            s -= 1;
        }
        if e < n && can_expand_into(e) {
            e += 1;
        }
        if let Some(last) = raw_runs.last_mut() {
            let gap_all_unprotected = (last.1..s).all(|k| !protected[k]);
            if gap_all_unprotected && s <= last.1 + 1 && e - last.0 <= MAX_SPAN_CHARS {
                last.1 = e;
                continue;
            }
        }
        raw_runs.push((s, e));
    }

    // Split any overly long run (> MAX_SPAN_CHARS) at its lowest-NLL interior point.
    let mut bounded: Vec<(usize, usize)> = Vec::with_capacity(raw_runs.len());
    for (mut s, e) in raw_runs {
        while e - s > MAX_SPAN_CHARS {
            let search_lo = s + 2;
            let search_hi = (s + MAX_SPAN_CHARS).min(e - 2);
            let mut split_at = search_hi;
            let mut lowest = f32::INFINITY;
            for (k, &val) in char_nll
                .iter()
                .enumerate()
                .take(search_hi + 1)
                .skip(search_lo)
            {
                if val < lowest {
                    lowest = val;
                    split_at = k;
                }
            }
            bounded.push((s, split_at));
            s = split_at;
        }
        if e > s {
            bounded.push((s, e));
        }
    }
    (bounded, max_span_nll)
}

fn truncate_left_chars(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_string();
    }
    text.chars().skip(total - max_chars).collect()
}

fn concat_left_context(base: &str, prefix_chars: &[char], max_chars: usize) -> String {
    let prefix_str: String = prefix_chars.iter().collect();
    if base.trim().is_empty() {
        truncate_left_chars(&prefix_str, max_chars)
    } else {
        let combined = format!("{}{prefix_str}", base.trim());
        truncate_left_chars(&combined, max_chars)
    }
}

impl SafetensorsReranker {
    /// Computes exact per-token negative log-likelihoods (`-log P_LM(tok | left_context)`) for
    /// `draft` using single-batch Metal GPU prefill chunks (`clade:RFC-99` P0).
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if Metal execution fails.
    pub fn score_token_surprisals(
        &mut self,
        left_context: &str,
        draft: &str,
    ) -> Result<Vec<TokenSurprisal>, NeuralError> {
        let spanned = self.vocab.encode_with_spans(draft);
        if spanned.is_empty() {
            return Ok(Vec::new());
        }

        // Map byte indices in `draft` -> char indices for exact span reporting.
        let mut byte_to_char: HashMap<usize, usize> = HashMap::with_capacity(draft.len() + 1);
        for (ci, (bi, _)) in draft.char_indices().enumerate() {
            byte_to_char.insert(bi, ci);
        }
        byte_to_char.insert(draft.len(), draft.chars().count());

        let unk = self.vocab.unk_token;
        let trimmed_ctx = left_context.trim();
        let bounded_ctx = if trimmed_ctx.is_empty() {
            "。".to_string()
        } else {
            let tail = truncate_left_chars(trimmed_ctx, 64);
            if tail.starts_with('。') {
                tail
            } else {
                format!("。{tail}")
            }
        };
        let mut base_prefix_ids = self.vocab.encode(&bounded_ctx, false);
        base_prefix_ids.retain(|&id| id != unk);
        if base_prefix_ids.len() > 64 {
            let drop_n = base_prefix_ids.len() - 64;
            base_prefix_ids.drain(0..drop_n);
        }
        if base_prefix_ids.is_empty() {
            base_prefix_ids.push(self.vocab.bos_token);
        }

        let lora_scales = self.compute_active_lora_scales("", left_context, &[draft.to_string()]);
        let all_ids: Vec<u32> = spanned.iter().map(|&(id, _, _)| id).collect();
        let mut out = Vec::with_capacity(spanned.len());

        let mut offset = 0usize;
        while offset < spanned.len() {
            let end = (offset + SURPRISAL_CHUNK_TOKENS).min(spanned.len());
            let prefix_ids: Vec<u32> = if offset == 0 {
                base_prefix_ids.clone()
            } else {
                let p_start = offset.saturating_sub(SURPRISAL_CHUNK_OVERLAP);
                let mut p: Vec<u32> = all_ids[p_start..offset]
                    .iter()
                    .copied()
                    .filter(|&id| id != unk)
                    .collect();
                if p.is_empty() {
                    p.push(self.vocab.bos_token);
                }
                p
            };

            self.engine
                .ensure_prefix_cached_with_scales(&prefix_ids, &lora_scales)?;
            let chunk_ids = &all_ids[offset..end];
            let lps = self
                .engine
                .score_sequence_token_logprobs(chunk_ids, &lora_scales)?;

            for (k, &(tid, b0, b1)) in spanned[offset..end].iter().enumerate() {
                let c0 = byte_to_char.get(&b0).copied().unwrap_or(0);
                let c1 = byte_to_char.get(&b1).copied().unwrap_or(c0);
                let nll = if tid == unk {
                    0.0
                } else {
                    (-lps.get(k).copied().unwrap_or(0.0)).max(0.0)
                };
                out.push(TokenSurprisal {
                    char_start: c0,
                    char_end: c1,
                    text: draft[b0..b1].to_string(),
                    nll,
                });
            }
            offset = end;
        }
        Ok(out)
    }

    /// Runs full `BI-12L` surprisal detection, intra-utterance entity extraction, and
    /// phonetically-constrained bidirectional Bayesian homophone rescue (`clade:RFC-99` P0).
    #[allow(clippy::too_many_lines)]
    pub fn analyze_and_rescue_voice_draft(
        &mut self,
        req: &VoiceLmRescueRequest,
    ) -> VoiceLmRescueResult {
        let t0 = Instant::now();
        let draft = req.draft.trim();
        if draft.is_empty() || draft.chars().filter(|&c| is_cjk(c)).count() < 2 {
            return VoiceLmRescueResult {
                rescued_draft: draft.to_string(),
                elapsed_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
                ..VoiceLmRescueResult::default()
            };
        }

        let Ok(surprisals) = self.score_token_surprisals(&req.left_context, draft) else {
            return VoiceLmRescueResult {
                rescued_draft: draft.to_string(),
                elapsed_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
                ..VoiceLmRescueResult::default()
            };
        };

        let mut chars: Vec<char> = draft.chars().collect();
        let mut char_nll = vec![0.0_f32; chars.len()];
        let mut char_tok_len = vec![1usize; chars.len()];
        for tok in &surprisals {
            let span_len = tok.char_end.saturating_sub(tok.char_start).max(1);
            #[allow(clippy::cast_precision_loss)]
            let per_char = tok.nll / (span_len as f32);
            let end_clamped = tok.char_end.min(chars.len());
            for idx in tok.char_start..end_clamped {
                char_nll[idx] = per_char;
                char_tok_len[idx] = span_len;
            }
        }

        let intra_entities = extract_intra_entities(&surprisals);
        let protected = build_protected_mask(draft, &chars, &req.protect_terms);
        let (anomalous_ranges, initial_max_nll) =
            detect_anomalous_spans(&chars, &char_nll, &char_tok_len, &protected);

        if anomalous_ranges.is_empty() {
            return VoiceLmRescueResult {
                rescued_draft: draft.to_string(),
                max_span_nll: initial_max_nll,
                anomalous_spans: Vec::new(),
                intra_entities,
                edits: Vec::new(),
                elapsed_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
            };
        }

        // Precompute pinyin syllables for intra-utterance entities so we can bridge 1-vowel slips
        // (e.g. `爪片` -> `照片` when `照片` appears cleanly elsewhere in the same utterance).
        let intra_entity_chars: Vec<(String, Vec<char>)> = intra_entities
            .iter()
            .map(|e| (e.clone(), e.chars().collect()))
            .collect();
        let exact_fuzzy = FuzzyConfig::default();
        let asr_fuzzy = asr_fuzzy_config();

        // Prioritize spans by peak NLL so a tight production `time_budget_ms` always rescues the
        // most glaring non-words first, then cap to `MAX_RESCUE_SPANS` and apply left-to-right.
        let mut selected_ranges = anomalous_ranges;
        selected_ranges.sort_by(|a, b| {
            let ma = char_nll[a.0..a.1].iter().copied().fold(0.0_f32, f32::max);
            let mb = char_nll[b.0..b.1].iter().copied().fold(0.0_f32, f32::max);
            mb.total_cmp(&ma)
        });
        selected_ranges.truncate(MAX_RESCUE_SPANS);
        if req.time_budget_ms == 0 {
            selected_ranges.sort_unstable_by_key(|r| r.0);
        }

        let mut edits: Vec<VoiceRescueEdit> = Vec::new();
        let mut unresolved_spans: Vec<String> = Vec::new();
        let mut unresolved_max_nll = 0.0_f32;

        for (span_start, span_end) in selected_ranges {
            let raw_slice = chars[span_start..span_end].to_vec();
            let span_nlls = &char_nll[span_start..span_end];
            let raw_str: String = raw_slice.iter().collect();
            let span_len = raw_slice.len();
            let span_peak_nll = span_nlls.iter().copied().fold(0.0_f32, f32::max);
            #[allow(clippy::cast_precision_loss)]
            let span_mean_nll: f32 = span_nlls.iter().sum::<f32>() / (span_len.max(1) as f32);

            if req.time_budget_ms > 0
                && u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX) >= req.time_budget_ms
            {
                unresolved_spans.push(raw_str);
                unresolved_max_nll = unresolved_max_nll.max(span_mean_nll);
                continue;
            }

            let left_ctx = concat_left_context(&req.left_context, &chars[..span_start], 80);
            let right_end = (span_end + RIGHT_CTX_CHARS).min(chars.len());
            let right_ctx: String = chars[span_end..right_end]
                .iter()
                .take_while(|&&c| c != '\n')
                .collect();

            // Build dynamic entities: exact intra-utterance entities + phonetic-edit-1 bridges
            // targeting matching subspans of `raw_slice`.
            let mut dyn_specs: Vec<(String, String, f32)> = Vec::new();
            for (ent, ent_chars) in &intra_entity_chars {
                if let Some(py) = compact_primary_pinyin(ent_chars) {
                    dyn_specs.push((py, ent.clone(), 1.4));
                }
                let elen = ent_chars.len();
                if elen >= 2 && elen <= span_len {
                    for sub_start in 0..=(span_len - elen) {
                        let sub = &raw_slice[sub_start..sub_start + elen];
                        if let Some((cost, changed)) =
                            span_phonetic_cost_with_nll(sub, ent_chars, None)
                            && changed >= 1
                            && cost <= VOWEL_SLIP_PENALTY + TONE_DIFF_PENALTY * 2.0
                            && let Some(sub_py) = compact_primary_pinyin(sub)
                        {
                            dyn_specs.push((sub_py, ent.clone(), 1.8));
                        }
                    }
                }
            }
            let dyn_entities = self.prepare_dynamic_entities(&dyn_specs);

            // Fast primary exact-pinyin pass (`beam_width = 4`); only try secondary heteronym or
            // light ASR fuzzy pass when primary fails AND peak surprisal is genuinely extreme.
            let queries = span_pinyin_queries(&raw_slice);
            let try_rescue_pass = |this: &mut Self,
                                   query_list: &[String],
                                   fuzzy: FuzzyConfig,
                                   beam_w: usize|
             -> Option<(String, f32, f32)> {
                let mut cand_set: HashSet<String> = HashSet::new();
                let mut candidates: Vec<String> = Vec::new();
                let mut push_cand = |s: String| {
                    if s != raw_str && s.chars().count() == span_len && cand_set.insert(s.clone()) {
                        candidates.push(s);
                    }
                };
                for query_py in query_list {
                    let beam_cands = this.decode_constrained_inner(
                        &left_ctx,
                        "",
                        query_py,
                        ShuangpinScheme::Full,
                        fuzzy,
                        false,
                        ScoringMode::OpenContextual,
                        beam_w,
                        &dyn_entities,
                        None,
                    );
                    for bc in beam_cands.into_iter().take(4) {
                        push_cand(bc.text);
                    }
                }

                let mut scored_cands: Vec<(String, f32, usize, f32)> = Vec::new();
                for cand in candidates {
                    let cand_chars: Vec<char> = cand.chars().collect();
                    let Some((phonetic_cost, changed)) =
                        span_phonetic_cost_with_nll(&raw_slice, &cand_chars, Some(span_nlls))
                    else {
                        continue;
                    };
                    if changed == 0 {
                        continue;
                    }
                    let mut changed_nll_sum = 0.0_f32;
                    for j in 0..span_len {
                        if raw_slice[j] != cand_chars[j] {
                            changed_nll_sum += span_nlls[j];
                        }
                    }
                    #[allow(clippy::cast_precision_loss)]
                    let raw_changed_mean_nll = changed_nll_sum / (changed as f32);
                    if raw_changed_mean_nll < MIN_RAW_CHANGED_NLL {
                        continue;
                    }
                    scored_cands.push((cand, phonetic_cost, changed, raw_changed_mean_nll));
                    if scored_cands.len() >= 8 {
                        break;
                    }
                }
                if scored_cands.is_empty() {
                    return None;
                }

                let mut batch_texts = Vec::with_capacity(1 + scored_cands.len());
                batch_texts.push(format!("{raw_str}{right_ctx}"));
                for (cand, _, _, _) in &scored_cands {
                    batch_texts.push(format!("{cand}{right_ctx}"));
                }
                let joint_lps = this.score_raw_joint_logprobs(&left_ctx, &batch_texts)?;
                let raw_lp = joint_lps[0];

                let mut best: Option<(usize, f32)> = None;
                for (idx, &(_, phonetic_cost, changed, _)) in scored_cands.iter().enumerate() {
                    let cand_lp = joint_lps[idx + 1];
                    let net_gain = (cand_lp - raw_lp) - phonetic_cost;
                    #[allow(clippy::cast_precision_loss)]
                    let required_gain =
                        ACCEPT_BASE_MARGIN + ACCEPT_PER_CHAR_MARGIN * (changed as f32);
                    if net_gain >= required_gain && best.is_none_or(|(_, bg)| net_gain > bg) {
                        best = Some((idx, net_gain));
                    }
                }
                best.map(|(best_idx, net_gain)| {
                    let (rep, _, _, raw_changed_nll) = scored_cands.swap_remove(best_idx);
                    (rep, raw_changed_nll, net_gain)
                })
            };

            let primary_slice = &queries[..queries.len().min(1)];
            let alt_slice = if queries.len() > 1 {
                &queries[1..]
            } else {
                &[]
            };
            let accepted = try_rescue_pass(self, primary_slice, exact_fuzzy, 4)
                .or_else(|| {
                    if alt_slice.is_empty() {
                        None
                    } else {
                        try_rescue_pass(self, alt_slice, exact_fuzzy, 4)
                    }
                })
                .or_else(|| {
                    if span_peak_nll >= FUZZY_ESCALATION_PEAK_NLL {
                        try_rescue_pass(self, primary_slice, asr_fuzzy, 3)
                    } else {
                        None
                    }
                });

            if let Some((replacement, raw_changed_mean_nll, net_gain)) = accepted {
                let rep_chars: Vec<char> = replacement.chars().collect();
                let mut d0 = 0usize;
                while d0 < span_len && raw_slice[d0] == rep_chars[d0] {
                    d0 += 1;
                }
                let mut d1 = span_len;
                while d1 > d0 && raw_slice[d1 - 1] == rep_chars[d1 - 1] {
                    d1 -= 1;
                }
                let orig_min: String = raw_slice[d0..d1].iter().collect();
                let rep_min: String = rep_chars[d0..d1].iter().collect();
                chars[span_start..span_end].copy_from_slice(&rep_chars);
                edits.push(VoiceRescueEdit {
                    original: orig_min,
                    replacement: rep_min,
                    char_start: span_start + d0,
                    char_end: span_start + d1,
                    raw_mean_nll: raw_changed_mean_nll,
                    net_gain,
                });
            } else {
                unresolved_spans.push(raw_str);
                unresolved_max_nll = unresolved_max_nll.max(span_mean_nll);
            }
        }

        VoiceLmRescueResult {
            rescued_draft: chars.into_iter().collect(),
            max_span_nll: unresolved_max_nll,
            anomalous_spans: unresolved_spans,
            intra_entities,
            edits,
            elapsed_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
        }
    }

    /// Scores exact joint log-probabilities `log P_LM(text | left_context)` for a small batch of
    /// texts (zero punctuation closure bias) in ONE Metal `CommandBatch`.
    fn score_raw_joint_logprobs(
        &mut self,
        left_context: &str,
        texts: &[String],
    ) -> Option<Vec<f32>> {
        if texts.is_empty() {
            return Some(Vec::new());
        }
        let unk = self.vocab.unk_token;
        let trimmed_ctx = left_context.trim();
        let bounded_ctx = if trimmed_ctx.is_empty() {
            "。".to_string()
        } else {
            let tail = truncate_left_chars(trimmed_ctx, 80);
            if tail.starts_with('。') {
                tail
            } else {
                format!("。{tail}")
            }
        };
        let mut prefix_ids = self.vocab.encode(&bounded_ctx, false);
        prefix_ids.retain(|&id| id != unk);
        if prefix_ids.len() > 80 {
            let drop_n = prefix_ids.len() - 80;
            prefix_ids.drain(0..drop_n);
        }
        if prefix_ids.is_empty() {
            prefix_ids.push(self.vocab.bos_token);
        }

        let mut encoded = Vec::with_capacity(texts.len());
        for t in texts {
            let mut ids = self.vocab.encode(t, false);
            ids.retain(|&id| id != unk);
            if ids.is_empty() {
                return None;
            }
            encoded.push(ids);
        }

        let lora_scales = self.compute_active_lora_scales("", left_context, texts);
        self.engine
            .ensure_prefix_cached_with_scales(&prefix_ids, &lora_scales)
            .ok()?;
        self.engine
            .score_candidates_with_closure(&encoded, &lora_scales, &[], 0.0)
            .ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phonetic_cost_classifies_exact_tone_fuzzy_vowel_and_unrelated() {
        // Same toneless pinyin & same tone (`之` zhi1 vs `肢` zhi1) -> EXACT_HOMOPHONE_PENALTY
        assert!((char_phonetic_cost('肢', '之') - EXACT_HOMOPHONE_PENALTY).abs() < 0.01);
        // Same toneless pinyin, different tone (`格` ge2 vs `个` ge4) -> TONE_DIFF_PENALTY
        assert!((char_phonetic_cost('格', '个') - TONE_DIFF_PENALTY).abs() < 0.01);
        assert!((char_phonetic_cost('温', '问') - TONE_DIFF_PENALTY).abs() < 0.01);
        assert!((char_phonetic_cost('书', '竖') - TONE_DIFF_PENALTY).abs() < 0.01);
        // Heteronym match (`爪` zhao3/zhua3 vs `照` zhao4) -> TONE_DIFF_PENALTY
        assert!((char_phonetic_cost('爪', '照') - TONE_DIFF_PENALTY).abs() < 0.01);
        // Close same-initial vowel slip (`抓` zhua1 vs `照` zhao4) -> VOWEL_SLIP_PENALTY + tone
        let zhua_zhao = char_phonetic_cost('抓', '照');
        assert!(zhua_zhao >= VOWEL_SLIP_PENALTY && zhua_zhao < NON_PHONETIC_PENALTY);
        // Unrelated (`苹` ping2 vs `脑` nao3) -> hard reject
        assert!(char_phonetic_cost('苹', '脑') >= NON_PHONETIC_PENALTY);
    }

    #[test]
    fn protected_mask_exempts_ascii_and_explicit_terms() {
        let draft = "现在到Canva上剪枝之后";
        let chars: Vec<char> = draft.chars().collect();
        let mask = build_protected_mask(draft, &chars, &["剪枝".to_string(), "Canva".to_string()]);
        for (idx, &ch) in chars.iter().enumerate() {
            if ch.is_ascii() || ch == '剪' || ch == '枝' {
                assert!(mask[idx], "char `{ch}` at {idx} must be protected");
            } else {
                assert!(!mask[idx], "char `{ch}` at {idx} must not be protected");
            }
        }
    }

    #[test]
    fn anomaly_detector_expands_and_bounds_spans() {
        let draft = "现在遇到了一格温题，再叨叨Canva上肢后";
        let chars: Vec<char> = draft.chars().collect();
        let mut nll = vec![2.0_f32; chars.len()];
        // Flag `格温题` (indices 6,7,8) and `肢` (index 19)
        nll[6] = 7.2;
        nll[7] = 8.1;
        nll[8] = 6.4;
        nll[19] = 7.5;
        let mask = build_protected_mask(draft, &chars, &["Canva".to_string()]);
        let tok_lens = vec![1usize; chars.len()];
        let (spans, max_nll) = detect_anomalous_spans(&chars, &nll, &tok_lens, &mask);
        assert!(max_nll >= 7.5);
        assert_eq!(spans.len(), 2);
        let s0: String = chars[spans[0].0..spans[0].1].iter().collect();
        let s1: String = chars[spans[1].0..spans[1].1].iter().collect();
        assert_eq!(s0, "一格温题");
        assert_eq!(s1, "上肢后");
    }
}
