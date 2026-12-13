//! Keyboard entity intelligence: information-theoretic extraction of high-value personal and
//! screen entities from surrounding text for the live cross-app entity bus.

use std::collections::HashMap;

use chime_lexicon::Lexicon;

const COMMON_TWO_CHAR_LOG_PROB: f32 = -4.25;

fn is_common_ascii_two_letter_stopword(s: &str) -> bool {
    matches!(
        s.to_ascii_lowercase().as_str(),
        "is" | "in"
            | "to"
            | "of"
            | "at"
            | "on"
            | "or"
            | "an"
            | "it"
            | "be"
            | "as"
            | "by"
            | "do"
            | "go"
            | "if"
            | "no"
            | "so"
            | "up"
            | "we"
            | "he"
            | "me"
            | "my"
            | "us"
    )
}

/// Returns `true` when `tok` is an ordinary English prose word (sentence-initial `TitleCase` like
/// `"Please"` / `"Although"` / `"Below"` or plain lowercase like `"summary"` / `"candidate"`, OR a
/// doubled-letter typo of a common English word like `"improove"`) rather than a technical
/// identifier, acronym, CamelCase symbol, or rare domain entity.
fn is_ordinary_english_prose_or_typo(lexicon: &Lexicon, tok: &str) -> bool {
    if !tok.bytes().all(|b| b.is_ascii_alphabetic()) {
        return false;
    }
    let upper_count = tok.bytes().filter(u8::is_ascii_uppercase).count();
    let has_internal_upper = tok.bytes().skip(1).any(|b| b.is_ascii_uppercase());
    // Acronyms (`MLX`, `CPU`, `GPU`, `IDEA`, `PR`) and CamelCase identifiers (`BidirEditTagger`,
    // `macOS`, `iPhone`) are always high-information entities.
    if upper_count >= 2 || has_internal_upper {
        return false;
    }
    let lower = tok.to_ascii_lowercase();
    if let Some(entry) = lexicon.lookup_english(&lower) {
        return !entry.is_tech_term && entry.log_prob > -9.5;
    }
    // Reject obvious doubled-letter spelling typos (`improove` -> `improve`) from poisoning the
    // cross-modal entity bus.
    if lower.len() >= 5 && upper_count == 0 {
        let b = lower.as_bytes();
        for i in 0..b.len().saturating_sub(1) {
            if b[i] == b[i + 1] {
                let mut cand = String::with_capacity(lower.len() - 1);
                cand.push_str(&lower[..i]);
                cand.push_str(&lower[i + 1..]);
                if lexicon
                    .lookup_english(&cand)
                    .is_some_and(|e| e.log_prob > -9.5)
                {
                    return true;
                }
            }
        }
    }
    false
}

fn lexicon_cjk_unigram_log_prob(lexicon: &Lexicon, surface: &str) -> Option<f32> {
    let empty_overrides: HashMap<&str, &str> = HashMap::new();
    let py = chime_lexicon::annotate_chinese_word(surface, &empty_overrides)?;
    let syls: Vec<chime_phonetics::SyllableId> = py
        .split_whitespace()
        .filter_map(chime_phonetics::lookup_syllable)
        .collect();
    if syls.len() != surface.chars().count() {
        return None;
    }
    lexicon
        .lookup_exact(&syls)
        .into_iter()
        .find(|e| e.surface == surface)
        .map(|e| e.log_prob)
}

fn is_common_cjk_discourse_stopword(s: &str) -> bool {
    if matches!(
        s,
        "你看看"
            | "是不是"
            | "有没有"
            | "不知道"
            | "为什么"
            | "怎么样"
            | "没有什么"
            | "一下子"
            | "没关系"
            | "的时候"
            | "就可以"
            | "其实呢"
            | "所以说"
            | "也就是说"
            | "换句话说"
            | "总的来说"
            | "什么字体"
            | "各个字体"
            | "一个是"
            | "第二个"
            | "到现在"
            | "我觉得"
            | "看一下"
            | "试一下"
            | "这一版"
            | "上一版"
            | "用这个"
            | "像一个"
            | "免得"
            | "咋样"
            | "质量更高"
            | "什么时候"
            | "先试试"
    ) {
        return true;
    }
    // Structural linguistic filter (first principles — no whack-a-mole wordlists):
    // Reject compositional 2..=3 char pronoun, demonstrative, auxiliary, or modal-particle
    // fragments (`你不要`, `要这么`, `做这个`, `可行么`, `俺呢`, `使其`, `将其`, `也能`, `以一`)
    // that carry zero domain-entity identity.
    let chars: Vec<char> = s.chars().collect();
    let char_count = chars.len();
    if let Some(&last) = chars.last()
        && (2..=3).contains(&char_count)
        && matches!(last, '么' | '呢' | '吗' | '吧' | '啊' | '呀')
    {
        return true;
    }
    if char_count == 2
        && matches!(
            chars[0],
            '以' | '使' | '将' | '也' | '俺' | '你' | '我' | '他' | '她' | '这' | '那'
        )
    {
        return true;
    }
    if char_count == 3
        && (matches!(
            chars[0],
            '你' | '我' | '他' | '她' | '这' | '那' | '像' | '用' | '不' | '没' | '也'
        ) || chars.iter().any(|&c| matches!(c, '这' | '那' | '个')))
    {
        return true;
    }
    false
}

/// Returns `true` when `surface` has an exact-reading homophone in `core.imedict` that is at least
/// `~8x` (`delta_lp >= 2.1`) more frequent in general Chinese (e.g. `问题` dominates `文体`), so
/// promoting `surface` into the global entity bus would systematically hijack the far
/// more common word outside its home app.
fn has_dominant_common_homophone(lexicon: &Lexicon, surface: &str) -> bool {
    let empty_overrides: HashMap<&str, &str> = HashMap::new();
    let Some(py) = chime_lexicon::annotate_chinese_word(surface, &empty_overrides) else {
        return false;
    };
    let syls: Vec<chime_phonetics::SyllableId> = py
        .split_whitespace()
        .filter_map(chime_phonetics::lookup_syllable)
        .collect();
    if syls.len() != surface.chars().count() {
        return false;
    }
    let candidates = lexicon.lookup_exact(&syls);
    let Some(self_lp) = candidates
        .iter()
        .find(|e| e.surface == surface)
        .map(|e| e.log_prob)
    else {
        return false;
    };
    candidates
        .iter()
        .any(|e| e.surface != surface && e.log_prob - self_lp >= 2.1 && e.log_prob > -5.5)
}

/// Returns `true` when an OOV 2..=3 char CJK sequence is composed exclusively of ultra-frequent
/// characters (e.g. `是要`, `给它`, `用的是`, `先发`, `做得`), using the lexicon's own single-char
/// unigram probabilities rather than any hardcoded character list.
fn is_low_surprisal_oov_composition(lexicon: &Lexicon, surface: &str) -> bool {
    const HIGH_FREQ_CHAR_LOG_PROB: f32 = -5.45;
    let mut min_char_lp = f32::INFINITY;
    let mut single_buf = [0u8; 4];
    for ch in surface.chars() {
        let s = ch.encode_utf8(&mut single_buf);
        let lp = lexicon_cjk_unigram_log_prob(lexicon, s).unwrap_or(-9.5);
        min_char_lp = min_char_lp.min(lp);
    }
    min_char_lp >= HIGH_FREQ_CHAR_LOG_PROB
}

/// Returns `true` when an OOV 4..=6 char CJK sequence decomposes via Viterbi DP over
/// `core.imedict` into at least one genuinely rare/high-surprisal word or character (e.g.
/// `瘦金体字库`, `中关村软件园`, `量化感知训练`), while rejecting everyday compositional
/// conversational clauses (`好好想想`, `你觉得呢`, `不要一个`, `明有问题`).
fn has_high_surprisal_cjk_component(lexicon: &Lexicon, surface: &str) -> bool {
    const RARE_SEG_LOG_PROB: f32 = -5.80;
    const RARE_CHAR_LOG_PROB: f32 = -6.20;
    let run: Vec<char> = surface.chars().collect();
    let m = run.len();
    if m < 2 {
        return false;
    }
    let mut best_lp = vec![f32::NEG_INFINITY; m + 1];
    let mut prev_idx = vec![0usize; m + 1];
    let mut seg_lp = vec![0.0f32; m + 1];
    best_lp[0] = 0.0;
    for i in 0..m {
        if !best_lp[i].is_finite() {
            continue;
        }
        let mut single_buf = [0u8; 4];
        let s1 = run[i].encode_utf8(&mut single_buf);
        let raw_lp1 = lexicon_cjk_unigram_log_prob(lexicon, s1).unwrap_or(-9.5);
        let cand1 = best_lp[i] + raw_lp1 - 0.5;
        if cand1 > best_lp[i + 1] {
            best_lp[i + 1] = cand1;
            prev_idx[i + 1] = i;
            seg_lp[i + 1] = raw_lp1;
        }
        for span_len in 2..=4.min(m - i) {
            let span: String = run[i..i + span_len].iter().collect();
            if let Some(lp) = lexicon_cjk_unigram_log_prob(lexicon, &span) {
                let cand = best_lp[i] + lp;
                if cand > best_lp[i + span_len] {
                    best_lp[i + span_len] = cand;
                    prev_idx[i + span_len] = i;
                    seg_lp[i + span_len] = lp;
                }
            }
        }
    }
    let mut cur = m;
    while cur > 0 {
        let start = prev_idx[cur];
        let span_len = cur - start;
        let lp = seg_lp[cur];
        if (span_len == 1 && lp < RARE_CHAR_LOG_PROB) || (span_len >= 2 && lp < RARE_SEG_LOG_PROB) {
            return true;
        }
        cur = start;
    }
    false
}

pub(crate) fn is_high_information_entity(lexicon: &Lexicon, surface: &str) -> bool {
    const COMMON_THREE_CHAR_LOG_PROB: f32 = -5.10;
    const COMMON_FOUR_PLUS_CHAR_LOG_PROB: f32 = -5.50;
    let trimmed = surface.trim();
    let char_count = trimmed.chars().count();
    if !(2..=24).contains(&char_count) {
        return false;
    }
    if trimmed.chars().any(|c| c.is_ascii_alphanumeric()) {
        if char_count == 2 && is_common_ascii_two_letter_stopword(trimmed) {
            return false;
        }
        if is_ordinary_english_prose_or_typo(lexicon, trimmed) {
            return false;
        }
        return !trimmed.chars().all(|c| c.is_ascii_digit());
    }
    if is_common_cjk_discourse_stopword(trimmed) {
        return false;
    }
    if char_count == 2 {
        // 2-char CJK term: decide purely by Shannon surprisal (`-log_prob > 4.25`), and for OOV
        // combinations require at least one non-trivial character so everyday function fragments
        // (`是要`, `给它`, `先发`) never impersonate rare proper nouns.
        return match lexicon_cjk_unigram_log_prob(lexicon, trimmed) {
            Some(lp) => lp < COMMON_TWO_CHAR_LOG_PROB,
            None => !is_low_surprisal_oov_composition(lexicon, trimmed),
        };
    }
    if char_count == 3 {
        // 3-char CJK term: filter out common everyday phrases (`为什么`, `不知道`, `的时候`)
        // and low-surprisal OOV function compositions (`用的是`, `想一下`) while keeping genuine
        // domain entities (`瘦金体`, `上下文`, `异体字`, `输入法`).
        return match lexicon_cjk_unigram_log_prob(lexicon, trimmed) {
            Some(lp) => lp < COMMON_THREE_CHAR_LOG_PROB,
            None => !is_low_surprisal_oov_composition(lexicon, trimmed),
        };
    }
    // 4..=6 char CJK phrases: enforce the same information-theoretic Shannon surprisal discipline
    // via Viterbi DP over `core.imedict`, rejecting compositional everyday conversational clauses
    // (`好好想想`, `你觉得呢`, `不要一个`, `明有问题`) while preserving genuine multi-character
    // proper nouns and domain terminology (`瘦金体字库`, `量化感知训练`).
    if char_count > 6 {
        return false;
    }
    let chars: Vec<char> = trimmed.chars().collect();
    if matches!(
        chars[0],
        '你' | '我' | '他' | '她' | '这' | '那' | '不' | '没'
    ) || matches!(
        chars[chars.len() - 1],
        '呢' | '吗' | '么' | '吧' | '啊' | '呀' | '了' | '的'
    ) {
        return false;
    }
    match lexicon_cjk_unigram_log_prob(lexicon, trimmed) {
        Some(lp) => lp < COMMON_FOUR_PLUS_CHAR_LOG_PROB,
        None => has_high_surprisal_cjk_component(lexicon, trimmed),
    }
}

fn is_ui_chrome_stopword(tok: &str) -> bool {
    matches!(
        tok.to_ascii_lowercase().as_str(),
        "untitled"
            | "window"
            | "finder"
            | "document"
            | "settings"
            | "preferences"
            | "downloads"
            | "desktop"
            | "applications"
            | "messages"
            | "notifications"
            | "search"
            | "google"
            | "chrome"
            | "safari"
            | "firefox"
            | "preview"
            | "notes"
            | "https"
            | "http"
            | "localhost"
            | "index"
            | "readme"
    )
}

/// Extracts high-information ASCII/technical and rare 2..=4 char CJK domain entities from focused
/// document `surrounding_text` (read once at `Fn`-down for pre-speech context immunity).
#[allow(clippy::too_many_lines)]
pub(crate) fn extract_surrounding_entities(
    lexicon: &Lexicon,
    surrounding: &str,
    max_terms: usize,
) -> Vec<String> {
    if surrounding.trim().is_empty() || max_terms == 0 {
        return Vec::new();
    }
    let mut scores: HashMap<String, f32> = HashMap::new();

    // 1. ASCII / mixed technical identifiers (e.g. `Fn`, `Chime`, `MLX`, `A100`, `BidirEditTagger`,
    //    `beam_decoder.rs -> beam_decoder`).
    let mut cur = String::new();
    for ch in surrounding.chars().chain(std::iter::once(' ')) {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
            cur.push(ch);
        } else if !cur.is_empty() {
            let mut tok = cur.trim_matches(|c| matches!(c, '-' | '_' | '.'));
            for ext in [
                ".rs", ".swift", ".py", ".ts", ".tsx", ".js", ".jsx", ".md", ".json", ".toml",
                ".yaml", ".yml", ".h", ".c", ".cpp", ".txt", ".log",
            ] {
                if let Some(stem) = tok.strip_suffix(ext)
                    && stem.len() >= 2
                {
                    tok = stem;
                    break;
                }
            }
            let len = tok.chars().count();
            let has_alpha = tok.chars().any(|c| c.is_ascii_alphabetic());
            let has_upper_or_digit = tok
                .chars()
                .any(|c| c.is_ascii_uppercase() || c.is_ascii_digit());
            if (2..=28).contains(&len)
                && has_alpha
                && (has_upper_or_digit || len >= 3)
                && !is_common_ascii_two_letter_stopword(tok)
                && !is_ui_chrome_stopword(tok)
                && !is_ordinary_english_prose_or_typo(lexicon, tok)
                && !crate::sanitize::is_sensitive_or_secret_text(tok)
            {
                *scores.entry(tok.to_string()).or_insert(0.0) += 6.0;
            }
            cur.clear();
        }
    }

    // 2. Rare 2..=4 char CJK domain terms extracted ONLY along DP-segmented word boundaries so
    //    cross-boundary slices (e.g. `以一` straddling `可以` + `一目了然`) are never minted.
    let chars: Vec<char> = surrounding.chars().collect();
    let n = chars.len();
    let mut pos = 0usize;
    while pos < n {
        if !('\u{4E00}'..='\u{9FFF}').contains(&chars[pos]) {
            pos += 1;
            continue;
        }
        let run_start = pos;
        while pos < n && ('\u{4E00}'..='\u{9FFF}').contains(&chars[pos]) {
            pos += 1;
        }
        let run = &chars[run_start..pos];
        let m = run.len();
        // Viterbi DP maximizing summed lexicon unigram log-probability over `[0..m]`.
        let mut best_lp = vec![f32::NEG_INFINITY; m + 1];
        let mut prev_idx = vec![0usize; m + 1];
        best_lp[0] = 0.0;
        for i in 0..m {
            if !best_lp[i].is_finite() {
                continue;
            }
            // Single-char fallback keeps DP connected even on OOV characters.
            let single: String = run[i..=i].iter().collect();
            let lp1 = lexicon_cjk_unigram_log_prob(lexicon, &single).unwrap_or(-9.5) - 0.5;
            if best_lp[i] + lp1 > best_lp[i + 1] {
                best_lp[i + 1] = best_lp[i] + lp1;
                prev_idx[i + 1] = i;
            }
            for span_len in 2..=4.min(m - i) {
                let span: String = run[i..i + span_len].iter().collect();
                if let Some(lp) = lexicon_cjk_unigram_log_prob(lexicon, &span) {
                    let cand = best_lp[i] + lp;
                    if cand > best_lp[i + span_len] {
                        best_lp[i + span_len] = cand;
                        prev_idx[i + span_len] = i;
                    }
                }
            }
        }
        let mut cur = m;
        while cur > 0 {
            let start = prev_idx[cur];
            let span_len = cur - start;
            if (2..=4).contains(&span_len) {
                let span: String = run[start..cur].iter().collect();
                if is_high_information_entity(lexicon, &span)
                    && (span_len != 2 || !has_dominant_common_homophone(lexicon, &span))
                    && let Some(lp) = lexicon_cjk_unigram_log_prob(lexicon, &span)
                    && lp < -4.5
                {
                    let surprisal = (-lp).min(12.0);
                    *scores.entry(span).or_insert(0.0) += surprisal;
                }
            }
            cur = start;
        }
        // Short standalone OOV CJK proper noun run (e.g. a person's name `"陈晓岚"` where `陈晓`
        // exists in `core.imedict` leaving a trailing single char `岚`, or a coined term `"瘦金体"`
        // in a window title / chat header): whenever the lexicon cannot cover the intact 2..=4 char
        // delimited run as one whole word (`prev_idx[m] != 0`), preserve the whole run!
        if prev_idx[m] != 0 && (2..=4).contains(&m) {
            let whole: String = run.iter().collect();
            if is_high_information_entity(lexicon, &whole)
                && lexicon_cjk_unigram_log_prob(lexicon, &whole).is_none()
            {
                *scores.entry(whole).or_insert(0.0) += 7.5;
            }
        }
    }

    let mut ranked: Vec<(String, f32)> = scores.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.into_iter().take(max_terms).map(|(t, _)| t).collect()
}

pub(crate) fn derive_entity_reading(surface: &str) -> Option<String> {
    let trimmed = surface.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.is_ascii() {
        let key: String = trimmed
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .map(|c| c.to_ascii_lowercase())
            .collect();
        return (!key.is_empty()).then_some(key);
    }
    let empty_overrides: HashMap<&str, &str> = HashMap::new();
    let py = chime_lexicon::annotate_chinese_word(trimmed, &empty_overrides)?;
    let joined: String = py.split_whitespace().collect();
    (!joined.is_empty()).then_some(joined)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_char_conversational_clauses_rejected_by_shannon_surprisal() {
        let mut lex = Lexicon::new();
        for (py, surf, lp) in [
            ("hao hao", "好好", -3.8),
            ("xiang xiang", "想想", -4.1),
            ("ni", "你", -2.5),
            ("jue de", "觉得", -3.4),
            ("ne", "呢", -3.1),
            ("bu yao", "不要", -3.2),
            ("yi ge", "一个", -2.6),
            ("ming", "明", -4.2),
            ("you wen ti", "有问题", -4.0),
            ("shou jin ti", "瘦金体", -8.5),
            ("zi ku", "字库", -6.4),
            ("liang hua", "量化", -6.8),
            ("gan zhi", "感知", -5.9),
            ("xun lian", "训练", -5.2),
        ] {
            assert!(lex.insert_pinyin_word(surf, py, lp, false));
        }

        // Everyday compositional 4-char conversational clauses MUST be rejected.
        assert!(!is_high_information_entity(&lex, "好好想想"));
        assert!(!is_high_information_entity(&lex, "你觉得呢"));
        assert!(!is_high_information_entity(&lex, "不要一个"));
        assert!(!is_high_information_entity(&lex, "明有问题"));
        // Genuine high-surprisal multi-character domain entities MUST be preserved.
        assert!(is_high_information_entity(&lex, "瘦金体字库"));
        assert!(is_high_information_entity(&lex, "量化感知训练"));
    }

    #[test]
    fn extract_surrounding_entities_keeps_short_tech_tokens_and_drops_prose() {
        let mut lex = Lexicon::new();
        for (word, lp, is_tech) in [
            ("the", -2.1, false),
            ("and", -2.3, false),
            ("for", -2.8, false),
            ("test", -5.2, false),
            ("lib", -7.5, true),
            ("git", -7.2, true),
            ("sql", -7.8, true),
            ("debug", -7.0, true),
        ] {
            lex.insert_english_term(word, lp, is_tech);
        }
        let terms = extract_surrounding_entities(
            &lex,
            "run cargo test --workspace --lib and cargo clippy --all-targets for git sql debug",
            12,
        );
        for expected in [
            "cargo",
            "workspace",
            "lib",
            "clippy",
            "all-targets",
            "git",
            "sql",
            "debug",
        ] {
            assert!(
                terms.iter().any(|t| t == expected),
                "expected technical token `{expected}` in {terms:?}"
            );
        }
        for prose in ["the", "and", "for", "test"] {
            assert!(
                !terms.iter().any(|t| t == prose),
                "unexpected prose word `{prose}` in {terms:?}"
            );
        }
    }
}
