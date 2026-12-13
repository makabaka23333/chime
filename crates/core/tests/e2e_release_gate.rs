//! L1 End-to-End Keyboard Release Regression Suite against the real built `dist/Chime.app`
//! resources (`core.imedict` + `BI-12L` + `EAGLE-1L` + `SmartPunct`).
//!
//! Run via `make gate-fast` or `make release-gate` (or directly with
//! `cargo test -p chime-core --release --test e2e_release_gate -- --ignored --nocapture`).

#![allow(
    clippy::unwrap_used,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::field_reassign_with_default
)]

use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use chime_core::{CandidateTheme, ChimeEngine, KeyEvent};
use chime_decoder::MatchKind;
use chime_phonetics::ShuangpinScheme;

fn resolve_bundle_resources() -> PathBuf {
    if let Ok(explicit) = std::env::var("CHIME_BUNDLE_RESOURCES_DIR") {
        let p = PathBuf::from(explicit);
        if p.join("core.imedict").is_file() {
            return p;
        }
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .unwrap_or(manifest_dir);
    let dist_res = repo_root.join("dist/Chime.app/Contents/Resources");
    assert!(
        dist_res.join("core.imedict").is_file(),
        "missing built bundle resources at {}; run `make macos-bundle` first",
        dist_res.display()
    );
    dist_res
}

fn ascii_key(ch: u8) -> KeyEvent {
    KeyEvent {
        ascii_char: ch,
        key_code: if ch == b' ' { 49 } else { 0 },
        shift: false,
        has_command_or_ctrl: false,
        secure_input: false,
    }
}

fn type_and_wait_top1(engine: &mut ChimeEngine, sid: u64, input: &str) -> String {
    engine.reset_session(sid);
    let mut last = chime_core::EngineResponse::default();
    let per_key_ms = if input.len() >= 24 { 90 } else { 0 };
    for ch in input.bytes() {
        last = engine.process_key(sid, ascii_key(ch), 1_700_000_000);
        if per_key_ms > 0 {
            std::thread::sleep(Duration::from_millis(per_key_ms));
            if let Some(updated) = engine.poll_async_rerank(sid) {
                last = updated;
            }
        }
    }
    // Wait deterministically until any in-flight async Route A decode finishes (up to 3000 ms),
    // returning immediately once `pending_route_a_gen` clears and the final result is applied.
    let mut saw_update = false;
    for _ in 0..300 {
        std::thread::sleep(Duration::from_millis(10));
        if let Some(updated) = engine.poll_async_rerank(sid) {
            last = updated;
            saw_update = true;
        }
        if !engine.is_route_a_pending(sid) && saw_update {
            break;
        }
    }
    let top1 = last.candidates.first().map_or_default(|c| c.text.clone());
    engine.reset_session(sid);
    top1
}

fn collect_all_paged_candidates(engine: &mut ChimeEngine, sid: u64, input: &str) -> Vec<String> {
    engine.reset_session(sid);
    let mut resp = chime_core::EngineResponse::default();
    for ch in input.bytes() {
        resp = engine.process_key(sid, ascii_key(ch), 1_700_000_000);
    }
    for _ in 0..12 {
        std::thread::sleep(Duration::from_millis(10));
        if let Some(updated) = engine.poll_async_rerank(sid) {
            resp = updated;
        }
    }
    let total_pages = resp.total_pages.max(1);
    let mut seen = HashSet::new();
    let mut all = Vec::new();
    for page in 0..total_pages {
        for c in &resp.candidates {
            if seen.insert(c.text.clone()) {
                all.push(c.text.clone());
            }
        }
        if page + 1 < total_pages {
            resp = engine.process_key(sid, ascii_key(b'='), 1_700_000_000);
        }
    }
    engine.reset_session(sid);
    all
}

#[test]
#[ignore = "E2E release gate against real dist/Chime.app bundle"]
fn e2e_keyboard_functional_contracts() {
    let bundle_res = resolve_bundle_resources();
    let support = tempfile::tempdir().unwrap();

    // 1. Legacy v0.22 config.toml backward-compatibility & migration check
    let legacy_toml = "scheme = \"full\"\npage_size = 7\npangu_spacing = true\n";
    std::fs::write(support.path().join("config.toml"), legacy_toml).unwrap();

    let mut engine = ChimeEngine::with_data_dir(support.path(), Some(&bundle_res)).unwrap();
    let cfg = engine.config().clone();
    assert_eq!(cfg.page_size, 7, "legacy user page_size must be preserved");
    assert!(cfg.fuzzy.ue_ve, "ue <-> ve must default ON after migration");
    assert!(
        !cfg.fuzzy.z_zh && !cfg.fuzzy.en_eng && !cfg.fuzzy.in_ing,
        "traditional fuzzy flags must default OFF"
    );
    assert_eq!(cfg.candidate_theme, CandidateTheme::System);

    // Decouple functional decoding assertions from host CPU load jitter (production latency/freeze
    // budgets are enforced separately in `e2e_keyboard_cpu_and_latency_gate`).
    let mut test_cfg = cfg;
    test_cfg.anti_jitter_ms = 5_000;
    engine.update_config(test_cfg).unwrap();

    let status = engine.status();
    assert!(
        status.neural_loaded,
        "bundled BI-12L neural model must load"
    );
    assert!(
        status.word_entries > 50_000,
        "core.imedict must expose full dictionary (got {})",
        status.word_entries
    );

    let sid = engine.create_session("com.apple.TextEdit");

    // 2. Exhaustive single-char paging invariant (v0.26.1 regression ratchet)
    let yan_cands = collect_all_paged_candidates(&mut engine, sid, "yan");
    assert!(
        yan_cands.len() >= 80,
        "single-syllable `yan` must expose full homophone inventory, got {}",
        yan_cands.len()
    );
    for required in ["妍", "嫣", "琰", "闫", "砚", "檐"] {
        assert!(
            yan_cands.iter().any(|c| c == required),
            "missing required `yan` homophone `{required}` in {} candidates",
            yan_cands.len()
        );
    }
    // Rare Unicode fallback name characters must also be reachable
    for (py, rare_char) in [("yu", "玙"), ("sheng", "晟"), ("han", "晗")] {
        let cands = collect_all_paged_candidates(&mut engine, sid, py);
        assert!(
            cands.iter().any(|c| c == rare_char),
            "missing Unicode fallback char `{rare_char}` for `{py}`"
        );
    }

    // 3. `ue <-> ve` default ON & core neural sentences
    let lue = type_and_wait_top1(&mut engine, sid, "lueguo");
    assert!(
        matches!(lue.as_str(), "略过" | "掠过"),
        "expected `lueguo` -> 略过|掠过, got {lue}"
    );
    assert_eq!(type_and_wait_top1(&mut engine, sid, "nuedai"), "虐待");
    assert_eq!(
        type_and_wait_top1(&mut engine, sid, "nihaoshijie"),
        "你好世界"
    );
    assert_eq!(
        type_and_wait_top1(&mut engine, sid, "jintiantianqizhenbucuo"),
        "今天天气真不错"
    );

    // 3b. Phase 1 v0.27.0: Zero-Shift Modeless Bilingual Mixing + Live Screen Entity Bus
    let dev_sid = engine.create_session("com.mitchellh.ghostty");
    assert_eq!(
        type_and_wait_top1(&mut engine, dev_sid, "bangworeviewzhegepr"),
        "帮我 review 这个 PR"
    );
    assert_eq!(
        type_and_wait_top1(&mut engine, dev_sid, "kankanlog"),
        "看看 log"
    );
    assert_eq!(
        type_and_wait_top1(&mut engine, dev_sid, "xiugebug"),
        "修个 bug"
    );
    assert_eq!(
        type_and_wait_top1(&mut engine, dev_sid, "yongrustxiegecli"),
        "用 Rust 写个 CLI"
    );
    assert_eq!(
        type_and_wait_top1(&mut engine, dev_sid, "qwenmoxingzhichiduoyuyantuili"),
        "Qwen 模型支持多语言推理"
    );
    assert_eq!(
        type_and_wait_top1(&mut engine, dev_sid, "jiezhucopilotbuquanyangbandaima"),
        "借助 Copilot 补全样板代码"
    );
    // Live screen/clipboard entity bus feeds Route-A sentence decoding!
    let ingested = engine.ingest_live_context_text("BidirEditTagger.rs — Clade 陈晓岚");
    assert!(ingested >= 3);
    assert_eq!(
        type_and_wait_top1(&mut engine, dev_sid, "yongcladejilu"),
        "用 Clade 记录"
    );
    assert_eq!(
        type_and_wait_top1(&mut engine, dev_sid, "geichenxiaolanfaxiaoxi"),
        "给陈晓岚发消息"
    );
    engine.clear_live_context();

    // 3c. PM-24 Bar Exactness Contract: untyped `MatchKind::Completion` must NEVER appear in the
    // numbered candidate bar (Tab-only trigger).
    for probe in ["wozhengchang", "wozhenchang", "chuangqianmingyue", "MacB"] {
        engine.reset_session(sid);
        let mut resp = chime_core::EngineResponse::default();
        for ch in probe.bytes() {
            resp = engine.process_key(sid, ascii_key(ch), 1_700_000_000);
        }
        assert!(
            resp.candidates
                .iter()
                .all(|c| c.kind != MatchKind::Completion),
            "PM-24 violation: MatchKind::Completion leaked into numbered candidate bar for \
             `{probe}`: {:?}",
            resp.candidates
                .iter()
                .map(|c| (&c.text, c.kind))
                .collect::<Vec<_>>()
        );
    }
    engine.reset_session(sid);

    // 4. Xiaohe Shuangpin smoke check (`ni hc` -> `你好`, `vs go` -> `中国`)
    let mut sp_cfg = engine.config().clone();
    sp_cfg.scheme = ShuangpinScheme::Xiaohe;
    engine.update_config(sp_cfg).unwrap();
    assert_eq!(type_and_wait_top1(&mut engine, sid, "nihc"), "你好");
    assert_eq!(type_and_wait_top1(&mut engine, sid, "vsgo"), "中国");

    let mut full_cfg = engine.config().clone();
    full_cfg.scheme = ShuangpinScheme::Full;
    engine.update_config(full_cfg).unwrap();

    // 5. Online learning persistence across engine restart
    engine.reset_session(sid);
    for ch in b"nihao" {
        let _ = engine.process_key(sid, ascii_key(*ch), 1_700_000_000);
    }
    let committed = engine.process_key(sid, ascii_key(b' '), 1_700_000_000);
    assert_eq!(committed.committed_text, "你好");
    drop(engine);

    let reloaded = ChimeEngine::with_data_dir(support.path(), Some(&bundle_res)).unwrap();
    assert!(
        reloaded.status().learned_habits >= 1,
        "committed habit must persist in SQLite across restart"
    );

    println!(
        "E2E_KEYBOARD_CONTRACTS_OK: yan_cands={} word_entries={}",
        yan_cands.len(),
        status.word_entries
    );
}

#[test]
#[ignore = "E2E release gate: real-cadence typing CPU, main-thread latency & accuracy redlines"]
fn e2e_keyboard_cpu_and_latency_gate() {
    let bundle_res = resolve_bundle_resources();
    let support = tempfile::tempdir().unwrap();
    let mut engine = ChimeEngine::with_data_dir(support.path(), Some(&bundle_res)).unwrap();
    let sid = engine.create_session("com.apple.TextEdit");

    // Seed realistic personal habits so `UserStore` matches a real long-term user (catching any
    // accidental `RouteABeamCache` invalidation when personal entities exist!).
    for seed in [
        "nihao", "diannao", "ruanjian", "shurufa", "kaifa", "jiagou", "ceshi", "shenzhen",
    ] {
        for ch in seed.bytes() {
            let _ = engine.process_key(sid, ascii_key(ch), 1_700_000_000);
        }
        let _ = engine.process_key(sid, ascii_key(b' '), 1_700_000_000);
    }
    std::thread::sleep(Duration::from_millis(200));

    // Mix fast (105 ms/key, ~9.5 keys/s) and medium M2-Air (165 ms/key, ~6 keys/s) cadences so
    // both fixed-coalesce under-throttling AND over-throttling regressions are caught immediately.
    let sentences = [
        (
            "jintiantianqizhenbucuowomenqugongyuanzouyizou",
            "今天天气真不错我们去公园走一走",
            105u64,
            250u64,
        ),
        (
            "zhongguorenmingongheguochengliyu",
            "中国人民共和国成立于",
            165u64,
            310u64,
        ),
        (
            "woshizhongguorenzhuzaishenzhenxihuankeyan",
            "我是中国人住在深圳喜欢科研",
            105u64,
            250u64,
        ),
        (
            "jintianxiawusandianbankaihuitaolunjiagou",
            "今天下午三点半开会讨论架构",
            105u64,
            250u64,
        ),
        (
            "zhegeshurufayongqilaihenliuchang",
            "这个输入法用起来很流畅",
            165u64,
            310u64,
        ),
    ];

    let wall_start = Instant::now();
    let mut key_lat_us: Vec<u128> = Vec::with_capacity(200);
    let mut exact_hits = 0usize;

    for (pinyin, expected, key_gap_ms, confirm_pause_ms) in sentences {
        for ch in pinyin.bytes() {
            let t0 = Instant::now();
            let _ = engine.process_key(sid, ascii_key(ch), 1_700_000_010);
            key_lat_us.push(t0.elapsed().as_micros());
            std::thread::sleep(Duration::from_millis(key_gap_ms));
            let _ = engine.poll_async_rerank(sid);
        }
        // Realistic human confirmation pause before Space commit.
        std::thread::sleep(Duration::from_millis(confirm_pause_ms));
        let _ = engine.poll_async_rerank(sid);
        let commit = engine.process_key(sid, ascii_key(b' '), 1_700_000_020);
        println!(
            "  [TYPING {key_gap_ms}ms/key] {pinyin} -> {}",
            commit.committed_text
        );
        if commit.committed_text == expected {
            exact_hits += 1;
        }
        assert!(
            !commit.committed_text.is_empty()
                && commit
                    .committed_text
                    .chars()
                    .all(|c| ('\u{4E00}'..='\u{9FA5}').contains(&c)),
            "sentence commit must be clean Chinese, got {:?}",
            commit.committed_text
        );
        std::thread::sleep(Duration::from_millis(150));
        let _ = engine.poll_async_rerank(sid);
    }

    let wall_s = wall_start.elapsed().as_secs_f64();
    key_lat_us.sort_unstable();
    let p50_ms = key_lat_us[key_lat_us.len() / 2] as f64 / 1000.0;
    let p95_ms = key_lat_us[(key_lat_us.len() * 95) / 100] as f64 / 1000.0;
    let max_ms = *key_lat_us.last().unwrap_or(&0) as f64 / 1000.0;

    println!(
        "E2E_TYPING_METRICS: keys={} wall_s={wall_s:.2} p50_ms={p50_ms:.2} p95_ms={p95_ms:.2} \
         max_ms={max_ms:.2} exact={exact_hits}/{}",
        key_lat_us.len(),
        sentences.len()
    );

    assert!(
        p50_ms < 8.0,
        "main-thread keystroke p50 latency regression: {p50_ms:.2} ms >= 8.0 ms"
    );
    assert!(
        p95_ms < 15.0,
        "main-thread long-sentence (32..45 byte) p95 latency regression: {p95_ms:.2} ms >= 15.0 ms"
    );
    assert!(
        exact_hits == sentences.len(),
        "long-sentence neural top-1 regression: {exact_hits}/{} exact matches",
        sentences.len()
    );
}
