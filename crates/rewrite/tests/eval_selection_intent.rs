//! Apples-to-apples Gate-5 benchmark comparing the legacy 750-line hardcoded `intent.rs` router
//! against the 1-token `Qwen3-1.7B` Selection Intent Gate (`COMMAND` vs `INSERT`) on
//! `benchmarks/selection_intent_eval_60.jsonl`.

#![allow(clippy::expect_used, clippy::cast_precision_loss)]

use std::{path::Path, time::Instant};

use chime_rewrite::{Qwen3RewriteModel, SelectionIntent, classify_selection_intent};
use serde::Deserialize;

#[derive(Deserialize)]
struct IntentRow {
    id: String,
    lang: String,
    cat: String,
    expected: String,
    selected: String,
    spoken: String,
}

#[test]
fn baseline_hardcoded_intent_eval_60() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/selection_intent_eval_60.jsonl");
    let raw = std::fs::read_to_string(&path).expect("read selection_intent_eval_60.jsonl");
    let rows: Vec<IntentRow> = raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("parse intent row"))
        .collect();

    let (mut rewrite_ok, mut rewrite_total, mut replace_ok, mut replace_total) =
        (0usize, 0usize, 0usize, 0usize);
    for r in &rows {
        let pred = match classify_selection_intent(&r.selected, &r.spoken, false) {
            SelectionIntent::Rewrite { .. } => "REWRITE",
            SelectionIntent::DirectReplace => "REPLACE",
        };
        let ok = pred == r.expected;
        if r.expected == "REWRITE" {
            rewrite_total += 1;
            rewrite_ok += usize::from(ok);
        } else {
            replace_total += 1;
            replace_ok += usize::from(ok);
        }
        if !ok {
            println!(
                "[HEURISTIC MISS {} {} {}] exp={} pred={} | spoken={:?}",
                r.id, r.lang, r.cat, r.expected, pred, r.spoken
            );
        }
    }
    println!(
        "=== Legacy 750-line Hardcoded intent.rs (60 blind cases) ===\nREWRITE: {}/{} ({:.1}%), \
         REPLACE: {}/{} ({:.1}%), TOTAL: {}/60 ({:.1}%)",
        rewrite_ok,
        rewrite_total,
        100.0 * rewrite_ok as f64 / rewrite_total.max(1) as f64,
        replace_ok,
        replace_total,
        100.0 * replace_ok as f64 / replace_total.max(1) as f64,
        rewrite_ok + replace_ok,
        100.0 * (rewrite_ok + replace_ok) as f64 / rows.len().max(1) as f64,
    );
}

#[test]
#[ignore = "requires local Apple Silicon Metal 4-bit Qwen3-1.7B rewrite model"]
fn gate5_model_selection_intent_eval_60() {
    let model_dir = std::env::var("CHIME_REWRITE_MODEL_DIR").unwrap_or_else(|_| {
        let home = std::env::var("HOME").expect("HOME");
        format!(
            "{home}/Library/Application Support/Chime/rewrite-models/qwen3-1.7b-instruct-4bit-g64"
        )
    });
    let model = Qwen3RewriteModel::load(Path::new(&model_dir)).expect("load rewrite model");

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/selection_intent_eval_60.jsonl");
    let raw = std::fs::read_to_string(&path).expect("read selection_intent_eval_60.jsonl");
    let rows: Vec<IntentRow> = raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("parse intent row"))
        .collect();

    // Warm up KV prefix cache once (production worker is always resident).
    let _ = model.run_selection_intent_gate("warmup", "warmup");

    let (mut rewrite_ok, mut rewrite_total, mut replace_ok, mut replace_total) =
        (0usize, 0usize, 0usize, 0usize);
    let mut lat_ms: Vec<f64> = Vec::with_capacity(rows.len());
    for r in &rows {
        let t0 = Instant::now();
        let (dec, _) = model
            .run_selection_intent_gate(&r.selected, &r.spoken)
            .expect("selection intent gate");
        lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        let pred = match dec {
            SelectionIntent::Rewrite { .. } => "REWRITE",
            SelectionIntent::DirectReplace => "REPLACE",
        };
        let ok = pred == r.expected;
        if r.expected == "REWRITE" {
            rewrite_total += 1;
            rewrite_ok += usize::from(ok);
        } else {
            replace_total += 1;
            replace_ok += usize::from(ok);
        }
        if !ok {
            println!(
                "[MODEL MISS {} {} {}] exp={} pred={} | sel={:?} | spoken={:?}",
                r.id, r.lang, r.cat, r.expected, pred, r.selected, r.spoken
            );
        }
    }
    lat_ms.sort_by(f64::total_cmp);
    let p50 = lat_ms.get(lat_ms.len() / 2).copied().unwrap_or(0.0);
    let p95 = lat_ms
        .get((lat_ms.len() * 95) / 100)
        .copied()
        .unwrap_or(0.0);
    println!(
        "=== Qwen3-1.7B 1-Token Selection Intent Gate (Metal Q4, 60 blind cases) ===\nREWRITE: \
         {}/{} ({:.1}%), REPLACE: {}/{} ({:.1}%), TOTAL: {}/60 ({:.1}%) | p50={:.1}ms, p95={:.1}ms",
        rewrite_ok,
        rewrite_total,
        100.0 * rewrite_ok as f64 / rewrite_total.max(1) as f64,
        replace_ok,
        replace_total,
        100.0 * replace_ok as f64 / replace_total.max(1) as f64,
        rewrite_ok + replace_ok,
        100.0 * (rewrite_ok + replace_ok) as f64 / rows.len().max(1) as f64,
        p50,
        p95,
    );
}
