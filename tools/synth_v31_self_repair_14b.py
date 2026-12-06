#!/usr/bin/env python3
"""
DES-372 Stage 1: Multilingual Spoken Self-Repair & Hard-Negative Corpus Synthesis (`Qwen/Qwen3-14B`).

Synthesizes ~8,000–12,000 verified (draft, target, need_repair, lang, category) pairs covering:
  - Pure English spoken self-repairs (in-place slot replacement, time/date/person/location/action
    changes, restarts across arbitrary natural phrasings — no keyword hardcoding!)
  - Pure Chinese spoken self-repairs (原地槽位替换、语序重组、口语更正)
  - Chinese-English code-switched spoken self-repairs (engineering, PRs, staging/prod, meetings)
  - Hard Negatives (~30%): normal negations & spoken phrases containing words like `no`, `not`,
    `wait`, `actually`, `sorry`, `I mean`, `不是`, `不对`, `算了`, `等一下` where `need_repair=false`
    and `target == draft` verbatim!

Strictly blocks any overlap with `benchmarks/voice_self_repair_eval_100.jsonl` and pushes
immediately to `mlpupil/chime-models:voice/datasets/v31_self_repair_14b.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HF_REPO = "mlpupil/chime-models"
WORK_DEFAULT = pathlib.Path("/content/work_self_repair")

SYSTEM_PROMPT = (
    "You are a synthetic speech-dictation dataset generator.\n"
    "Output ONLY a valid JSON array of objects, with no markdown fences, no commentary, "
    "and no extra text.\n"
    "Each object MUST have exact keys: \"draft\" (string), \"target\" (string), \"need_repair\" (boolean)."
)

# Diverse domain + phrasing scenarios to guarantee broad generalization beyond any fixed keyword list.
SCENARIOS: List[Tuple[str, str, bool, str]] = [
    (
        "en",
        "schedule_slot_replace",
        True,
        "Generate 12 realistic English voice dictation utterances where the speaker changes a time, "
        "date, day of week, or meeting location mid-sentence or at the end of the sentence, requiring "
        "in-place slot replacement (e.g. 'let's meet at 2 p.m. Wednesday, actually 3:30 p.m.' -> "
        "'Let's meet at 3:30 p.m. Wednesday.'). Vary the natural spoken cue widely (no, wait, actually, "
        "sorry, I meant, make that, oops, scratch that, or rather, hold on, let's do). "
        "Keep every uncorrected word verbatim. Set need_repair=true.",
    ),
    (
        "en",
        "person_entity_replace",
        True,
        "Generate 12 realistic English voice dictation messages (email, Slack, tasks) where the speaker "
        "names the wrong person, team, company, or tool and corrects it later in the same sentence "
        "(in-place replacement, preserving all other wording and technical terms). Vary cues naturally. "
        "Set need_repair=true.",
    ),
    (
        "en",
        "number_metric_replace",
        True,
        "Generate 12 realistic English engineering or business dictation sentences where the speaker "
        "corrects a number, price, version, port, batch size, percentage, or file path mid-sentence. "
        "The target MUST contain the corrected value in the right grammatical slot and omit the retracted "
        "value and repair cue. Set need_repair=true.",
    ),
    (
        "en",
        "action_clause_restart",
        True,
        "Generate 12 realistic English voice dictation sentences where the speaker changes the verb, "
        "action, or second half of an instruction mid-sentence (e.g. 'delete the old logs, wait don't "
        "delete them, compress and archive them instead.' -> 'Compress and archive the old logs.'). "
        "Keep the speaker's natural register without over-paraphrasing. Set need_repair=true.",
    ),
    (
        "zh",
        "zh_time_place_slot",
        True,
        "生成 12 条真实的中文语音听写句子，说话人在句中或句尾改口替换了时间、日期、地点、楼层或会议室，"
        "需要将新值**原地替换**回原句正确语序（例如「后天上午九点出发，哦说错了，十点半」->「后天上午十点半出发。」）。"
        "口语改口表达要多样化（不对、不是、说错了、记错了、改一下、换成、算了还是、准确来说、等等、不好意思应该是、哦不）。"
        "其余未改口的内容逐字保留，不要润色。need_repair 设为 true。",
    ),
    (
        "zh",
        "zh_person_number_slot",
        True,
        "生成 12 条真实的中文职场/日常语音听写句子，说话人在句中改口替换了人名、部门、数量、金额、版本号或文件格式，"
        "输出需原地替换错词并去掉改口词（如「把报表发给财务部，呃不对，发给法务部」->「把报表发给法务部。」）。"
        "严格保留原文风格与未错部分，绝不编造新词。need_repair 设为 true。",
    ),
    (
        "zh",
        "zh_action_retract",
        True,
        "生成 12 条真实的中文口语听写句子，说话人在句中推翻了前面的动作、方向或条件（例如「把弹窗关掉，算了先留着吧」、"
        "「按价格从低到高排，我说反了，从高到低」），目标句子应自然流畅且忠实原意。need_repair 设为 true。",
    ),
    (
        "mixed",
        "mixed_eng_slot_replace",
        True,
        "生成 8 条真实的软件工程师中英混说语音听写句子（含 Git, PR, API, Docker, AWS, Python, Rust, Swift, "
        "staging, prod, batch size, latency, GPU, LoRA, Redis, Postgres, Xcode, Slack 等），"
        "说话人在句中用英文或中文改口词（wait, no, no wait, actually, sorry, I mean, scratch that, 不对, 哦不对, 改成）"
        "替换技术名词、版本号、数字、分支名或环境名。目标句子原地替换并保留所有未错中英文与大小写。need_repair 设为 true。",
    ),
    (
        "mixed",
        "mixed_action_restart",
        True,
        "生成 8 条中英混说职场/研发口语听写句子，说话人在句中改口换掉前面的工具、渠道或操作（例如「先跑一下 docker build，算了，直接跑 pytest 吧」、"
        "「把日志发到 Slack，wait no，贴到 GitHub issue 里」），目标句子去掉被撤回部分和改口词，流畅自然。need_repair 设为 true。",
    ),
    (
        "en",
        "en_hard_negative",
        False,
        "Generate 12 realistic English dictation sentences that NATURALLY contain words like 'no', 'not', "
        "'actually', 'wait', 'sorry', 'I mean', 'instead', 'rather', 'or', 'two times/dates together' "
        "as NORMAL semantics (NOT a speaker self-correction!). Examples: 'There is no easy way to fix this.', "
        "'Wait until CI finishes.', 'Actually, the new cache cut latency in half.', 'Let's keep both the "
        "2 p.m. and 4 p.m. slots.' MUST set target EQUAL to draft verbatim (no changes!) and need_repair=false.",
    ),
    (
        "zh",
        "zh_hard_negative",
        False,
        "生成 12 条真实的中文语音听写句子，句子里自然包含「不是」「不对」「算了」「等一下」「不要」「改成」「说错了」「准确来说」等词，"
        "但表达的是**正常语义而非说话人改口**（例如「不是说这个方案不好，而是成本太高。」「等一下看看日志再决定。」「算了账以后发现很划算。」"
        "「明天三点见客户，四点回公司开会。」）。target 必须与 draft 完全一致，need_repair 设为 false。",
    ),
    (
        "mixed",
        "mixed_hard_negative",
        False,
        "生成 12 条真实的工程师中英混说语音听写句子，包含正常的否定、转折或两个并列技术词/时间，但**没有说话人改口** "
        "（例如「不是说 CoreML 不能跑，而是内存预算只有 10 MB。」「等一下跑完 cargo test 再 push。」「不要把 debug 日志打到 prod 环境。」）。"
        "target 必须与 draft 完全一致，need_repair 设为 false。",
    ),
]


def normalize_for_dedup(text: str) -> str:
    return re.sub(r"[\s,.;:!?，。！？；：、\"'“”‘’()（）\-]+", "", text.strip().lower())


def load_blocklist(eval_path: Optional[pathlib.Path]) -> Set[str]:
    blocked: Set[str] = set()
    if eval_path and eval_path.is_file():
        for ln in eval_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            for k in ("draft", "expected", "target"):
                val = str(row.get(k, "")).strip()
                if val:
                    blocked.add(normalize_for_dedup(val))
    return blocked


def parse_json_array(raw: str) -> List[Dict[str, Any]]:
    txt = raw.strip()
    if "<think>" in txt and "</think>" in txt:
        txt = txt.split("</think>", 1)[1].strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt).strip()
    l_idx = txt.find("[")
    r_idx = txt.rfind("]")
    if l_idx >= 0 and r_idx > l_idx:
        try:
            arr = json.loads(txt[l_idx : r_idx + 1])
            if isinstance(arr, list):
                return [x for x in arr if isinstance(x, dict)]
        except json.JSONDecodeError:
            pass
    # Fallback: salvage complete JSON objects even if the trailing array bracket was truncated.
    recovered: List[Dict[str, Any]] = []
    for m in re.finditer(r"\{[^{}]*\}", txt):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "draft" in obj and "target" in obj:
                recovered.append(obj)
        except json.JSONDecodeError:
            continue
    return recovered


def validate_item(
    item: Dict[str, Any],
    expected_need_repair: bool,
    blocked: Set[str],
    seen: Set[str],
) -> Optional[Tuple[str, str, bool]]:
    draft = str(item.get("draft", "")).strip()
    target = str(item.get("target", "")).strip()
    need_repair = bool(item.get("need_repair", expected_need_repair))
    if not draft or not target or len(draft) < 6 or len(draft) > 220:
        return None
    if need_repair != expected_need_repair:
        return None
    if any(bad in draft or bad in target for bad in ("<think>", "</think>", "```", "Here is", "以下是")):
        return None
    nd = normalize_for_dedup(draft)
    nt = normalize_for_dedup(target)
    if not nd or not nt or nd in blocked or nt in blocked or nd in seen:
        return None
    if expected_need_repair:
        if nd == nt:
            return None
        ratio = len(target) / max(1, len(draft))
        if not (0.25 <= ratio <= 1.15):
            return None
    else:
        # Strict identity for hard negatives!
        target = draft
    seen.add(nd)
    return draft, target, expected_need_repair


def run_smoke_test() -> None:
    blocked = {normalize_for_dedup("let's do a meeting at 3 p.m. tomorrow afternoon, no, at 4 p.m.")}
    seen: Set[str] = set()
    sample = json.dumps(
        [
            {
                "draft": "let's do a meeting at 3 p.m. tomorrow afternoon, no, at 4 p.m.",
                "target": "Let's do a meeting at 4 p.m. tomorrow afternoon.",
                "need_repair": True,
            },
            {
                "draft": "ship the binary on Tuesday, wait, Wednesday morning.",
                "target": "Ship the binary on Wednesday morning.",
                "need_repair": True,
            },
        ]
    )
    rows = parse_json_array(f"<think>\n\n</think>\n{sample}")
    kept = [v for r in rows if (v := validate_item(r, True, blocked, seen)) is not None]
    assert len(kept) == 1 and "Wednesday" in kept[0][1], f"Unexpected smoke output: {kept}"
    print(f"[SMOKE-TEST PASS] blocklist_filtered=1 kept={len(kept)} sample={kept[0]}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=pathlib.Path, default=WORK_DEFAULT)
    ap.add_argument("--out-jsonl", type=pathlib.Path, default=WORK_DEFAULT / "v31_self_repair_14b.jsonl")
    ap.add_argument("--eval-blocklist", type=pathlib.Path, default=None)
    ap.add_argument("--teacher", type=str, default="Qwen/Qwen3-14B")
    ap.add_argument("--rounds", type=int, default=65, help="Rounds over 11 scenarios (~65*11*10 ≈ 7,000+ rows)")
    ap.add_argument("--batch-size", type=int, default=22)
    ap.add_argument("--hf-path", type=str, default="voice/datasets/v31_self_repair_14b.jsonl")
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--only-lang", type=str, default="", help="Optional comma-separated lang filter (e.g. mixed)")
    ap.add_argument("--append", action="store_true", help="Append new unique rows to existing --out-jsonl")
    ap.add_argument("--skip-hf-push", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    import torch
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    rng = random.Random(args.seed)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    blocked = load_blocklist(args.eval_blocklist)
    print(f"[Synth Gate-1] eval_blocklist={len(blocked)} entries loaded from {args.eval_blocklist}", flush=True)
    if args.eval_blocklist is not None:
        assert len(blocked) >= 100, f"Expected >=100 blocked eval strings, got {len(blocked)}"

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Synth] GPU={gpu_name} VRAM={vram_gb:.1f} GB loading {args.teacher}...", flush=True)

    tok = AutoTokenizer.from_pretrained(args.teacher, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.teacher,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    # Build diverse prompt jobs
    jobs: List[Tuple[str, str, bool, str]] = []
    topic_hints = [
        "software engineering & debugging",
        "calendar scheduling & meetings",
        "product design & UI feedback",
        "travel, flights, hotels, and restaurants",
        "finance, invoices, budgets, and metrics",
        "daily errands, reminders, and shopping",
        "team collaboration, Slack, and emails",
        "AI/ML training, GPUs, and benchmarks",
        "customer support and release operations",
        "writing, editing, and document review",
    ]
    only_langs = {x.strip() for x in args.only_lang.split(",") if x.strip()}
    active_scenarios = [s for s in SCENARIOS if not only_langs or s[0] in only_langs]
    assert active_scenarios, f"No scenarios matched --only-lang={args.only_lang!r}"
    for r_idx in range(args.rounds):
        for lang, cat, need_repair, base_instr in active_scenarios:
            hint = topic_hints[(r_idx + hash(cat)) % len(topic_hints)]
            prompt_user = (
                f"{base_instr}\n"
                f"Focus topic for this batch (#{r_idx + 1}): {hint}. "
                f"Make every sentence unique, natural, and conversational."
            )
            chat = (
                f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\n{prompt_user}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n"
            )
            jobs.append((lang, cat, need_repair, chat))
    rng.shuffle(jobs)

    seen: Set[str] = set()
    kept_rows: List[Dict[str, Any]] = []
    stats: Dict[str, int] = {"en_pos": 0, "zh_pos": 0, "mixed_pos": 0, "neg": 0}
    if args.append and args.out_jsonl.is_file():
        for ln in args.out_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            d = str(row.get("draft", "")).strip()
            if d:
                seen.add(normalize_for_dedup(d))
                kept_rows.append(row)
                if bool(row.get("need_repair")):
                    lg = str(row.get("lang", "en"))
                    stats[f"{lg}_pos"] = stats.get(f"{lg}_pos", 0) + 1
                else:
                    stats["neg"] += 1
        print(f"[Synth Append] loaded {len(kept_rows)} existing rows stats={stats}", flush=True)

    for start in range(0, len(jobs), args.batch_size):
        batch = jobs[start : start + args.batch_size]
        texts = [j[3] for j in batch]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(model.device)
        prompt_len = enc["input_ids"].shape[1]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                **enc,
                max_new_tokens=1152,
                do_sample=True,
                temperature=0.85,
                top_p=0.92,
                pad_token_id=tok.pad_token_id,
            )
        decoded = tok.batch_decode(gen[:, prompt_len:], skip_special_tokens=True)
        for (lang, cat, need_repair, _), raw_out in zip(batch, decoded):
            for obj in parse_json_array(raw_out):
                val = validate_item(obj, need_repair, blocked, seen)
                if val is None:
                    continue
                draft, target, nr = val
                kept_rows.append(
                    {
                        "lang": lang,
                        "category": cat,
                        "need_repair": nr,
                        "draft": draft,
                        "target": target,
                    }
                )
                if nr:
                    stats[f"{lang}_pos"] = stats.get(f"{lang}_pos", 0) + 1
                else:
                    stats["neg"] += 1

        if (start // args.batch_size + 1) % 4 == 0 or start + args.batch_size >= len(jobs):
            print(
                f"[Synth] {min(start + args.batch_size, len(jobs)):4d}/{len(jobs)} prompts "
                f"kept={len(kept_rows)} stats={stats} ({time.perf_counter() - t0:.0f}s)",
                flush=True,
            )

    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for row in kept_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"[Synth DONE] wrote {len(kept_rows)} clean rows to {args.out_jsonl} stats={stats} "
        f"elapsed={time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    assert len(kept_rows) >= 2000, f"Too few synthesized rows: {len(kept_rows)}"

    if not args.skip_hf_push:
        api = HfApi()
        api.upload_file(
            path_or_fileobj=str(args.out_jsonl),
            path_in_repo=args.hf_path,
            repo_id=HF_REPO,
            repo_type="model",
            commit_message=f"Upload DES-372 v31 14B multilingual self-repair corpus ({len(kept_rows)} rows)",
        )
        print(f"[HF Push] {args.out_jsonl.name} -> {HF_REPO}:{args.hf_path}", flush=True)


if __name__ == "__main__":
    main()
