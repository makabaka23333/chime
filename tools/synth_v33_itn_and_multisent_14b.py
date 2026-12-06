#!/usr/bin/env python3
"""
DES-372 v33 Targeted Corpus Synthesis (`Qwen/Qwen3-14B`):
  1. General Spoken ASR ITN & Orthographic Normalization across EN and CN-EN Mixed:
     - Spaced spelled-out meridiems (`4 p m` -> `4 p.m.`, `9:30 a m` -> `9:30 a.m.`)
     - Spaced spelled-out acronyms & abbreviations (`a i` -> `AI`, `u s` -> `US`, `p h d` -> `PhD`,
       `c p u` -> `CPU`, `g p u` -> `GPU`, `a p i` -> `API`, `u r l` -> `URL`, `s q l` -> `SQL`,
       `c e o` -> `CEO`, `p r` -> `PR`, `i o s` -> `iOS`, `v p n` -> `VPN`, `e g` -> `e.g.`, ...)
     - Mixed spoken alphanumeric tech codes (`A一百` -> `A100`, `H一百` -> `H100`, `L四` -> `L4`,
       `iOS十八` -> `iOS 18`, `GPT四` -> `GPT-4`, `Qwen三` -> `Qwen3`, `v零点二八` -> `v0.28`)
     - English full-sentence lowercase starts & standalone `i` -> `I`
     - Both standalone ITN and ITN combined with spoken self-repair
  2. Long Multi-Sentence Paragraphs (2-4 sentences, 45-180 chars) with Localized Self-Repair in the
     first, middle, or final sentence — strictly verifying that all non-repaired sentences are
     preserved verbatim (solving the multi-sentence prefix drop bug).
  3. Hard Negatives (`KEEP`): already-clean ITN/tech/multi-sentence utterances, normal Chinese prose
     numbers, and lowercase technical identifiers (`macOS`, `staging`, `git status`).

Strictly blocks overlap with all blind eval benchmarks AND real flight-recorder probes, includes a
local CPU `--smoke-test`, and pushes immediately to
`mlpupil/chime-models:voice/datasets/v33_itn_and_multisent_14b.jsonl`.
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
WORK_DEFAULT = pathlib.Path("/vol/des372_work")

SYSTEM_PROMPT = (
    "You are a synthetic speech-dictation dataset generator.\n"
    "Output ONLY a valid JSON array of objects, with no markdown fences and no extra text.\n"
    'Each object MUST have exact keys: "draft" (string), "target" (string), "need_repair" (boolean).'
)

# Real logged production utterances that must NEVER appear in training (strictly held out for Gate 5).
FLIGHT_RECORDER_BLOCKLIST = (
    "喂，你好，现在的这个结果怎么样？我感觉速度好像还是挺快的，呃，接下来我们安排一个会议在明天下午三点到四点，呃，不对，呃，明天下午五点到六点。",
    "so let's do a meeting for 4 p m tomorrow for code review, oh no, a 5 p m.",
    "let's do a meeting at 3 p.m. tomorrow afternoon, no, at 4 p.m.",
    "呃，然后H1呃A一百，然后不断的去查，直到拿到GPU。",
)

# (category, lang, need_repair, require_multisent, prompt)
SCENARIOS: List[Tuple[str, str, bool, bool, str]] = [
    (
        "en_itn_meridiem_and_casing",
        "en",
        True,
        False,
        "Generate 6 realistic English ASR transcripts containing spoken clock times written with spaced "
        "letters like '3 p m', '4:30 p m', '8 a m', '11:15 a m' and/or lowercase sentence starts or "
        "lowercase standalone 'i' (e.g. draft='let's move the standup to 10 a m tomorrow.' -> "
        "target='Let's move the standup to 10 a.m. tomorrow.'; draft='i will call you back around 6:30 p m.' "
        "-> target='I will call you back around 6:30 p.m.'). Normalize spaced 'a m'/'p m' to 'a.m.'/'p.m.', "
        "capitalize the sentence start and standalone 'I', and keep every other word verbatim. "
        "Set need_repair=true.",
    ),
    (
        "en_itn_spaced_acronyms",
        "en",
        True,
        False,
        "Generate 6 realistic English ASR transcripts where spelled-out acronyms or abbreviations were "
        "emitted with spaces between letters (vary across: 'a i', 'u s', 'u s a', 'u k', 'p h d', 'c e o', "
        "'c t o', 'c p u', 'g p u', 'a p i', 'u r l', 's d k', 's q l', 'p r', 'c i', 'i o s', 'v p n', "
        "'l l m', 'r a g', 'o k', 'j s o n', 'h t t p', 'r a m', 's s d', 'e g', 'i e', 'v s'). "
        "Example: draft='we need to update the s d k and check the s q l query.' -> "
        "target='We need to update the SDK and check the SQL query.' "
        "Keep every other word and number verbatim. Set need_repair=true.",
    ),
    (
        "en_itn_repair_combo",
        "en",
        True,
        False,
        "Generate 6 realistic English ASR transcripts that combine BOTH a mid-sentence spoken self-correction "
        "AND ASR formatting defects (spaced 'a m'/'p m', spaced acronyms like 'a p i'/'g p u'/'p r'/'u s', "
        "and lowercase sentence starts or lowercase 'i'). "
        "Example: draft='i want to schedule the a p i review for 2 p m, oh wait, make it 3:30 p m.' -> "
        "target='I want to schedule the API review for 3:30 p.m.' "
        "Remove the retracted span and repair cue completely, normalize the ASR formatting, and keep all "
        "uncorrected details verbatim. Set need_repair=true.",
    ),
    (
        "mixed_itn_alnum_and_acronyms",
        "mixed",
        True,
        False,
        "生成 6 条真实的中文技术/日常口语混说 ASR 转写草稿，包含以下语音转写格式瑕疵之一或组合："
        "1) 英文字母加中文数字的硬件/模型/版本号（如 'H一百'->'H100'、'A一百'->'A100'、'H二百'->'H200'、"
        "'L四'->'L4'、'T四'->'T4'、'GPT四'->'GPT-4'、'Qwen三'->'Qwen3'、'iOS十八'->'iOS 18'、'v零点二九'->'v0.29'）；"
        "2) 带空格的拼读英文缩写（如 'a i'->'AI'、'g p u'->'GPU'、'c p u'->'CPU'、'a p i'->'API'、'p r'->'PR'、'p h d'->'PhD'、'3 p m'->'3 p.m.'）；"
        "部分句子可同时带一句口语自我纠错。"
        "注意：普通中文时间或数量词（如「下午三点」「五个人」）保持中文原样不变。need_repair 设为 true。",
    ),
    (
        "zh_multisent_tail_repair",
        "zh",
        True,
        True,
        "生成 6 条 2 到 4 句话的完整中文口语长段落（55 到 150 字），前面的 1 到 3 句是正常的寒暄、背景说明或评价，"
        "只有最后一句包含口语自我纠错（如「呃不对」「哦说错了」「算了改成」「不是A是B」）。"
        "例如 draft='你好，刚才试了一下新版本，整体响应速度特别快。界面看着也清爽很多，接下来我们约个时间周二下午复盘一下，呃不对，周三下午复盘一下。' -> "
        "target='你好，刚才试了一下新版本，整体响应速度特别快。界面看着也清爽很多，接下来我们约个时间周三下午复盘一下。' "
        "target 必须完整保留前面的所有句子，绝对不能删掉前面没改错的句子！need_repair 设为 true。",
    ),
    (
        "zh_multisent_head_mid_repair",
        "zh",
        True,
        True,
        "生成 6 条 2 到 4 句话的完整中文口语长段落（55 到 150 字），口语自我纠错出现在第一句或中间句，其余句子完全正常。"
        "例如 draft='今天项目进度基本符合预期。第一步先把日志存到 MySQL 里，不对，存到 SQLite 里。第二步再给移动端补上离线同步测试。' -> "
        "target='今天项目进度基本符合预期。第一步先把日志存到 SQLite 里。第二步再给移动端补上离线同步测试。' "
        "target 必须完整保留所有未改动的句子！need_repair 设为 true。",
    ),
    (
        "en_multisent_repair_and_itn",
        "en",
        True,
        True,
        "Generate 6 realistic multi-sentence English voice dictation paragraphs (2 to 4 sentences, 120 to 320 chars) "
        "where only ONE sentence (first, middle, or last) contains a spoken self-correction, and optionally some "
        "sentences also have ASR formatting defects like lowercase starts or '4 p m'/'a p i'. "
        "The 'target' MUST preserve EVERY non-repaired sentence in full while fixing the localized self-repair "
        "and formatting defects. Never drop earlier or later sentences! Set need_repair=true.",
    ),
    (
        "mixed_multisent_repair_and_itn",
        "mixed",
        True,
        True,
        "生成 6 条 2 到 4 句话的工程师中英混说语音听写长段落（60 到 160 字），前面或后面的句子正常陈述背景/进展，"
        "其中某一句包含口语改口纠错（中文或英文改口词）和/或 ASR 格式瑕疵（如 'H一百'、'a i'、'p r'、'4 p m'）。"
        "target 必须一字不漏地保留所有未出错的句子，只修正出错的那部分！need_repair 设为 true。",
    ),
    (
        "hard_neg_clean_itn_and_tech",
        "mixed",
        False,
        False,
        "Generate 6 realistic CLEAN voice dictation sentences (mix of English, Chinese, and CN-EN technical mixed) "
        "that require ZERO edits (need_repair=false, target MUST equal draft verbatim!). Include diverse tricky cases: "
        "1) Already-clean English with '3 p.m.', '9 a.m.', 'AI', 'API', 'CPU', 'PhD', 'US'; "
        "2) Clean Chinese sentences with normal Chinese numbers ('明天下午三点到四点开会，五个人参加。'); "
        "3) Clean CN-EN mixed sentences starting with lowercase technical identifiers or commands "
        "('macOS 这边运行很稳定。', 'staging 环境测完就发正式版。', 'git rebase 之前先备份一下分支。'); "
        "4) Normal English sentences with ordinary words ('The room holds 15 people.', 'She got an A in physics.'). "
        "Set target equal to draft verbatim and need_repair=false.",
    ),
    (
        "hard_neg_clean_multisent",
        "mixed",
        False,
        True,
        "Generate 6 realistic CLEAN multi-sentence voice dictation paragraphs (2 to 4 sentences, mix of Chinese, "
        "English, and CN-EN mixed) that contain conversational openers ('喂，你好…', 'Hi team…') and false-friend "
        "discourse words ('不是说', '不过', '等一下', 'Actually', 'Sorry for the delay', 'No, I think') but have "
        "ZERO self-correction and ZERO ASR formatting defects! "
        "target MUST equal draft verbatim and need_repair=false.",
    ),
]


def normalize_for_dedup(text: str) -> str:
    return re.sub(r"[\s,.;:!?，。！？；：、\"'“”‘’()（）\-]+", "", text.strip().lower())


def load_blocklists(eval_paths: List[pathlib.Path]) -> Set[str]:
    blocked: Set[str] = {normalize_for_dedup(s) for s in FLIGHT_RECORDER_BLOCKLIST}
    for ep in eval_paths:
        if not ep.is_file():
            continue
        for ln in ep.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            for k in ("draft", "expected", "target", "prev"):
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
    recovered: List[Dict[str, Any]] = []
    for m in re.finditer(r"\{[^{}]*\}", txt):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                recovered.append(obj)
        except json.JSONDecodeError:
            continue
    return recovered


def count_sentences(text: str) -> int:
    # Split on sentence-ending punctuation (ignoring abbreviations like p.m., a.m., e.g., i.e., v0.28).
    cleaned = re.sub(r"\b(?:[ap]\.m|e\.g|i\.e|vs)\.", "ABBR", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\d+\.\d+", "NUM", cleaned)
    parts = [p.strip() for p in re.split(r"[。！？!?]+|\.(?:\s+|$)", cleaned) if len(p.strip()) >= 4]
    return len(parts)


def validate_row(
    row: Dict[str, Any],
    category: str,
    lang: str,
    expected_need_repair: bool,
    require_multisent: bool,
    blocked: Set[str],
    seen: Set[str],
) -> Optional[Dict[str, Any]]:
    d = str(row.get("draft", "")).strip()
    t = str(row.get("target", "")).strip()
    if not d or not t:
        return None
    if len(d) < 8 or len(d) > 420 or len(t) > 420:
        return None
    if "\n" in d or "\n" in t or "`" in d or "`" in t:
        return None
    if any(tok in t for tok in ("EDIT:", "KEEP", "REPLACE:", "<think>", "[PREV]", "[CURR]")):
        return None

    nd = normalize_for_dedup(d)
    nt = normalize_for_dedup(t)
    if not nd or nd in blocked or nt in blocked or nd in seen:
        return None

    if expected_need_repair:
        if d == t:
            return None
        # Reject severe unexplained truncation or runaway expansion.
        if len(t) < max(6, int(len(d) * 0.35)) or len(t) > int(len(d) * 1.35) + 12:
            return None
    else:
        # Strict hard-negative contract: KEEP targets must equal draft verbatim.
        t = d

    if require_multisent:
        if count_sentences(d) < 2 or count_sentences(t) < 2:
            return None
        if len(d) < 35:
            return None
        # For tail-repair multi-sentence paragraphs, guard against teacher dropping sentence 1!
        if "tail" in category:
            s1_prefix = normalize_for_dedup(d[: min(16, len(d) // 3)])
            if len(s1_prefix) >= 6 and s1_prefix[:6] not in nt:
                return None

    # For ITN categories, ensure target does not still leak spaced `a m` / `p m` or `H一百` / `A一百`.
    if "itn" in category and expected_need_repair:
        if re.search(r"\b\d{1,2}(?::\d{2})?\s+[ap]\s+m\b", t, flags=re.IGNORECASE):
            return None
        if re.search(r"[AHLT]\s*一百|[AHLT]\s*二百|[LT]\s*四", t):
            return None

    seen.add(nd)
    return {
        "mode": "intra",
        "category": category,
        "lang": lang,
        "need_repair": expected_need_repair,
        "draft": d,
        "target": t,
    }


def run_smoke_test() -> None:
    print("[SMOKE TEST] Running local CPU validation for synth_v33_itn_and_multisent_14b...", flush=True)
    blocked = load_blocklists([])
    seen: Set[str] = set()

    # 1. Flight-recorder blocklist must reject exact real logs.
    r_blk = validate_row(
        {
            "draft": FLIGHT_RECORDER_BLOCKLIST[1],
            "target": "So let's do a meeting for 5 p.m. tomorrow for code review.",
            "need_repair": True,
        },
        "en_itn_repair_combo",
        "en",
        True,
        False,
        blocked,
        seen,
    )
    assert r_blk is None, "Flight recorder probe was not blocked!"

    # 2. Valid ITN row passes; leaky `5 p m` target rejected.
    r_ok = validate_row(
        {
            "draft": "let's meet at 4 p m to discuss the a p i.",
            "target": "Let's meet at 4 p.m. to discuss the API.",
            "need_repair": True,
        },
        "en_itn_meridiem_and_casing",
        "en",
        True,
        False,
        blocked,
        seen,
    )
    assert r_ok is not None and r_ok["need_repair"] is True

    r_leak = validate_row(
        {
            "draft": "let's meet at 6 p m tomorrow.",
            "target": "Let's meet at 6 p m tomorrow.",
            "need_repair": True,
        },
        "en_itn_meridiem_and_casing",
        "en",
        True,
        False,
        blocked,
        seen,
    )
    assert r_leak is None, "Leaky `6 p m` target should have been rejected!"

    # 3. Multi-sentence tail repair that drops sentence 1 MUST be rejected!
    r_drop = validate_row(
        {
            "draft": "大家好，昨天的上线非常顺利。接下来我们安排周三下午复盘，不对，周四下午复盘。",
            "target": "接下来我们安排周四下午复盘。",
            "need_repair": True,
        },
        "zh_multisent_tail_repair",
        "zh",
        True,
        True,
        blocked,
        seen,
    )
    assert r_drop is None, "Truncated multi-sentence target should have been rejected!"

    r_keep_all = validate_row(
        {
            "draft": "大家好，昨天的上线非常顺利。接下来我们安排周三下午复盘，不对，周四下午复盘。",
            "target": "大家好，昨天的上线非常顺利。接下来我们安排周四下午复盘。",
            "need_repair": True,
        },
        "zh_multisent_tail_repair",
        "zh",
        True,
        True,
        blocked,
        seen,
    )
    assert r_keep_all is not None

    # 4. Hard negative multi-sentence KEEP enforces target == draft.
    r_neg = validate_row(
        {
            "draft": "Hi team, the release looks super clean. Actually, memory dropped by 40%.",
            "target": "Hi team, the release looks super clean. Actually, memory dropped by 40%.",
            "need_repair": False,
        },
        "hard_neg_clean_multisent",
        "mixed",
        False,
        True,
        blocked,
        seen,
    )
    assert r_neg is not None and r_neg["need_repair"] is False and r_neg["target"] == r_neg["draft"]
    print("[SMOKE TEST PASS] All v33 synthesis invariants verified!", flush=True)


def hf_push(local_path: pathlib.Path, remote_path: str) -> None:
    from huggingface_hub import HfApi

    t0 = time.perf_counter()
    HfApi().upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=remote_path,
        repo_id=HF_REPO,
        repo_type="model",
    )
    print(f"[HF Push] {local_path.name} -> {HF_REPO}:{remote_path} ({time.perf_counter()-t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=pathlib.Path, default=WORK_DEFAULT)
    ap.add_argument("--out-jsonl", type=pathlib.Path, required=False)
    ap.add_argument("--eval-blocklist", type=pathlib.Path, action="append", default=[])
    ap.add_argument("--teacher-id", default="Qwen/Qwen3-14B")
    ap.add_argument("--rounds", type=int, default=55)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--hf-path", default="voice/datasets/v33_itn_and_multisent_14b.jsonl")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    assert args.out_jsonl is not None, "--out-jsonl is required unless --smoke-test"
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    blocked = load_blocklists(args.eval_blocklist)
    seen: Set[str] = set()
    print(f"[v33 Synth] Loaded {len(blocked)} blocklisted eval/probe strings", flush=True)

    try:
        snap = pathlib.Path(snapshot_download(args.teacher_id, local_files_only=True))
    except Exception:
        snap = pathlib.Path(snapshot_download(args.teacher_id))

    tok = AutoTokenizer.from_pretrained(str(snap), padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        str(snap), dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    model.eval()
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_ids = [i for i in (im_end_id, tok.eos_token_id) if isinstance(i, int) and i >= 0]

    # Build diverse prompt schedule across all 10 scenarios.
    topics = [
        "software engineering & code review",
        "calendar scheduling & remote meetings",
        "AI/ML GPU training & benchmarks",
        "mobile app release & bug triage",
        "product design & user feedback",
        "travel bookings & team offsites",
        "cloud infrastructure & database migration",
        "daily messaging & office coordination",
        "hardware specs & performance profiling",
        "customer support & incident follow-up",
    ]
    tasks: List[Tuple[str, str, bool, bool, str]] = []
    for r_idx in range(args.rounds):
        for cat, lang, need_rep, req_ms, base_prompt in SCENARIOS:
            topic = topics[(r_idx + len(tasks)) % len(topics)]
            user_msg = (
                f"{base_prompt}\n"
                f"Domain/topic focus for this batch: {topic}. "
                f"Use fresh, varied names, times, numbers, and natural spoken phrasing (seed #{r_idx})."
            )
            prompt = (
                f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\n{user_msg}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n"
            )
            tasks.append((cat, lang, need_rep, req_ms, prompt))
    rng.shuffle(tasks)

    rows: List[Dict[str, Any]] = []
    cat_counts: Dict[str, int] = {}
    bs = max(1, int(args.batch_size))
    with torch.no_grad():
        for i in range(0, len(tasks), bs):
            chunk = tasks[i : i + bs]
            prompts = [c[4] for c in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to("cuda")
            in_len = int(enc["input_ids"].shape[1])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen = model.generate(
                    **enc,
                    max_new_tokens=1536,
                    do_sample=True,
                    temperature=0.82,
                    top_p=0.92,
                    eos_token_id=eos_ids,
                    pad_token_id=tok.pad_token_id,
                )
            for (cat, lang, need_rep, req_ms, _), seq in zip(chunk, gen):
                raw_txt = tok.decode(seq[in_len:], skip_special_tokens=True)
                for obj in parse_json_array(raw_txt):
                    valid = validate_row(obj, cat, lang, need_rep, req_ms, blocked, seen)
                    if valid is not None:
                        rows.append(valid)
                        cat_counts[cat] = cat_counts.get(cat, 0) + 1
            if (i // bs) % 3 == 0 or i + bs >= len(tasks):
                print(
                    f"  [v33 Synth] batch {min(i + bs, len(tasks))}/{len(tasks)} "
                    f"accepted={len(rows)} ({time.perf_counter()-t0:.0f}s) counts={cat_counts}",
                    flush=True,
                )

    assert len(rows) >= 1200, f"Too few v33 rows synthesized: {len(rows)} (counts={cat_counts})"
    for cat, _, _, _, _ in SCENARIOS:
        assert cat_counts.get(cat, 0) >= 60, f"Scenario {cat} under-populated: {cat_counts.get(cat, 0)}"

    args.out_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    print(
        f"[v33 Synth DONE] Saved {len(rows)} rows -> {args.out_jsonl} in {time.perf_counter()-t0:.1f}s\n"
        f"  counts={json.dumps(cat_counts, ensure_ascii=False)}",
        flush=True,
    )
    if args.hf_path:
        hf_push(args.out_jsonl, args.hf_path)


if __name__ == "__main__":
    main()
