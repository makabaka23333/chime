#!/usr/bin/env python3
"""
Wave 2 Corpus Synthesis (`Qwen/Qwen3-14B`):
Synthesizes ~2,400 diverse ZH/EN/Mixed training pairs covering the remaining voice heuristics so
`Rewrite LoRA v7` (with true 4-bit `embed_tokens` + `lm_head` parity!) replaces ~2,000 lines of
hardcoded postprocessing rules:
  1. 4th 1-token action `CANCEL`: spoken abort / discard utterances (`算了别发了`, `取消`, `当我没说`,
     `Never mind, cancel that`, `Scratch all of that, forget it`, mid-utterance abort) PLUS rich
     hard negatives containing `算了`/`取消`/`不要`/`作废`/`cancel`/`never mind`/`forget` in normal
     prose that MUST stay `KEEP`!
  2. ASR English spelling typos (`improove` -> `improve`, `recieve` -> `receive`, doubled vowels/letters).
  3. Strict uppercase acronym & English sentence-initial capitalization (`g p u` -> `GPU`, `a i` -> `AI`,
     `let's ... 3 p m` -> `Let's ... 3 p.m.`, `i think ...` -> `I think ...`).
  4. Spoken filenames, versions, dotted numbers, and model names (`v 零点二八` -> `v0.28`,
     `cargo 点 toml` -> `Cargo.toml`, `readme 点 md` -> `README.md`, `agents 点 md` -> `AGENTS.md`,
     `Qwen三 一点七B` -> `Qwen3 1.7B`).
  5. Parallel self-repairs (`在不同的输入法下面不是，不同的字体下面` -> `在不同的字体下面`) and
     comma-separated clause stutters/restarts (`我们明天，我们明天上午十点...` -> `我们明天上午十点...`).

Strictly blocklists ALL eval suites + real flight-recorder probes, includes `--smoke-test`.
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

WORK_DEFAULT = pathlib.Path("/content/chime_w2")

SYSTEM_PROMPT = (
    "You are a synthetic speech-dictation dataset generator.\n"
    "Output ONLY a valid JSON array of objects, with no markdown fences and no extra text.\n"
    'Each object MUST have exact keys: "draft" (string), "target" (string), "action" (string: "CANCEL", "EDIT", or "KEEP").'
)

FLIGHT_RECORDER_BLOCKLIST = (
    "喂，你好，现在的这个结果怎么样？我感觉速度好像还是挺快的，呃，接下来我们安排一个会议在明天下午三点到四点，呃，不对，呃，明天下午五点到六点。",
    "so let's do a meeting for 4 p m tomorrow for code review, oh no, a 5 p m.",
    "let's do a meeting at 3 p.m. tomorrow afternoon, no, at 4 p.m.",
    "呃，然后H1呃A一百，然后不断的去查，直到拿到GPU。",
    "一个长文在不同的输入法下面不是，不同的字体下面怎么样才能显示得干净漂亮？",
)

# (category, lang, expected_action, prompt)
SCENARIOS: List[Tuple[str, str, str, str]] = [
    (
        "cancel_zh_and_mixed",
        "zh",
        "CANCEL",
        "生成 8 条真实的中文或中英混说语音听写「整句取消/放弃发送」草稿：说话人开口说了几个字或半句话，或者直接说不想发了、"
        "取消、算了别发了、当我没说、作废、删掉算了、cancel 掉、never mind 不发了等，意图是**彻底丢弃整条语音，不上屏任何文字**。"
        "例如 draft='呃，算了别发了。'、draft='明天下午开会那个，算了算了取消吧。'、draft='当我没说，刚才那句不要了。'。"
        "action 设为 'CANCEL'，target 设为空字符串 ''。",
    ),
    (
        "cancel_en",
        "en",
        "CANCEL",
        "Generate 8 realistic English voice dictation ABORT / DISCARD utterances where the speaker decides "
        "not to send/insert anything at all (either a short cancel command like 'Never mind, cancel that.', "
        "'Forget it, don't send that.', 'Scratch all of that.', or starting a sentence then aborting: "
        "'Hey can you send me the... actually never mind, cancel it.'). "
        "Set action='CANCEL' and target=''.",
    ),
    (
        "cancel_hard_neg_keep",
        "mixed",
        "KEEP",
        "Generate 8 realistic CLEAN voice dictation sentences (mix of ZH, EN, and CN-EN Mixed) that contain "
        "cancel/discard-looking words (`算了`, `取消`, `不要`, `作废`, `别发`, `cancel`, `never mind`, `forget`, `scratch`) "
        "used as NORMAL content — NOT aborting the dictation! Examples: '取消按钮放在左下角更合理。', "
        "'如果算了账太贵我们就换方案。', '不要直接修改生产数据库。', 'Please cancel the duplicate CI run.', "
        "'Never mind the warnings, tests passed.', 'Don't forget to update the changelog.' "
        "Set action='KEEP' and target equal to draft verbatim.",
    ),
    (
        "en_asr_typos_and_strict_casing",
        "en",
        "EDIT",
        "Generate 8 realistic English ASR transcripts with EITHER (a) ASR spelling typos like doubled letters "
        "('improove'->'improve', 'recieve'->'receive', 'occured'->'occurred', 'seperate'->'separate', "
        "'definately'->'definitely', 'databse'->'database', 'performace'->'performance') OR "
        "(b) lowercase sentence starts / lowercase standalone 'i' combined with spaced meridiems ('3 p m'->'3 p.m.', "
        "'8:30 a m'->'8:30 a.m.') or spaced acronyms ('a p i'->'API', 'g p u'->'GPU', 'c p u'->'CPU', 'a i'->'AI', "
        "'u r l'->'URL', 'p r'->'PR'). Target MUST capitalize the first word of every sentence, capitalize standalone 'I', "
        "uppercase all acronyms (GPU, AI, API, CPU, URL, PR), and fix typos while keeping all other words verbatim. "
        "Set action='EDIT'.",
    ),
    (
        "mixed_upper_acronyms_and_codes",
        "mixed",
        "EDIT",
        "生成 8 条中英混说技术口语 ASR 草稿，包含以下瑕疵之一或组合："
        "1) 空格分隔的小写英文缩写，目标句必须输出**标准全大写**（如 'g p u'->'GPU'、'a i'->'AI'、'c p u'->'CPU'、'a p i'->'API'、'p r'->'PR'、's q l'->'SQL'、'c i'->'CI'、'u r l'->'URL'）；"
        "2) 字母+中文数字的版本号或模型/硬件代号（如 'v 零点二八点二'->'v0.28.2'、'Qwen三 一点七B'->'Qwen3 1.7B'、'H一百'->'H100'、'A一百'->'A100'、'iOS十八'->'iOS 18'）；"
        "3) 口语念出的文件名/扩展名（如 'cargo 点 toml'->'Cargo.toml'、'readme 点 md'->'README.md'、'agents 点 md'->'AGENTS.md'、'package 点 json'->'package.json'）。"
        "注意：普通中文时间数量词（下午三点、五个人）保持中文不变。action 设为 'EDIT'。",
    ),
    (
        "zh_parallel_repair_and_stutters",
        "zh",
        "EDIT",
        "生成 8 条真实的中文口语听写草稿，包含以下两类口语现象之一："
        "1) 平行结构自纠错（如「在老的架构下面不是，新的架构下面怎么部署」->「在新的架构下面怎么部署」；"
        "「把左边的按钮不是，右边的按钮调大一点」->「把右边的按钮调大一点」）；"
        "2) 句首或句中卡顿重启重复（如「我们下周，我们下周一早上九点同步一下进度。」->「我们下周一早上九点同步一下进度。」；"
        "「这个接口我感觉，我感觉可以再加一层缓存。」->「这个接口我感觉可以再加一层缓存。」）。"
        "保留所有未出错内容，action 设为 'EDIT'。",
    ),
    (
        "clean_tech_and_prose_keep",
        "mixed",
        "KEEP",
        "Generate 8 realistic ALREADY-CLEAN voice dictation sentences (mix of ZH, EN, Mixed) that require ZERO edits: "
        "properly capitalized English with 'API', 'GPU', 'AI', '3 p.m.', '9:30 a.m.', 'v0.28.2'; clean mixed sentences "
        "with 'Cargo.toml', 'README.md', 'macOS 14', 'staging', 'prod', 'git status'; and clean Chinese prose with "
        "normal Chinese numbers ('三点半', '四十五分钟', '二十三毫秒') and discourse phrases ('不是说…而是…'). "
        "Set action='KEEP' and target equal to draft verbatim.",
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
                v = str(row.get(k, "")).strip()
                if v:
                    blocked.add(normalize_for_dedup(v))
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


def validate_row(
    row: Dict[str, Any],
    category: str,
    lang: str,
    expected_action: str,
    blocked: Set[str],
    seen: Set[str],
) -> Optional[Dict[str, Any]]:
    d = str(row.get("draft", "")).strip()
    t = str(row.get("target", "")).strip()
    if not d or len(d) < 4 or len(d) > 360 or "\n" in d or "`" in d:
        return None
    if any(tok in d for tok in ("EDIT:", "KEEP", "REPLACE:", "CANCEL", "<think>", "[PREV]", "[CURR]")):
        return None

    nd = normalize_for_dedup(d)
    if not nd or nd in blocked or nd in seen:
        return None

    if expected_action == "CANCEL":
        t = ""
    elif expected_action == "KEEP":
        t = d
    else:
        if not t or t == d or len(t) > 360 or "\n" in t or "`" in t:
            return None
        if any(tok in t for tok in ("EDIT:", "KEEP", "REPLACE:", "CANCEL", "<think>")):
            return None
        nt = normalize_for_dedup(t)
        if nt in blocked:
            return None
        if len(t) < max(4, int(len(d) * 0.35)) or len(t) > int(len(d) * 1.35) + 12:
            return None
        # Reject lowercase acronym leaks in target when draft had spaced acronyms.
        if re.search(r"\b(?:g p u|a i|c p u|a p i|u r l|p r|s q l)\b", d, flags=re.IGNORECASE):
            if re.search(r"\b(?:gpu|ai|cpu|api|url|sql)\b", t):
                return None
        # Reject English lowercase sentence-start leaks in `en_asr_typos_and_strict_casing`.
        if category == "en_asr_typos_and_strict_casing":
            if t[0].islower() or re.search(r"\bi\b", t):
                return None

    seen.add(nd)
    return {
        "mode": "cancel_itn",
        "category": category,
        "lang": lang,
        "action": expected_action,
        "draft": d,
        "target": t,
    }


def run_smoke_test() -> None:
    print("[SMOKE TEST] Running local CPU validation for synth_v35_cancel_and_full_itn_14b...", flush=True)
    eval_p = pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "voice_cancel_and_full_itn_eval_40.jsonl"
    blocked = load_blocklists([eval_p])
    seen: Set[str] = set()

    # Eval leakage blocked
    assert (
        validate_row(
            {"draft": "Never mind, cancel that.", "target": "", "action": "CANCEL"},
            "cancel_en",
            "en",
            "CANCEL",
            blocked,
            seen,
        )
        is None
    )
    # Valid CANCEL passes
    r_cn = validate_row(
        {"draft": "呃，算了，这段别发了。", "target": "", "action": "CANCEL"},
        "cancel_zh_and_mixed",
        "zh",
        "CANCEL",
        blocked,
        seen,
    )
    assert r_cn is not None and r_cn["action"] == "CANCEL" and r_cn["target"] == ""

    # Lowercase acronym leak (`gpu`) MUST be rejected!
    r_bad_acr = validate_row(
        {"draft": "测一下 g p u 占用", "target": "测一下 gpu 占用", "action": "EDIT"},
        "mixed_upper_acronyms_and_codes",
        "mixed",
        "EDIT",
        blocked,
        seen,
    )
    assert r_bad_acr is None, "Lowercase `gpu` leak should have been rejected!"

    r_good_acr = validate_row(
        {"draft": "测一下 g p u 占用", "target": "测一下 GPU 占用", "action": "EDIT"},
        "mixed_upper_acronyms_and_codes",
        "mixed",
        "EDIT",
        blocked,
        seen,
    )
    assert r_good_acr is not None and r_good_acr["target"] == "测一下 GPU 占用"

    # Lowercase English start leak MUST be rejected!
    assert (
        validate_row(
            {"draft": "let's meet at 5 p m.", "target": "let's meet at 5 p.m.", "action": "EDIT"},
            "en_asr_typos_and_strict_casing",
            "en",
            "EDIT",
            blocked,
            seen,
        )
        is None
    )
    print("[SMOKE TEST PASS] All v35 cancel/typo/ITN invariants verified!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=pathlib.Path, default=WORK_DEFAULT)
    ap.add_argument("--out-jsonl", type=pathlib.Path, required=False)
    ap.add_argument("--eval-blocklist", type=pathlib.Path, action="append", default=[])
    ap.add_argument("--teacher-id", default="Qwen/Qwen3-14B")
    ap.add_argument("--rounds", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--seed", type=int, default=20261207)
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
    print(f"[v35 Synth] Loaded {len(blocked)} blocklisted eval/probe strings", flush=True)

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

    topics = [
        "software engineering & PR review",
        "calendar & meeting scheduling",
        "AI/ML GPU training & benchmarks",
        "mobile app debugging & release",
        "office messaging & Slack/WeChat",
        "cloud infra, SQL, CI/CD",
        "daily life reminders & travel",
    ]
    tasks: List[Tuple[str, str, str, str]] = []
    for r_idx in range(args.rounds):
        for cat, lang, exp_act, base_prompt in SCENARIOS:
            topic = topics[(r_idx + len(tasks)) % len(topics)]
            user_msg = (
                f"{base_prompt}\n"
                f"Topic focus: {topic}. Use fresh varied wording (seed #{r_idx})."
            )
            prompt = (
                f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\n{user_msg}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n"
            )
            tasks.append((cat, lang, exp_act, prompt))
    rng.shuffle(tasks)

    rows: List[Dict[str, Any]] = []
    cat_counts: Dict[str, int] = {}
    bs = max(1, int(args.batch_size))
    with torch.no_grad():
        for i in range(0, len(tasks), bs):
            chunk = tasks[i : i + bs]
            prompts = [c[3] for c in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to("cuda")
            in_len = int(enc["input_ids"].shape[1])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen = model.generate(
                    **enc,
                    max_new_tokens=1280,
                    do_sample=True,
                    temperature=0.82,
                    top_p=0.92,
                    eos_token_id=eos_ids,
                    pad_token_id=tok.pad_token_id,
                )
            for (cat, lang, exp_act, _), seq in zip(chunk, gen):
                raw_txt = tok.decode(seq[in_len:], skip_special_tokens=True)
                for obj in parse_json_array(raw_txt):
                    valid = validate_row(obj, cat, lang, exp_act, blocked, seen)
                    if valid is not None:
                        rows.append(valid)
                        cat_counts[cat] = cat_counts.get(cat, 0) + 1
            if (i // bs) % 2 == 0 or i + bs >= len(tasks):
                print(
                    f"  [v35 Synth] batch {min(i + bs, len(tasks))}/{len(tasks)} "
                    f"accepted={len(rows)} ({time.perf_counter()-t0:.0f}s) counts={cat_counts}",
                    flush=True,
                )

    assert len(rows) >= 1200, f"Too few v35 rows synthesized: {len(rows)} (counts={cat_counts})"
    for cat, _, _, _ in SCENARIOS:
        assert cat_counts.get(cat, 0) >= 80, f"Scenario {cat} under-populated: {cat_counts.get(cat, 0)}"

    args.out_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    print(
        f"[v35 Synth DONE] Saved {len(rows)} rows -> {args.out_jsonl} in {time.perf_counter()-t0:.1f}s\n"
        f"  counts={json.dumps(cat_counts, ensure_ascii=False)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
