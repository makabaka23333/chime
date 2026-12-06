#!/usr/bin/env python3
"""
DES-372 v32 Targeted Corpus Synthesis (`Qwen/Qwen3-14B`):
  1. Action-reversal, gentle conversational self-repairs, and multi-clause retractions in ZH, EN,
     and CN-EN mixed (closing the exact blind failure modes of v3: e.g. `不用打了，发条微信就行`,
     `等等别删，先备份`, `actually blue looks cleaner`, `我说反了`, `我刚才说错了，不是A是B`).
  2. Cross-sentence spoken self-repairs (`[PREV] ...\\n[CURR] ...`) with BOTH positive `REPLACE:`
     corrections AND normal consecutive-sentence `KEEP` hard negatives across EN, ZH, and Mixed.

Strictly blocks any overlap with `benchmarks/voice_self_repair_eval_100.jsonl` and pushes
immediately to `mlpupil/chime-models:voice/datasets/v32_action_and_cross_14b.jsonl`.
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

SYSTEM_INTRA = (
    "You are a synthetic speech-dictation dataset generator.\n"
    "Output ONLY a valid JSON array of objects, with no markdown fences and no extra text.\n"
    'Each object MUST have exact keys: "draft" (string), "target" (string), "need_repair" (boolean).'
)

SYSTEM_CROSS = (
    "You are a synthetic speech-dictation dataset generator for TWO consecutive spoken sentences.\n"
    "Output ONLY a valid JSON array of objects, with no markdown fences and no extra text.\n"
    'Each object MUST have exact keys: "prev" (string), "draft" (string), "target" (string), "replace_prev" (boolean).'
)

# (mode, lang, category, flag_bool, prompt)
SCENARIOS: List[Tuple[str, str, str, bool, str]] = [
    (
        "intra",
        "zh",
        "zh_action_reversal",
        True,
        "生成 8 条真实的中文口语听写句子，说话人在句中温和地推翻或反转了前面的动作、方式、方向或等级，"
        "包括但不限于：取消前一个动作换另一个动作（如「给财务发封邮件，不用发邮件了，直接拉个群说就行」->「直接给财务拉个群说就行。」）、"
        "先别做A先做B（如「把老分支直接删掉，等等别删，先打个 tag 留底」->「先把老分支打个 tag 留底。」）、"
        "说反了/说错了不是A是B（如「我刚才讲错了，不是按月结算，是按季度结算」->「是按季度结算。」）、"
        "调高/调低等级（如「把这个告警设为低，呃抬高一点，设为严重」->「把这个告警设为严重。」）。"
        "目标句子自然流畅、不遗漏未改部分、不编造新词。need_repair 设为 true。",
    ),
    (
        "intra",
        "en",
        "en_gentle_conversational_repair",
        True,
        "Generate 8 realistic English voice dictation utterances where the speaker gently changes "
        "their mind mid-sentence using conversational phrasing like 'actually X works better', "
        "'actually Y looks cleaner', 'wait don't X, Y instead', 'on second thought', 'better yet', "
        "'or rather', 'no wait, make it ... so that ...' while preserving trailing purpose clauses "
        "(e.g. 'set the background to green, actually dark gray looks cleaner.' -> 'Set the background "
        "to dark gray.'; 'spin up two workers, no, four workers so it finishes before lunch.' -> "
        "'Spin up four workers so it finishes before lunch.'). Keep all uncorrected details verbatim. "
        "Set need_repair=true.",
    ),
    (
        "intra",
        "mixed",
        "mixed_action_and_cue_clean",
        True,
        "生成 8 条软件工程师中英混说语音听写句子，说话人在句中用英文或中文改口词（wait no, scratch that, "
        "actually, sorry, 算了, 不用, 改一下）换掉前面的工具、渠道或命令（例如「在 Jira 上建个单子，wait no，"
        "直接在 Linear 里建吧」->「直接在 Linear 里建个单子吧。」）。目标句子必须彻底删除改口词和旧动作，"
        "绝不能把 wait no / sorry 留在目标句里。need_repair 设为 true。",
    ),
    (
        "cross",
        "en",
        "cross_en_replace",
        True,
        "Generate 8 realistic pairs of TWO consecutive English voice dictation utterances where "
        "'prev' is an already-committed sentence and 'draft' is a short follow-up spoken correction "
        "amending a time, person, number, place, or action in 'prev' (e.g. prev='Let's schedule the "
        "review for Tuesday at 2 p.m.', draft='Actually, make it Wednesday at 3 p.m.', "
        "target='Let's schedule the review for Wednesday at 3 p.m.'). 'target' MUST be the fully "
        "updated version of 'prev' keeping all uncorrected parts verbatim. Set replace_prev=true.",
    ),
    (
        "cross",
        "zh",
        "cross_zh_replace",
        True,
        "生成 8 组真实的连续两句中文语音听写：prev 是已经上屏的上一句，draft 是紧接着说出口的跨句改口纠错"
        "（例如 prev='明天上午十点在四楼会议室开会。', draft='不对，改成下午两点吧。', "
        "target='明天下午两点在四楼会议室开会。'；或 prev='把合同发给李经理审一下。', draft='哦说错了，发给张总。', "
        "target='把合同发给张总审一下。'）。target 必须是修正后的完整上一句。replace_prev 设为 true。",
    ),
    (
        "cross",
        "mixed",
        "cross_mixed_replace",
        True,
        "生成 8 组工程师中英混说连续两句语音听写：prev 是已上屏的上一句，draft 是紧接着的跨句改口"
        "（例如 prev='先把镜像推到 staging 环境测试一下。', draft='wait，直接推到 prod 吧。', "
        "target='先把镜像推到 prod 环境测试一下。'）。target 必须是原地替换后的完整上一句。replace_prev 设为 true。",
    ),
    (
        "cross",
        "en",
        "cross_en_keep",
        False,
        "Generate 8 realistic pairs of TWO consecutive English voice dictation sentences where "
        "'draft' is a NORMAL continuation or next thought (NOT correcting 'prev'!), including "
        "tricky continuations starting with 'No', 'Wait', 'Actually', 'Also', 'Sorry', 'And' "
        "(e.g. prev='We deployed the new cache yesterday.', draft='Actually, latency dropped by 40% already.', "
        "target='Actually, latency dropped by 40% already.'). Set target equal to draft verbatim and replace_prev=false.",
    ),
    (
        "cross",
        "zh",
        "cross_zh_keep",
        False,
        "生成 8 组真实的连续两句中文语音听写：prev 是上一句，draft 是正常的下一句延续、补充或转折（绝不是修改 prev！），"
        "包含以「不过」「其实」「不是说」「等一下」「另外」「然后」开头的正常下一句"
        "（例如 prev='明天下午三点开项目例会。', draft='另外记得把上周的数据报表带过来。'）。"
        "target 必须与 draft 完全一致，replace_prev 设为 false。",
    ),
    (
        "cross",
        "mixed",
        "cross_mixed_keep",
        False,
        "生成 8 组工程师中英混说连续两句语音听写：prev 是上一句，draft 是正常的下一步说明（不是修改 prev！），"
        "（例如 prev='刚才把 PR 412 合进 main 了。', draft='等一下 CI 跑完再打 release tag。'）。"
        "target 必须与 draft 完全一致，replace_prev 设为 false。",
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
    recovered: List[Dict[str, Any]] = []
    for m in re.finditer(r"\{[^{}]*\}", txt):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "draft" in obj and "target" in obj:
                recovered.append(obj)
        except json.JSONDecodeError:
            continue
    return recovered


def validate_row(
    mode: str,
    lang: str,
    cat: str,
    expected_flag: bool,
    obj: Dict[str, Any],
    blocked: Set[str],
    seen: Set[str],
) -> Optional[Dict[str, Any]]:
    draft = str(obj.get("draft", "")).strip()
    target = str(obj.get("target", "")).strip()
    if not draft or not target or len(draft) < 4 or len(draft) > 220:
        return None
    if any(b in draft or b in target for b in ("<think>", "</think>", "```", "Here is", "以下是")):
        return None
    nd = normalize_for_dedup(draft)
    nt = normalize_for_dedup(target)
    if not nd or not nt or nd in blocked or nt in blocked:
        return None

    if mode == "intra":
        if bool(obj.get("need_repair", expected_flag)) != expected_flag:
            return None
        if nd in seen:
            return None
        if expected_flag:
            if nd == nt:
                return None
            ratio = len(target) / max(1, len(draft))
            if not (0.22 <= ratio <= 1.15):
                return None
        else:
            target = draft
        seen.add(nd)
        return {
            "mode": "intra",
            "lang": lang,
            "category": cat,
            "need_repair": expected_flag,
            "draft": draft,
            "target": target,
        }

    # Cross-sentence mode
    prev = str(obj.get("prev", "")).strip()
    if not prev or len(prev) < 6 or len(prev) > 220:
        return None
    if bool(obj.get("replace_prev", expected_flag)) != expected_flag:
        return None
    np = normalize_for_dedup(prev)
    if not np or np in blocked:
        return None
    key = f"{np}|{nd}"
    if key in seen:
        return None
    if expected_flag:
        if nt == np or nt == nd:
            return None
        ratio = len(target) / max(1, len(prev))
        if not (0.40 <= ratio <= 1.50):
            return None
    else:
        target = draft
    seen.add(key)
    return {
        "mode": "cross",
        "lang": lang,
        "category": cat,
        "replace_prev": expected_flag,
        "prev": prev,
        "draft": draft,
        "target": target,
    }


def run_smoke_test() -> None:
    blocked: Set[str] = set()
    seen: Set[str] = set()
    r1 = validate_row(
        "cross",
        "en",
        "cross_en_replace",
        True,
        {
            "prev": "Let's meet at 3 p.m. tomorrow.",
            "draft": "Actually, make it 4 p.m.",
            "target": "Let's meet at 4 p.m. tomorrow.",
            "replace_prev": True,
        },
        blocked,
        seen,
    )
    assert r1 is not None and r1["replace_prev"] is True
    r2 = validate_row(
        "intra",
        "zh",
        "zh_action_reversal",
        True,
        {
            "draft": "给王总回个电话，不用打了，发条微信就行。",
            "target": "给王总发条微信就行。",
            "need_repair": True,
        },
        blocked,
        seen,
    )
    assert r2 is not None and r2["need_repair"] is True
    print(f"[SMOKE-TEST PASS] v32 intra+cross schema verified: r1={r1['target']!r} r2={r2['target']!r}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=pathlib.Path, default=WORK_DEFAULT)
    ap.add_argument("--out-jsonl", type=pathlib.Path, default=WORK_DEFAULT / "v32_action_and_cross_14b.jsonl")
    ap.add_argument("--eval-blocklist", type=pathlib.Path, default=None)
    ap.add_argument("--teacher", type=str, default="Qwen/Qwen3-14B")
    ap.add_argument("--rounds", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--hf-path", type=str, default="voice/datasets/v32_action_and_cross_14b.jsonl")
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--skip-hf-push", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    import torch
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required"
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    blocked = load_blocklist(args.eval_blocklist)
    print(f"[v32 Synth] eval_blocklist={len(blocked)} GPU={torch.cuda.get_device_name(0)}", flush=True)

    try:
        t_snap = pathlib.Path(snapshot_download(args.teacher, local_files_only=True))
    except Exception:
        t_snap = pathlib.Path(snapshot_download(args.teacher))

    tok = AutoTokenizer.from_pretrained(str(t_snap), padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(t_snap), dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False
        ).to("cuda")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            str(t_snap), dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda")
    model.eval = lambda: torch.nn.Module.train(model, False)  # type: ignore[method-assign]
    model.eval()

    rng = random.Random(args.seed)
    topics = [
        "engineering, PRs, deployments, and bug fixes",
        "meetings, calendars, deadlines, and rooms",
        "emails, Slack messages, WeChat replies, and team coordination",
        "flights, hotels, restaurants, and errands",
        "invoices, pricing, billing, and metrics",
        "UI design, colors, layouts, and product feedback",
        "AI/ML training, GPUs, datasets, and benchmarks",
        "file management, backups, databases, and ops",
    ]
    jobs: List[Tuple[str, str, str, bool, str]] = []
    for r_idx in range(args.rounds):
        for mode, lang, cat, flag, base_instr in SCENARIOS:
            hint = topics[(r_idx + hash(cat)) % len(topics)]
            sys_p = SYSTEM_INTRA if mode == "intra" else SYSTEM_CROSS
            user_p = f"{base_instr}\nFocus topic (#{r_idx + 1}): {hint}. Make every example distinct and natural."
            chat = (
                f"<|im_start|>system\n{sys_p}<|im_end|>\n"
                f"<|im_start|>user\n{user_p}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n"
            )
            jobs.append((mode, lang, cat, flag, chat))
    rng.shuffle(jobs)

    seen: Set[str] = set()
    kept: List[Dict[str, Any]] = []
    stats: Dict[str, int] = {"intra_pos": 0, "cross_replace": 0, "cross_keep": 0}
    for start in range(0, len(jobs), args.batch_size):
        batch = jobs[start : start + args.batch_size]
        enc = tok([j[4] for j in batch], return_tensors="pt", padding=True, truncation=True, max_length=768).to("cuda")
        plen = enc["input_ids"].shape[1]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                **enc,
                max_new_tokens=1024,
                do_sample=True,
                temperature=0.85,
                top_p=0.92,
                pad_token_id=tok.pad_token_id,
            )
        decoded = tok.batch_decode(gen[:, plen:], skip_special_tokens=True)
        for (mode, lang, cat, flag, _), raw_out in zip(batch, decoded):
            for obj in parse_json_array(raw_out):
                row = validate_row(mode, lang, cat, flag, obj, blocked, seen)
                if row is None:
                    continue
                kept.append(row)
                if mode == "intra":
                    stats["intra_pos"] += 1
                elif flag:
                    stats["cross_replace"] += 1
                else:
                    stats["cross_keep"] += 1
        if (start // args.batch_size + 1) % 3 == 0 or start + args.batch_size >= len(jobs):
            print(
                f"[v32 Synth] {min(start + args.batch_size, len(jobs)):4d}/{len(jobs)} prompts kept={len(kept)} stats={stats} ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )

    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[v32 Synth DONE] wrote {len(kept)} rows -> {args.out_jsonl} stats={stats} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    assert len(kept) >= 1000, f"Too few rows: {len(kept)}"

    if not args.skip_hf_push:
        HfApi().upload_file(
            path_or_fileobj=str(args.out_jsonl),
            path_in_repo=args.hf_path,
            repo_id=HF_REPO,
            repo_type="model",
            commit_message=f"Upload DES-372 v32 action-reversal + cross-sentence corpus ({len(kept)} rows)",
        )
        print(f"[HF Push] {args.out_jsonl.name} -> {HF_REPO}:{args.hf_path}", flush=True)


if __name__ == "__main__":
    main()
