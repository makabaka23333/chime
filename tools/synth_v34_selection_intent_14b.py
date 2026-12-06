#!/usr/bin/env python3
"""
Wave 1 Selection Intent Corpus Synthesis (`Qwen/Qwen3-14B`):
Synthesizes ~2,400 diverse bilingual (ZH, EN, CN-EN Mixed) `([SELECTED], [SPOKEN]) -> COMMAND | INSERT`
training pairs so `Qwen3-1.7B` Rewrite LoRA replaces the brittle 750-line hardcoded `intent.rs`
router with a ~25 ms 1-token gate.

Covers:
  - Explicit & implicit/colloquial/indirect ZH, EN, and Mixed rewrite instructions (`语气太硬了，委婉一点`,
    `太啰嗦了压缩一半`, `Way too wordy, tighten it up`, `English please`, `Bullet points`, `More casual`,
    `Change Tuesday to Thursday`, `起一个吸引人的标题`, `加上类型标注`, `Could you make that friendlier?`)
  - Direct replacement dictations INCLUDING killer trigger-word hard negatives (`Make sure all tests pass`,
    `Fix the flaky CI test`, `Polish the onboarding screen`, `Turn left at the second light`,
    `请帮我确认一下机票`, `把服务器日志先下载下来`, `如果改成异步队列的话延迟会更稳`, `总结一下今天讨论了三件事`).

Strictly blocklists `benchmarks/selection_intent_eval_60.jsonl`, includes a local CPU `--smoke-test`,
and pushes immediately to `mlpupil/chime-models:voice/datasets/v34_selection_intent_14b.jsonl`.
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
WORK_DEFAULT = pathlib.Path("/content/des372_work")

SYSTEM_PROMPT = (
    "You are a synthetic dataset generator for an OS input method's voice-over-selection intent router.\n"
    "Output ONLY a valid JSON array of objects, with no markdown fences and no extra text.\n"
    'Each object MUST have exact keys: "selected" (string), "spoken" (string), "is_command" (boolean).'
)

# (category, lang, is_command, prompt)
SCENARIOS: List[Tuple[str, str, bool, str]] = [
    (
        "cmd_zh_implicit_and_colloquial",
        "zh",
        True,
        "生成 8 条真实的中文选区语音改写场景：用户先选中了一段文字 `selected`，然后按住语音键说出一句"
        "自然、口语化、非模板化的改写要求 `spoken`（不要总是以「帮我/把这段」开头！多用真实口语："
        "「语气太生硬了，柔和一点」「太啰嗦，缩成两句话」「用老板能看懂的大白话说」「翻成英文发客户」"
        "「把里面的日期改到下周五」「整理成三条要点」「末尾加一句感谢」「太正式了改成群聊口吻」"
        "「中文」「润色一下」「起个标题」「顺一下病句和标点」「更委婉地拒绝」「扩写成一封完整邮件」）。"
        "selected 长度 15 到 120 字，内容多样。is_command 设为 true。",
    ),
    (
        "cmd_en_implicit_and_short",
        "en",
        True,
        "Generate 8 realistic English voice-over-selection rewrite scenarios where the user highlights "
        "`selected` text (15 to 220 chars) and speaks a natural rewrite/edit instruction `spoken`. "
        "Include a wide mix of: implicit tone/length feedback ('Sounds too harsh, soften it', "
        "'Way too wordy, tighten it up', 'A bit too robotic'), ultra-short tags ('English please', "
        "'Chinese', 'Bullet points', 'More casual', 'Shorter', 'More formal', 'Fix grammar'), "
        "targeted edits ('Change Monday to Wednesday', 'Swap Alice for Bob', 'Add a polite closing'), "
        "and polite questions ('Could you make this friendlier?', 'Can we turn this into a bug report?'). "
        "Set is_command=true.",
    ),
    (
        "cmd_mixed_tech_and_bilingual",
        "mixed",
        True,
        "生成 8 条软件工程师中英混说的选区语音改写场景：`selected` 可以是英文、中文或代码片段，"
        "`spoken` 是中英混说的改写指令（例如「改成英文 release note 风格」「加上 docstring 和类型注解」"
        "「礼貌一点，发给开源 contributor」「精简成 GitHub issue 格式」「翻成自然一点的英文」"
        "「语气再客气一点，别太 aggressive」「用 Markdown 表格整理」「把里面的变量名改成 snake_case」）。"
        "is_command 设为 true。",
    ),
    (
        "cmd_short_selection_explicit",
        "mixed",
        True,
        "Generate 8 realistic scenarios where `selected` is a SHORT phrase or single sentence (5 to 45 chars, "
        "ZH or EN) and `spoken` is clearly a rewrite/transform command on it (e.g. selected='明天请假', "
        "spoken='写成正式请假邮件'; selected='Send logs ASAP', spoken='Make it much more polite'; "
        "selected='数据库崩溃了', spoken='翻成英文'; selected='v1 slow', spoken='Expand into a clear status update'). "
        "Set is_command=true.",
    ),
    (
        "ins_zh_direct_and_trigger_hard_neg",
        "zh",
        False,
        "生成 8 条真实的中文选区「直接口述覆盖替换」场景（绝不是改写指令！）：用户选中了旧文字/占位符/错词 `selected`，"
        "直接说出全新的正文 `spoken` 来覆盖它。其中至少一半必须包含容易误导传统规则的「伪指令动词」，但语义上 clearly "
        "是在口述新正文而非要求改写 `selected`（例如：selected='待办事项', spoken='请帮我查一下明天的航班有没有延误。'；"
        "selected='旧备注', spoken='把数据库备份脚本先跑一遍再发版。'；selected='方案草稿', spoken='如果改成流式输出，体验会好很多。'；"
        "selected='简介占位符', spoken='总结一下今天主要完成了模型量化和真机压测。'；selected='技术说明', spoken='我们用 Rust 和 Swift 联合开发。'；"
        "selected='错别字', spoken='明天下午三点去机场接客户。'）。is_command 设为 false。",
    ),
    (
        "ins_en_trigger_hard_neg",
        "en",
        False,
        "Generate 8 realistic English voice-over-selection DIRECT REPLACEMENT scenarios (NOT rewrite commands!). "
        "The user highlighted old text, a placeholder (`TODO`, `old note`, `draft`, `placeholder`), or a previous sentence "
        "`selected` and is dictating brand-new prose `spoken` to overwrite it. Include hard negatives that START with "
        "rewrite-like verbs or nouns in normal prose/task sentences ('Make sure all unit tests pass before merging.', "
        "'Fix the flaky integration test in CI.', 'Change management is critical for database migrations.', "
        "'Polish the onboarding flow before launch.', 'Turn left at the second intersection.', "
        "'Add exponential backoff to the retry loop.', 'Rewriting the lexer in Rust halved memory usage.', "
        "'Translation latency is now below 150 ms.', 'Summarizing feedback every week keeps us aligned.'). "
        "Set is_command=false.",
    ),
    (
        "ins_short_entity_and_normal_prose",
        "mixed",
        False,
        "Generate 8 realistic bilingual (ZH, EN, Mixed) DIRECT REPLACEMENT scenarios where the user highlighted "
        "a word, name, version, sentence, or short draft (`selected`) and dictated a completely new replacement "
        "(`spoken`) — e.g. replacing a name (`Alice` -> `Rachel`), version (`v0.27` -> `v0.28`), date/meeting sentence "
        "(`明天三点开会` -> `后天上午十点在三楼开会`), or writing a fresh reply over a draft placeholder "
        "(`draft reply` -> `Sorry for the late response, I'll check the logs right after lunch.`). "
        "Set is_command=false.",
    ),
    (
        "ins_mixed_engineer_tasks",
        "mixed",
        False,
        "生成 8 条中英混说的选区直接替换场景（NOT rewrite command!）：用户选中了旧任务/占位符/旧句子 `selected`，"
        "口述一条新的中英混说工作记录、聊天消息或 TODO 正文 `spoken`（例如 selected='old task', "
        "spoken='先把 Modal 容器停掉，然后本地跑一下 release gate。'；selected='待补充', "
        "spoken='这个 PR 主要是修 iOS 键盘偶发吞候选词的 bug。'；selected='备注', "
        "spoken='记得把 CoreML 模型体积控制在 10 MB 以内。'）。is_command 设为 false。",
    ),
]


def normalize_for_dedup(text: str) -> str:
    return re.sub(r"[\s,.;:!?，。！？；：、\"'“”‘’()（）\-]+", "", text.strip().lower())


def load_blocklist(eval_paths: List[pathlib.Path]) -> Set[str]:
    blocked: Set[str] = set()
    for ep in eval_paths:
        if not ep.is_file():
            continue
        for ln in ep.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            for k in ("selected", "spoken"):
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
    expected_is_command: bool,
    blocked: Set[str],
    seen: Set[str],
) -> Optional[Dict[str, Any]]:
    sel = str(row.get("selected", "")).strip()
    spk = str(row.get("spoken", "")).strip()
    if not sel or not spk:
        return None
    if len(sel) < 2 or len(sel) > 400 or len(spk) < 2 or len(spk) > 260:
        return None
    if "\n" in sel or "\n" in spk:
        return None
    if any(tok in sel or tok in spk for tok in ("[SELECTED]", "[SPOKEN]", "COMMAND", "INSERT", "<think>")):
        return None
    if sel.lower() == spk.lower():
        return None

    nsel = normalize_for_dedup(sel)
    nspk = normalize_for_dedup(spk)
    if not nsel or not nspk or nsel in blocked or nspk in blocked:
        return None
    key = f"{nsel}|{nspk}"
    if key in seen:
        return None

    seen.add(key)
    return {
        "category": category,
        "lang": lang,
        "is_command": expected_is_command,
        "selected": sel,
        "spoken": spk,
    }


def run_smoke_test() -> None:
    print("[SMOKE TEST] Running local CPU validation for synth_v34_selection_intent_14b...", flush=True)
    eval_p = pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "selection_intent_eval_60.jsonl"
    blocked = load_blocklist([eval_p])
    assert len(blocked) >= 100, f"Expected >=100 blocklist entries, got {len(blocked)}"
    seen: Set[str] = set()

    # Eval leakage blocked
    assert (
        validate_row(
            {"selected": "随便选一段", "spoken": "语气太硬了，委婉一点", "is_command": True},
            "cmd_zh_implicit_and_colloquial",
            "zh",
            True,
            blocked,
            seen,
        )
        is None
    )
    # Valid command passes
    r_cmd = validate_row(
        {"selected": "这周进度落后了两天。", "spoken": "帮我写得委婉积极一些", "is_command": True},
        "cmd_zh_implicit_and_colloquial",
        "zh",
        True,
        blocked,
        seen,
    )
    assert r_cmd is not None and r_cmd["is_command"] is True
    # Valid direct replace passes
    r_ins = validate_row(
        {"selected": "old draft", "spoken": "Let's ship the hotfix after lunch.", "is_command": False},
        "ins_en_trigger_hard_neg",
        "en",
        False,
        blocked,
        seen,
    )
    assert r_ins is not None and r_ins["is_command"] is False
    print("[SMOKE TEST PASS] All v34 selection intent invariants verified!", flush=True)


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
    ap.add_argument("--rounds", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--hf-path", default="voice/datasets/v34_selection_intent_14b.jsonl")
    ap.add_argument("--skip-hf-push", action="store_true")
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

    blocked = load_blocklist(args.eval_blocklist)
    seen: Set[str] = set()
    print(f"[v34 Synth] Loaded {len(blocked)} blocklisted eval strings", flush=True)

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
        "executive emails & client communication",
        "Slack/WeChat team chat",
        "product specs & bug reports",
        "calendar scheduling & travel",
        "academic writing & research notes",
        "customer support & incident updates",
        "daily life messaging & errands",
    ]
    tasks: List[Tuple[str, str, bool, str]] = []
    for r_idx in range(args.rounds):
        for cat, lang, is_cmd, base_prompt in SCENARIOS:
            topic = topics[(r_idx + len(tasks)) % len(topics)]
            user_msg = (
                f"{base_prompt}\n"
                f"Topic focus: {topic}. Vary phrasing, names, lengths, and styles (seed #{r_idx})."
            )
            prompt = (
                f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\n{user_msg}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n"
            )
            tasks.append((cat, lang, is_cmd, prompt))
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
            for (cat, lang, is_cmd, _), seq in zip(chunk, gen):
                raw_txt = tok.decode(seq[in_len:], skip_special_tokens=True)
                for obj in parse_json_array(raw_txt):
                    valid = validate_row(obj, cat, lang, is_cmd, blocked, seen)
                    if valid is not None:
                        rows.append(valid)
                        cat_counts[cat] = cat_counts.get(cat, 0) + 1
            if (i // bs) % 2 == 0 or i + bs >= len(tasks):
                print(
                    f"  [v34 Synth] batch {min(i + bs, len(tasks))}/{len(tasks)} "
                    f"accepted={len(rows)} ({time.perf_counter()-t0:.0f}s) counts={cat_counts}",
                    flush=True,
                )

    assert len(rows) >= 1200, f"Too few v34 rows synthesized: {len(rows)} (counts={cat_counts})"
    for cat, _, _, _ in SCENARIOS:
        assert cat_counts.get(cat, 0) >= 80, f"Scenario {cat} under-populated: {cat_counts.get(cat, 0)}"

    args.out_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    print(
        f"[v34 Synth DONE] Saved {len(rows)} rows -> {args.out_jsonl} in {time.perf_counter()-t0:.1f}s\n"
        f"  counts={json.dumps(cat_counts, ensure_ascii=False)}",
        flush=True,
    )
    if args.hf_path and not args.skip_hf_push:
        hf_push(args.out_jsonl, args.hf_path)


if __name__ == "__main__":
    main()
