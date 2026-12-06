#!/usr/bin/env python3
"""
Batch D Corpus Synthesis (`Qwen/Qwen3-14B`):
Synthesizes ~2,600 high-leverage ZH/EN/Mixed pairs for Bit-Exact MLX-4bit `Rewrite LoRA v9`
("Rule-Killer + Multi-Turn Selected-Text Rewrite + 98%+ E2E"):
  1. Spoken alphanumeric codes, dotted versions, filenames, and hyphen identifiers replacing the
     hardcoded regexes in `postprocess.rs` + `deliver_hygiene.rs` (`L 四`->`L4`, `G 四`->`G4`,
     `v 零点二八点二`->`v0.28.2`, `cargo 点 toml`->`Cargo.toml`, `test dash run`->`test-run`).
  2. ASR English typos + strict casing/ITN combos (`improove`->`improve`, `recieve`->`receive`,
     `let's check the a p i at 4 p m`->`Let's check the API at 4 p.m.`).
  3. Context-aware bilingual hesitation filler & clause-restart cleanup (`嗯那个就是...`, `um like`,
     `我们明天，我们明天上午`) paired with semantic hard negatives (`那个方案`, `looks like`, `Actually,`)
     that MUST remain `KEEP`.
  4. Hard ZH/Mixed mid-sentence parallel self-repairs preserving outer clauses verbatim.
  5. Multi-turn selected-text follow-up rewrites (`history: [(prev_instr, prev_out)]` -> follow-up
     refinements like `再短一点`, `保留所有数字`, `make it warmer`) matching `build_qwen3_chatml_prompt`.

Strictly blocklists ALL blind benchmarks and real flight-recorder probes. Includes `--smoke-test`.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import re
import tempfile
import time
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

WORK_DEFAULT = pathlib.Path("/content/chime_w3")

VOICE_SYS = (
    "You are a synthetic speech-dictation dataset generator.\n"
    "Output ONLY a valid JSON array of objects, with no markdown fences and no extra text.\n"
    'Each object MUST have exact keys: "draft" (string), "target" (string), "action" (string: "EDIT" or "KEEP").'
)

MULTITURN_SYS = (
    "You are a synthetic multi-turn text-rewriting dataset generator.\n"
    "Output ONLY a valid JSON array of objects, with no markdown fences and no extra text.\n"
    'Each object MUST have exact keys: "selected" (string), "turn1_instruction" (string), '
    '"turn1_output" (string), "turn2_instruction" (string), "turn2_output" (string).'
)

VOICE_SCENARIOS: List[Tuple[str, str, str, str]] = [
    (
        "spoken_alnum_versions_files",
        "mixed",
        "EDIT",
        "生成 8 条中英混说语音听写草稿，包含以下语音转写未规范化的技术表达，并给出规范化后的 target：\n"
        "- 版本号/小数：'v 零点二九点零'->'v0.29.0'、'Python 三点一二'->'Python 3.12'、'Qwen 三 一点七 B'->'Qwen3 1.7B'\n"
        "- 型号代号：'L 四'->'L4'、'G 四'->'G4'、'A 一百'->'A100'、'H 一百'->'H100'、'M 四 Max'->'M4 Max'、'iOS 十八'->'iOS 18'\n"
        "- 文件名/连字符：'cargo 点 toml'->'Cargo.toml'、'readme 点 md'->'README.md'、'agents 点 md'->'AGENTS.md'、'package 点 json'->'package.json'、'release dash gate'->'release-gate'\n"
        "保留句子里其他所有中文数字（如'下午三点'、'五个人'）和其余文字一字不变。action 设为 'EDIT'。",
    ),
    (
        "en_typos_and_strict_itn",
        "en",
        "EDIT",
        "Generate 8 realistic English ASR dictation drafts containing ASR spelling typos "
        "(e.g. 'improove'->'improve', 'recieve'->'receive', 'seperate'->'separate', 'occured'->'occurred', "
        "'enviroment'->'environment', 'definately'->'definitely', 'accomodate'->'accommodate') "
        "AND/OR spaced acronyms/meridiems + lowercase sentence starts "
        "('let's check the a p i at 4 p m' -> 'Let's check the API at 4 p.m.', "
        "'i think the g p u and c p u look great' -> 'I think the GPU and CPU look great.'). "
        "Preserve all other words verbatim. Set action='EDIT'.",
    ),
    (
        "bilingual_filler_and_restart_cleanup",
        "mixed",
        "EDIT",
        "生成 8 条包含真实口语填充词或半句卡顿重启的中/英/中英混说听写草稿，target 删除无意义的口语填充词与重复重启，"
        "但完整保留有效语义：\n"
        "- 中文：'嗯，那个就是我觉得这个延迟还能再压一下。' -> '我觉得这个延迟还能再压一下。'\n"
        "- 重启：'我们明天，我们明天上午十点在三楼开会。' -> '我们明天上午十点在三楼开会。'\n"
        "- 英文：'Um, so like, I think we should ship the patch tonight.' -> 'I think we should ship the patch tonight.'\n"
        "注意只删除明显口语迟疑/结巴，绝不改写正常表达。action 设为 'EDIT'。",
    ),
    (
        "parallel_mid_sentence_repair",
        "zh",
        "EDIT",
        "生成 8 条中文或中英混说的「句中局部自纠正」草稿，重点覆盖：\n"
        "- 并列短语替换：'在不同的输入法下面不是，不同的字体下面怎么排版？' -> '在不同的字体下面怎么排版？'\n"
        "- 句中主体/时间/对象替换且保留前后文：'第一步先把数据写进 Redis 里，不对，写进 SQLite 里，然后再跑回归测试。'\n"
        "- 口误更正但保留完整多句前文（至少 2 句话，只修有口误的那一句，前一句原封不动）。\n"
        "action 设为 'EDIT'。",
    ),
    (
        "semantic_filler_hard_neg_keep",
        "mixed",
        "KEEP",
        "生成 8 条完全干净、**绝不能修改**的中/英/中英混说语音转写句子，刻意包含看似填充词或口误词但实际承载真实语义的词：\n"
        "- 包含 '那个' / '就是' / '不是说' / '算了' / '取消' 的正常中文句（如'那个接口的响应速度就是比旧版快两倍。'）\n"
        "- 包含 'like' / 'actually' / 'so' / 'well' / 'no' 的正常英文句（如'Actually, it looks like the cache is working well.'）\n"
        "- 包含规范技术小写词和中文自然数字（'staging', 'prod', 'main', 'macOS', 'git status', '下午三点半', '二十三毫秒'）\n"
        "action 设为 'KEEP'，target 必须与 draft 完全一致。",
    ),
]

MULTITURN_SCENARIOS: List[Tuple[str, str]] = [
    (
        "zh_multiturn_polish_and_tighten",
        "生成 6 条中文多轮选中文本改写样本：\n"
        "- selected: 一段 1~3 句的真实工作消息、邮件、文档或代码注释\n"
        "- turn1_instruction: 第一轮语音改写指令（如'改得更专业礼貌一点'、'整理成要点列表'、'翻译成地道英文'）\n"
        "- turn1_output: 严格执行第一轮指令的改写结果（无开场白/解释）\n"
        "- turn2_instruction: 第二轮追改指令（如'再精简一半，但保留所有数字和时间'、'语气稍微柔和口语一点'、'最后补一句感谢'）\n"
        "- turn2_output: 基于 turn1_output 执行第二轮追改后的最终纯文本结果（无任何多余前缀）。",
    ),
    (
        "en_mix_multiturn_rewrite",
        "Generate 6 realistic English or CN-EN mixed 2-turn selected-text voice rewrite trajectories:\n"
        "- selected: 1-3 sentences of technical Slack message, PR summary, email, or doc note\n"
        "- turn1_instruction: first spoken command (e.g., 'make it concise and direct', 'translate into natural Chinese', 'fix grammar and tone')\n"
        "- turn1_output: clean rewritten text only (zero conversational filler)\n"
        "- turn2_instruction: follow-up refinement command (e.g., 'keep the exact numbers and version tags', 'make it friendlier for a teammate', 'turn it into 2 short bullets')\n"
        "- turn2_output: refined text applying turn2_instruction to turn1_output (pure text only).",
    ),
]


def _norm_key(s: str) -> str:
    return re.sub(r"\s+", "", s.strip().lower())


def load_blocklist(repo_root: pathlib.Path) -> Set[str]:
    blocked: Set[str] = set()
    bench = repo_root / "benchmarks"
    if bench.is_dir():
        for p in bench.glob("*.jsonl"):
            if p.name.startswith("._"):
                continue
            for line in p.read_text("utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                for k in ("draft", "selected", "spoken", "expected"):
                    v = obj.get(k)
                    if isinstance(v, str) and len(v.strip()) >= 6:
                        blocked.add(_norm_key(v))
    return blocked


def parse_json_array(raw: str) -> List[Dict[str, Any]]:
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    if "```" in text:
        m = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, flags=re.S)
        if m:
            text = m.group(1)
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        arr = json.loads(text[start : end + 1])
        return [x for x in arr if isinstance(x, dict)] if isinstance(arr, list) else []
    except Exception:
        return []


def validate_voice_row(item: Dict[str, Any], expected_action: str, blocked: Set[str]) -> Optional[Dict[str, Any]]:
    draft = str(item.get("draft", "")).strip()
    target = str(item.get("target", "")).strip()
    action = str(item.get("action", "")).strip().upper()
    if action != expected_action or len(draft) < 4 or len(draft) > 360:
        return None
    if _norm_key(draft) in blocked:
        return None
    if action == "KEEP":
        target = draft
    else:
        if not target or target == draft or len(target) > 400:
            return None
    return {"draft": draft, "target": target, "action": action}


def validate_multiturn_row(item: Dict[str, Any], blocked: Set[str]) -> Optional[Dict[str, Any]]:
    sel = str(item.get("selected", "")).strip()
    i1 = str(item.get("turn1_instruction", "")).strip()
    o1 = str(item.get("turn1_output", "")).strip()
    i2 = str(item.get("turn2_instruction", "")).strip()
    o2 = str(item.get("turn2_output", "")).strip()
    if not all((sel, i1, o1, i2, o2)) or o1 == o2 or len(sel) < 6 or len(o2) > 600:
        return None
    if _norm_key(sel) in blocked:
        return None
    return {
        "task": "multiturn_rewrite",
        "selected": sel,
        "history": [{"instruction": i1, "output": o1}],
        "instruction": i2,
        "output": o2,
    }


def run_local_smoke_test() -> None:
    sample_v = json.dumps(
        [
            {"draft": "检查一下 cargo 点 toml 和 L 四 的配置。", "target": "检查一下 Cargo.toml 和 L4 的配置。", "action": "EDIT"},
            {"draft": "Actually, it looks like the cache is working well.", "target": "Actually, it looks like the cache is working well.", "action": "KEEP"},
        ],
        ensure_ascii=False,
    )
    arr = parse_json_array(f"<think>ok</think>\n```json\n{sample_v}\n```")
    assert len(arr) == 2
    r0 = validate_voice_row(arr[0], "EDIT", set())
    r1 = validate_voice_row(arr[1], "KEEP", set())
    assert r0 is not None and r0["target"] == "检查一下 Cargo.toml 和 L4 的配置。"
    assert r1 is not None and r1["action"] == "KEEP"

    sample_mt = json.dumps(
        [
            {
                "selected": "明天下午三点开会，大概需要讨论三个性能指标。",
                "turn1_instruction": "改得更正式简洁",
                "turn1_output": "定于明日下午三点召开会议，重点讨论三项性能指标。",
                "turn2_instruction": "翻译成英文",
                "turn2_output": "The meeting is scheduled for tomorrow at 3 p.m. to discuss three key performance metrics.",
            }
        ],
        ensure_ascii=False,
    )
    mt_arr = parse_json_array(sample_mt)
    mt0 = validate_multiturn_row(mt_arr[0], set())
    assert mt0 is not None and len(mt0["history"]) == 1
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "out.jsonl"
        p.write_text(json.dumps(r0, ensure_ascii=False) + "\n" + json.dumps(mt0, ensure_ascii=False) + "\n", encoding="utf-8")
        assert len(p.read_text("utf-8").splitlines()) == 2
    print("[SYNTH_V36_SMOKE_OK] voice_valid=2 multiturn_valid=1", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=pathlib.Path, default=WORK_DEFAULT / "v36_rulekiller_and_multiturn_14b.jsonl")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-14B")
    ap.add_argument("--repo-root", type=pathlib.Path, default=pathlib.Path("/content/chime_repo"))
    ap.add_argument("--rounds-voice", type=int, default=55)
    ap.add_argument("--rounds-multiturn", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    blocked = load_blocklist(args.repo_root)
    print(f"[v36] Blocklisted {len(blocked)} benchmark strings; loading {args.model}...", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    jobs: List[Tuple[str, str, str, str]] = []
    for _r in range(args.rounds_voice):
        for cat, lang, exp_act, prompt in VOICE_SCENARIOS:
            jobs.append(("voice", f"{cat}|{lang}|{exp_act}", VOICE_SYS, prompt))
    for _r in range(args.rounds_multiturn):
        for cat, prompt in MULTITURN_SCENARIOS:
            jobs.append(("multiturn", cat, MULTITURN_SYS, prompt))
    rng.shuffle(jobs)

    rows: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for i in range(0, len(jobs), args.batch_size):
        batch = jobs[i : i + args.batch_size]
        prompts = [
            tok.apply_chat_template(
                [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for (_, _, sys_p, usr_p) in batch
        ]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=960,
                do_sample=True,
                temperature=0.85,
                top_p=0.92,
                pad_token_id=tok.pad_token_id,
            )
        in_len = enc["input_ids"].shape[1]
        for j, (kind, meta, _, _) in enumerate(batch):
            out_text = tok.decode(gen[j, in_len:], skip_special_tokens=True)
            for obj in parse_json_array(out_text):
                if kind == "voice":
                    cat, lang, exp_act = meta.split("|")
                    v = validate_voice_row(obj, exp_act, blocked)
                    if v is None:
                        continue
                    k = _norm_key(v["draft"])
                    if k in seen:
                        continue
                    seen.add(k)
                    v.update({"cat": cat, "lang": lang, "task": "voice_gate"})
                    rows.append(v)
                else:
                    mt = validate_multiturn_row(obj, blocked)
                    if mt is None:
                        continue
                    k = _norm_key(mt["selected"] + "|" + mt["instruction"])
                    if k in seen:
                        continue
                    seen.add(k)
                    mt["cat"] = meta
                    rows.append(mt)
        if (i // args.batch_size) % 5 == 0 or i + args.batch_size >= len(jobs):
            print(f"[v36] batch {i // args.batch_size + 1}/{(len(jobs) + args.batch_size - 1) // args.batch_size} total_rows={len(rows)} elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    with args.out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[v36 DONE] wrote {len(rows)} rows to {args.out} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
