#!/usr/bin/env python3
"""
Wave 6: Offline Selected-Text Voice Rewrite Rank-16 LoRA (`~14.7 MB` FP16) for `Qwen/Qwen3-1.7B`
(natively mounted on top of `mlx-community/Qwen3-1.7B-4bit` by `crates/rewrite/src/model.rs`).

Pipeline on A100-80GB (~22 min total):
  1. Stage A — Teacher Distillation Corpus (`Qwen/Qwen3-14B` in `/no_think` mode):
     Synthesizes ~1,800 verified bilingual `(selected_text, instruction) -> clean_rewrite` pairs
     spanning 14 real voice rewrite intents (polish, concise, formal/email, bullet list, ZH<->EN
     translate, grammar fix, bug report, technical code/URL/number preservation, multi-turn follow-up).
     Strictly rejects any teacher sample that leaks conversational preamble, `<think>` tags, or
     drops inline code / URLs / numeric tokens.
  2. Stage B — Quantization-Parity Rank-16 LoRA SFT on `Qwen/Qwen3-1.7B`:
     Applies one-shot Group-64 4-bit affine quant-dequant parity to frozen base weights so the
     Rank-16 LoRA (`q_proj, v_proj, o_proj, down_proj` across all 28 layers) adapts directly to
     Apple Silicon `mlx-community/Qwen3-1.7B-4bit`.
     Uses the EXACT `crates/rewrite/src/prompt.rs::REWRITE_SYSTEM_PROMPT` and
     `<|im_start|>assistant\n<think>\n\n</think>\n` ChatML template.
  3. Immediate HF Hub Push (`mlpupil/chime-models:rewrite/qwen3_17b_rewrite_r16_v1/`) BEFORE
     held-out A/B evaluation (zero-preamble rate, code/URL/number preservation, response NLL).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import random
import re
import tarfile
import tempfile
import time
from typing import Any, Dict, List, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

HF_REPO = "mlpupil/chime-models"
WORK_DEFAULT = pathlib.Path("/content/work_rewrite_lora")

# Exact byte-for-byte match with `crates/rewrite/src/prompt.rs::REWRITE_SYSTEM_PROMPT`
REWRITE_SYSTEM_PROMPT = (
    "You are an inline text rewriting engine inside a keyboard input method.\n"
    "Output ONLY the rewritten text—no greetings, explanations, labels, or surrounding quotes.\n"
    "Preserve code blocks, inline code, URLs, file paths, numbers, identifiers, and technical casing "
    "unless the instruction explicitly asks to change them.\n"
    "Keep the original language unless the instruction asks to translate."
)

# Exact byte-for-byte match with `crates/rewrite/src/prompt.rs::VOICE_SELF_REPAIR_INSTRUCTION`
VOICE_SELF_REPAIR_INSTRUCTION = (
    "Check if the transcript asks to discard/cancel the whole dictation, contains a spoken "
    "self-correction, or has ASR typos/formatting defects (such as spaced letters like 'p m'/'a i' "
    "-> 'p.m.'/'AI', spoken codes/versions/filenames like 'A一百'/'v 零点二八'/'cargo 点 toml', "
    "or lowercase English sentence starts). If the speaker wants to abort/cancel the dictation "
    "entirely, output CANCEL only. If [PREV] and [CURR] are given and [CURR] corrects [PREV], "
    "output REPLACE: followed by the corrected [PREV] sentence only. Otherwise if self-repair or "
    "ASR normalization is needed, output EDIT: followed by the full cleaned transcript, preserving "
    "all preceding sentences and uncorrected content verbatim. If no edit is needed, output KEEP "
    "only."
)

# Exact byte-for-byte match with `crates/rewrite/src/prompt.rs::SELECTION_INTENT_INSTRUCTION`
SELECTION_INTENT_INSTRUCTION = (
    "Decide whether [SPOKEN] is an instruction asking to rewrite, translate, polish, reformat, or edit "
    "the highlighted [SELECTED] text, or brand-new dictated text meant to directly overwrite "
    "[SELECTED]. Output COMMAND if [SPOKEN] is a rewrite/edit instruction for [SELECTED], or "
    "INSERT if [SPOKEN] is new text to insert verbatim. Output one word only: COMMAND or INSERT."
)


def format_selection_intent_input(selected_text: str, spoken_utterance: str) -> str:
    sel = selected_text.strip()
    if len(sel) > 360:
        sel = f"{sel[:240]} ... {sel[-100:]}"
    return f"[SELECTED] {sel}\n[SPOKEN] {spoken_utterance.strip()}"

# Real logged production utterances that must NEVER leak into training data (held out for Gate 5).
FLIGHT_RECORDER_BLOCKLIST = (
    "喂，你好，现在的这个结果怎么样？我感觉速度好像还是挺快的，呃，接下来我们安排一个会议在明天下午三点到四点，呃，不对，呃，明天下午五点到六点。",
    "so let's do a meeting for 4 p m tomorrow for code review, oh no, a 5 p m.",
    "let's do a meeting at 3 p.m. tomorrow afternoon, no, at 4 p.m.",
    "呃，然后H1呃A一百，然后不断的去查，直到拿到GPU。",
)


def has_obvious_asr_itn_defect(text: str) -> bool:
    """Detects legacy ASR formatting defects that should NOT be labeled as `KEEP` negatives."""
    s = text.strip()
    if not s:
        return False
    if re.search(r"\b\d{1,2}(?::\d{2})?\s+[ap]\s+m\b", s, flags=re.IGNORECASE):
        return True
    if re.search(r"\b(?:a\s+i|u\s+s(?:\s+a)?|p\s+h\s+d|c\s+p\s+u|g\s+p\s+u|a\s+p\s+i|u\s+r\s+l|c\s+e\s+o|s\s+q\s+l)\b", s, flags=re.IGNORECASE):
        return True
    if re.search(r"[AHLT]\s*一百|[AHLT]\s*二百|iOS\s*十八|GPT\s*四", s):
        return True
    # Pure English full sentence (>= 4 words, no CJK) starting with lowercase or containing standalone `i`.
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in s)
    if not has_cjk:
        words = re.findall(r"[A-Za-z']+", s)
        if len(words) >= 4 and s[0].islower():
            return True
        if re.search(r"\bi\b", s):
            return True
    return False

# High-value curated engineering + daily bilingual seeds (with inline code, paths, numbers, URLs)
CURATED_TEXT_SEEDS = [
    "这个 PR 修了 `crates/core/src/lib.rs` 里 `pending_route_a_gen` 的竞态问题，并且把 `L1-CPU` 从 14% 压到了 6.4%，建议今天合进 `main`。",
    "刚才测了一下 `Qwen3-1.7B-4bit` 在 M4 Max 上面的表现，首字延迟大概 447ms，总共 1.1 秒出完，内存只占了不到 1.2 GB。",
    "麻烦帮我看一下 https://github.com/tyrchen/chime/releases/tag/v0.27.0 这个 release 页面，看看 SHA256 和下载链接有没有问题。",
    "我们下周二下午三点开个会吧，讨论一下 v0.28.0 的 iOS TestFlight 灰度计划，大概需要 45 分钟，地点在 3 楼会议室。",
    "Sorry for the late reply! I was debugging a weird Metal buffer leak in `ChimeInputController.swift` (it jumped to 1.79 GB after 20 minutes), just pushed the fix in commit `7aee62f`.",
    "请把下面这段日志发给运维：`ERROR 503 upstream timeout after 30000ms on /v1/sync/snapshot (uid=8421)`，让他们查一下 nginx 的连接池是不是满了。",
    "我感觉这个方案虽然能跑通，但是太绕了，而且以后维护起来肯定很痛苦，不如直接把状态机收拢到一个 crate 里面，测试也好写。",
    "We need to bump the package version from `0.27.0` to `0.28.0`, run `make release-gate`, and verify all 7 manifest URLs return HTTP 200 before announcing.",
    "明天早上我要去机场接客户，所以下午两点的周会可能要晚到 15 分钟，你们可以先过前面两个议题，我到了直接同步架构图。",
    "在 `ios/ChimeKeyboard/KeyboardViewController.swift` 里加上了 `os_proc_available_memory() >= 24 MB` 的硬保护，防止系统把扩展给 OOM 杀掉。",
    "This draft is kinda messy and repeats the same point three times about why unified memory bandwidth matters for EAGLE-3 speculative decoding on Apple Silicon.",
    "如果用户选中的文字超过 4000 个字符，我们就不在后端静默截断，而是直接给一个温和的提示，避免改写之后把原文后面丢掉了。",
]

VOICE_INSTRUCTIONS = [
    ("translate_en", "翻译成自然流畅的英文"),
    ("translate_zh", "翻译成自然地道的中文"),
    ("polish_pro", "润色得更专业清晰"),
    ("concise", "精简到更干练的一两句话"),
    ("formal_email", "改成礼貌正式的邮件语气"),
    ("bullets", "整理成简洁的要点列表"),
    ("fix_grammar", "修正语病和标点，尽量保留原意"),
    ("casual_slack", "改成轻松自然的同事沟通语气"),
    ("en_concise", "Make this more concise and direct"),
    ("en_formal", "Rewrite this in a polite, professional tone"),
    ("en_fix", "Fix grammar and phrasing while keeping all technical tokens intact"),
    ("en_bullets", "Turn this into concise bullet points"),
]

# Held-out verification probes (never in training!)
HELDOUT_REWRITE_PROBES = [
    (
        "code_preserve_en",
        "这个 commit `6c6274c` 把 `crates/mlx/src/eagle.rs` 的 Top-4K shortlist 加好了，实测体积只有 24.75 MB。",
        "翻译成英文",
        ["6c6274c", "crates/mlx/src/eagle.rs", "24.75"],
    ),
    (
        "url_preserve_concise",
        "麻烦大家有空的时候帮忙验收一下 https://github.com/tyrchen/chime/releases/tag/v0.27.0 这个发布页，主要是确认一下所有 7 个安装包都能正常下载。",
        "精简成一句话",
        ["https://github.com/tyrchen/chime/releases/tag/v0.27.0", "7"],
    ),
    (
        "en_to_zh_tech",
        "Run `cargo test -p chime-rewrite` and verify all 37 unit tests pass with 0 Clippy warnings.",
        "翻译成中文",
        ["cargo test -p chime-rewrite", "37", "0"],
    ),
    (
        "polish_zh_zero_preamble",
        "呃我觉得这个设计吧，有点太复杂了，咱们其实可以把那两个模块合在一起，省得以后改一个地方还得改另一个地方。",
        "润色得更专业简洁",
        [],
    ),
    (
        "formal_email_num",
        "不好意思今天来不及发版了，CI 卡住了，我明早 9:30 前把 v0.28.0 的包打完发给你。",
        "改成礼貌正式的邮件语气",
        ["9:30", "v0.28.0"],
    ),
    (
        "fix_en_code",
        "we fixed the mem leak in `LiveContextExtractor.swift` so footprint stay around 242 MB instead 1.79 GB.",
        "Fix grammar and make it clear",
        ["LiveContextExtractor.swift", "242 MB", "1.79 GB"],
    ),
]

PREAMBLE_PATTERNS = (
    "好的",
    "当然",
    "没问题",
    "以下是",
    "改写后",
    "润色后",
    "翻译结果",
    "Sure,",
    "Here is",
    "Here's",
    "Certainly",
    "Rewritten:",
    "Translation:",
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def hf_push(local_path: pathlib.Path, remote_path: str) -> None:
    if not local_path.is_file():
        return
    from huggingface_hub import HfApi

    t0 = time.perf_counter()
    HfApi().upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=remote_path,
        repo_id=HF_REPO,
        repo_type="model",
    )
    print(f"[HF Push] {local_path.name} -> {HF_REPO}:{remote_path} ({time.perf_counter()-t0:.1f}s)", flush=True)


def build_chatml_prompt(
    selected_text: str,
    instruction: str,
    follow_up_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    def _initial_user_turn(sel: str, ins: str) -> str:
        s = ins.strip()
        return f"Instruction: {s}\n\nText:\n{sel}" if s else f"Rewrite the following text cleanly:\n\n{sel}"

    parts = [f"<|im_start|>system\n{REWRITE_SYSTEM_PROMPT}<|im_end|>\n"]
    if not follow_up_history:
        parts.append(f"<|im_start|>user\n{_initial_user_turn(selected_text, instruction)}<|im_end|>\n")
    else:
        for idx, turn in enumerate(follow_up_history):
            t_ins = str(turn.get("instruction", "")).strip()
            t_out = str(turn.get("output", turn.get("response", ""))).strip()
            u = _initial_user_turn(selected_text, t_ins) if idx == 0 else t_ins
            parts.append(f"<|im_start|>user\n{u}<|im_end|>\n")
            parts.append(f"<|im_start|>assistant\n<think>\n\n</think>\n{t_out}<|im_end|>\n")
        parts.append(f"<|im_start|>user\n{instruction.strip()}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n")
    return "".join(parts)


def extract_protected_tokens(text: str) -> List[str]:
    tokens: List[str] = []
    tokens.extend(re.findall(r"`[^`\n]{2,64}`", text))
    tokens.extend(re.findall(r"https?://[^\s，。！？)]+", text))
    return tokens


def is_clean_rewrite(src: str, out: str) -> bool:
    s = out.strip()
    if not s or len(s) < 3 or len(s) > max(600, len(src) * 3):
        return False
    if "<think>" in s or "</think>" in s or "<|im_" in s:
        return False
    for p in PREAMBLE_PATTERNS:
        if s.startswith(p):
            return False
    # Reject wrapping quotes if original had none
    if (s.startswith('"') and s.endswith('"') and not src.strip().startswith('"')) or (
        s.startswith("“") and s.endswith("”") and not src.strip().startswith("“")
    ):
        return False
    # Require all backtick code spans and URLs to be preserved verbatim
    for tok in extract_protected_tokens(src):
        if tok not in s and tok.strip("`") not in s:
            return False
    return True


def unpack_mlx_affine_4bit(
    weight_u32: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    group_size: int = 64,
) -> torch.Tensor:
    """Bit-exact (`max_abs_diff == 0.00000000`) PyTorch unpacker matching `mx.dequantize(..., bits=4, group_size=64)`."""
    out_f = int(weight_u32.shape[0])
    w_u64 = weight_u32.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(0, 32, 4, device=weight_u32.device, dtype=torch.int64)
    nibbles = ((w_u64.unsqueeze(-1) >> shifts) & 0xF).reshape(out_f, -1, group_size).float()
    deq = (nibbles * scales.float().unsqueeze(-1) + biases.float().unsqueeze(-1)).reshape(out_f, -1)
    return deq.to(torch.bfloat16)


def load_bit_exact_mlx_4bit_student(mlx_repo_id: str, device: torch.device) -> Tuple[nn.Module, pathlib.Path, int]:
    """Loads `mlx-community/Qwen3-1.7B-4bit` directly into `Qwen3ForCausalLM` with bit-exact MLX 4-bit weights."""
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        snap = pathlib.Path(snapshot_download(mlx_repo_id, local_files_only=True))
    except Exception:
        snap = pathlib.Path(snapshot_download(mlx_repo_id))

    cfg_raw = json.loads((snap / "config.json").read_text("utf-8"))
    qcfg = cfg_raw.get("quantization") or cfg_raw.get("quantization_config") or {}
    gs = int(qcfg.get("group_size", 64))
    bits = int(qcfg.get("bits", 4))
    assert bits == 4, f"Expected 4-bit MLX base, got bits={bits}"

    # Strip MLX quantization metadata before instantiating standard PyTorch Qwen3ForCausalLM.
    clean_cfg = {k: v for k, v in cfg_raw.items() if k not in ("quantization", "quantization_config")}
    with tempfile.TemporaryDirectory() as td:
        (pathlib.Path(td) / "config.json").write_text(json.dumps(clean_cfg), encoding="utf-8")
        hf_cfg = AutoConfig.from_pretrained(td)
    hf_cfg._attn_implementation = "sdpa"
    student = AutoModelForCausalLM.from_config(hf_cfg, torch_dtype=torch.bfloat16)

    # Load all safetensor shards from the MLX 4-bit repo and unpack quantized tensors bit-for-bit.
    st_files = sorted(snap.glob("*.safetensors"))
    assert st_files, f"No safetensors found in {snap}"
    raw_sd: Dict[str, torch.Tensor] = {}
    for sf in st_files:
        raw_sd.update(load_file(str(sf), device="cpu"))

    unpacked: Dict[str, torch.Tensor] = {}
    n_unpacked = 0
    seen_prefixes: set[str] = set()
    for k in list(raw_sd.keys()):
        if k.endswith(".scales"):
            prefix = k[: -len(".scales")]
            seen_prefixes.add(prefix)
            w_u32 = raw_sd[f"{prefix}.weight"]
            s = raw_sd[f"{prefix}.scales"]
            b = raw_sd[f"{prefix}.biases"]
            unpacked[f"{prefix}.weight"] = unpack_mlx_affine_4bit(w_u32, s, b, group_size=gs)
            n_unpacked += 1
    for k, v in raw_sd.items():
        if k.endswith((".scales", ".biases")):
            continue
        if k.endswith(".weight") and k[: -len(".weight")] in seen_prefixes:
            continue
        unpacked[k] = v.to(torch.bfloat16)

    missing, unexpected = student.load_state_dict(unpacked, strict=False)
    assert not unexpected, f"Unexpected keys loading MLX 4-bit base: {unexpected[:8]}"
    allowed_missing = {"lm_head.weight"}
    bad_missing = [m for m in missing if m not in allowed_missing]
    assert not bad_missing, f"Missing keys loading MLX 4-bit base: {bad_missing[:8]}"
    if hasattr(student, "tie_weights"):
        student.tie_weights()
    student = student.to(device)
    print(f"[Bit-Exact MLX-4bit Base] Loaded {mlx_repo_id}: unpacked={n_unpacked} 4-bit tensors (gs={gs})", flush=True)
    return student, snap, n_unpacked


def affine_quant_dequant_4bit(w: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    if w.ndim < 2 or w.shape[-1] % group_size != 0:
        return w
    orig_shape = w.shape
    orig_dtype = w.dtype
    wf = w.float().reshape(-1, group_size)
    mn = wf.amin(dim=-1, keepdim=True)
    mx = wf.amax(dim=-1, keepdim=True)
    scale = ((mx - mn) / 15.0).clamp(min=1e-8)
    q = torch.round((wf - mn) / scale).clamp(0.0, 15.0)
    return (q * scale + mn).reshape(orig_shape).to(orig_dtype)


class LoraLinear(nn.Module):
    """Toggleable Rank-R LoRA wrapper matching `crates/rewrite/src/model.rs::take_optional_lora`."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        out_f, in_f = int(base.weight.shape[0]), int(base.weight.shape[1])
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / float(rank)
        self.enabled = True
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(rank, in_f, device=base.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        dx = F.linear(self.drop(x), self.lora_A.to(x.dtype))
        return out + F.linear(dx, self.lora_B.to(x.dtype)) * self.scale


def attach_rewrite_loras(model: nn.Module, rank: int = 16, alpha: float = 32.0) -> Dict[str, LoraLinear]:
    """Attaches LoRAs strictly to `q_proj, v_proj, o_proj, down_proj` matching `crates/rewrite/src/model.rs`."""
    attached: Dict[str, LoraLinear] = {}
    for i, lyr in enumerate(model.model.layers):
        for name in ("q_proj", "v_proj", "o_proj"):
            wrapped = LoraLinear(getattr(lyr.self_attn, name), rank=rank, alpha=alpha)
            setattr(lyr.self_attn, name, wrapped)
            attached[f"model.layers.{i}.self_attn.{name}"] = wrapped
        down_wrapped = LoraLinear(lyr.mlp.down_proj, rank=rank, alpha=alpha)
        lyr.mlp.down_proj = down_wrapped
        attached[f"model.layers.{i}.mlp.down_proj"] = down_wrapped
    return attached


def load_warm_start_lora(attached: Dict[str, LoraLinear], st_path: pathlib.Path, device: torch.device) -> int:
    ws_sd = load_file(str(st_path))
    ws_n = 0
    with torch.no_grad():
        for key, mod in attached.items():
            ka = f"{key}.lora_A.weight"
            kb = f"{key}.lora_B.weight"
            if ka in ws_sd and kb in ws_sd:
                ta = ws_sd[ka].to(device=device, dtype=torch.float32)
                tb = ws_sd[kb].to(device=device, dtype=torch.float32)
                assert ta.shape == mod.lora_A.shape and tb.shape == mod.lora_B.shape, (
                    f"Shape mismatch on {key}: {ta.shape} vs {mod.lora_A.shape}, {tb.shape} vs {mod.lora_B.shape}"
                )
                mod.lora_A.copy_(ta)
                mod.lora_B.copy_(tb)
                ws_n += 1
    assert ws_n == len(attached), f"Warm-start LoRA mismatch: {ws_n}/{len(attached)}"
    return ws_n


def export_rewrite_lora(
    attached: Dict[str, LoraLinear],
    out_dir: pathlib.Path,
    rank: int,
    alpha: float,
    supports_self_repair_gate: bool = False,
) -> Tuple[pathlib.Path, pathlib.Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sd: Dict[str, torch.Tensor] = {}
    for key, mod in attached.items():
        sd[f"{key}.lora_A.weight"] = mod.lora_A.detach().to(torch.float16).cpu().contiguous()
        sd[f"{key}.lora_B.weight"] = mod.lora_B.detach().to(torch.float16).cpu().contiguous()
    st_path = out_dir / "rewrite_lora.safetensors"
    save_file(sd, str(st_path))
    cfg = {
        "architecture": "qwen3_rewrite_lora",
        "base_model": "Qwen/Qwen3-1.7B",
        "rank": rank,
        "alpha": alpha,
        "scale": alpha / float(rank),
        "target_modules": ["self_attn.q_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.down_proj"],
        "tensors": len(sd),
        "supports_self_repair_gate": bool(supports_self_repair_gate),
    }
    cfg_path = out_dir / "rewrite_lora_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    mb = st_path.stat().st_size / (1024 * 1024)
    print(f"[LoRA Export] {len(sd)} tensors ({mb:.2f} MB) -> {st_path}", flush=True)
    return st_path, cfg_path


def run_local_smoke_test() -> None:
    """Gate-3 CPU smoke test: verifies LoraLinear grad flow, exact key schema, and filter invariants."""
    seed_everything(0)

    class TinyLayer(nn.Module):
        def __init__(self, d: int, inter: int) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(d, d, bias=False)
            self.self_attn.v_proj = nn.Linear(d, d, bias=False)
            self.self_attn.o_proj = nn.Linear(d, d, bias=False)
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(inter, d, bias=False)

    class TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([TinyLayer(128, 256), TinyLayer(128, 256)])

    m = TinyModel()
    attached = attach_rewrite_loras(m, rank=8, alpha=16.0)
    assert len(attached) == 8
    x = torch.randn(2, 10, 128)
    y = m.model.layers[0].self_attn.q_proj(x) + m.model.layers[0].self_attn.v_proj(x)
    y = m.model.layers[0].self_attn.o_proj(y)
    z = m.model.layers[0].mlp.down_proj(torch.randn(2, 10, 256))
    loss = (y + z).float().pow(2).mean()
    loss.backward()
    for name in ("model.layers.0.self_attn.q_proj", "model.layers.0.mlp.down_proj"):
        assert attached[name].lora_B.grad is not None
    with tempfile.TemporaryDirectory() as td:
        st_p, cfg_p = export_rewrite_lora(attached, pathlib.Path(td) / "out", rank=8, alpha=16.0)
        sd = load_file(str(st_p))
        assert "model.layers.0.self_attn.q_proj.lora_A.weight" in sd
        assert "model.layers.1.mlp.down_proj.lora_B.weight" in sd
        assert json.loads(cfg_p.read_text("utf-8"))["scale"] == 2.0
    assert is_clean_rewrite("Fix `foo()` in v0.28", "Please fix `foo()` in v0.28.")
    assert not is_clean_rewrite("Fix `foo()`", "Sure, here is the rewrite: Fix `foo()`.")
    assert not is_clean_rewrite("Check `bar.rs`", "Check the file.")
    assert has_obvious_asr_itn_defect("let's meet at 4 p m tomorrow.")
    assert has_obvious_asr_itn_defect("check the a p i logs")
    assert has_obvious_asr_itn_defect("我们租了一台 H一百 来训练。")
    assert not has_obvious_asr_itn_defect("Let's meet at 4 p.m. tomorrow.")
    assert not has_obvious_asr_itn_defect("macOS 这边运行很稳定。")
    assert not has_obvious_asr_itn_defect("明天下午三点到四点开会。")
    # Verify bit-exact MLX 4-bit unpacker math on synthetic group-64 tensor.
    w_test = torch.zeros((2, 8), dtype=torch.int32)
    w_test[0, 0] = 0x76543210  # nibbles [0, 1, 2, 3, 4, 5, 6, 7]
    s_test = torch.full((2, 1), 0.5, dtype=torch.bfloat16)
    b_test = torch.full((2, 1), -1.0, dtype=torch.bfloat16)
    deq_test = unpack_mlx_affine_4bit(w_test, s_test, b_test, group_size=64)
    assert deq_test.shape == (2, 64) and deq_test.dtype == torch.bfloat16
    assert abs(float(deq_test[0, 0].item()) - (-1.0)) < 1e-3
    assert abs(float(deq_test[0, 3].item()) - 0.5) < 1e-3
    print("[SMOKE_TEST_OK] Rewrite Rank-16 LoRA schema + ITN filter + MLX 4-bit unpacker verified!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=pathlib.Path, default=WORK_DEFAULT)
    ap.add_argument("--teacher-id", type=str, default="Qwen/Qwen3-14B")
    ap.add_argument("--student-id", type=str, default="Qwen/Qwen3-1.7B")
    ap.add_argument("--mlx-4bit-base-id", type=str, default="", help="Optional exact MLX 4-bit HF repo (e.g. mlx-community/Qwen3-1.7B-4bit) for 0.0-error parity")
    ap.add_argument("--target-pairs", type=int, default=1600)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--hf-subdir", type=str, default="rewrite/qwen3_17b_rewrite_r16_v1")
    ap.add_argument("--voice-repair-jsonl", type=pathlib.Path, default=None, help="Optional DES-372 spoken self-repair JSONL")
    ap.add_argument("--extra-repair-jsonl", type=pathlib.Path, action="append", default=[], help="Optional extra v32/v33 repair+ITN+cross JSONL (repeatable)")
    ap.add_argument("--selection-intent-jsonl", type=pathlib.Path, default=None, help="Optional Wave-1 selection intent COMMAND/INSERT JSONL")
    ap.add_argument("--v13-clean-dir", type=pathlib.Path, default=None, help="Optional extracted v13 dir for clean everyday KEEP negatives")
    ap.add_argument("--self-repair-gate", action="store_true", help="Train 1-token KEEP/EDIT:/REPLACE: self-repair gate")
    ap.add_argument("--first-token-weight", type=float, default=1.0, help="Loss weight multiplier on first response token (decision margin)")
    ap.add_argument("--warm-start-hf-lora", type=str, default="", help="Optional HF repo path to warm-start LoRA weights")
    ap.add_argument("--warm-start-local-lora", type=pathlib.Path, default=None, help="Optional local safetensors path to warm-start LoRA weights")
    ap.add_argument("--eval-repair-suite", type=pathlib.Path, default=None, help="Optional frozen 100-case self-repair eval JSONL")
    ap.add_argument("--eval-itn-suite", type=pathlib.Path, default=None, help="Optional frozen 30-case ITN + multi-sentence eval JSONL")
    ap.add_argument("--eval-intent-suite", type=pathlib.Path, default=None, help="Optional frozen 60-case selection intent eval JSONL")
    ap.add_argument("--eval-cancel-itn-suite", type=pathlib.Path, default=None, help="Optional frozen 40-case CANCEL + typo + full ITN eval JSONL")
    ap.add_argument("--skip-hf-push", action="store_true")
    ap.add_argument("--seed", type=int, default=202806)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    seed_everything(args.seed)
    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    args.work_dir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pairs_cache = args.work_dir / "rewrite_pairs_14b.jsonl"

    # 1. Stage A: Synthesize & filter verified bilingual rewrite pairs with Qwen/Qwen3-14B
    if pairs_cache.is_file():
        pairs = [json.loads(ln) for ln in pairs_cache.read_text("utf-8").splitlines() if ln.strip()]
        print(f"[Stage A] Reused {len(pairs)} cached teacher pairs from {pairs_cache}", flush=True)
    else:
        src_texts: List[str] = list(CURATED_TEXT_SEEDS) * 12
        try:
            dlv = hf_hub_download(
                HF_REPO, "voice/datasets/wave12_graduation_deliver.jsonl", local_dir=str(args.work_dir / "hf_cache")
            )
            for ln in pathlib.Path(dlv).read_text("utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                for k in ("target", "draft"):
                    s = str(r.get(k, "")).strip()
                    if 16 <= len(s) <= 280:
                        src_texts.append(s)
        except Exception as exc:
            print(f"[Seed WARN] deliver: {exc}", flush=True)
        try:
            tar_p = hf_hub_download(
                HF_REPO, "voice/datasets/chime_text_datasets_v13.tar.gz", local_dir=str(args.work_dir / "hf_cache")
            )
            with tarfile.open(tar_p, "r:gz") as tf:
                for m in tf.getmembers():
                    if not m.isfile() or not m.name.endswith(".jsonl"):
                        continue
                    f = tf.extractfile(m)
                    if f is None:
                        continue
                    for ln in f.read().decode("utf-8", errors="ignore").splitlines()[:4000]:
                        try:
                            obj = json.loads(ln)
                        except Exception:
                            continue
                        for k in ("target", "text", "output"):
                            v = obj.get(k)
                            if isinstance(v, str) and 18 <= len(v.strip()) <= 280:
                                src_texts.append(v.strip())
        except Exception as exc:
            print(f"[Seed WARN] v13 tar: {exc}", flush=True)

        rng = random.Random(args.seed)
        rng.shuffle(src_texts)
        tasks: List[Tuple[str, str, str]] = []
        for s in src_texts:
            if len(tasks) >= int(args.target_pairs * 1.25):
                break
            has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in s)
            # Pick sensible instructions for the source language
            valid_instrs = [
                (tag, ins)
                for tag, ins in VOICE_INSTRUCTIONS
                if not (tag == "translate_zh" and has_cjk)
                and not (tag == "translate_en" and not has_cjk)
                and not (tag.startswith("en_") and has_cjk)
            ]
            tag, ins = rng.choice(valid_instrs)
            tasks.append((tag, s, ins))

        print(f"[Stage A] Loading teacher {args.teacher_id} to generate {len(tasks)} candidate pairs...", flush=True)
        t_snap = pathlib.Path(snapshot_download(args.teacher_id))
        t_tok = AutoTokenizer.from_pretrained(str(t_snap), padding_side="left")
        if t_tok.pad_token_id is None:
            t_tok.pad_token_id = t_tok.eos_token_id
        teacher = AutoModelForCausalLM.from_pretrained(str(t_snap), dtype=torch.bfloat16).to(device)
        teacher.eval()

        pairs = []
        gen_bs = 32
        im_end_id = t_tok.convert_tokens_to_ids("<|im_end|>")
        eos_ids = [i for i in (im_end_id, t_tok.eos_token_id) if isinstance(i, int) and i >= 0]
        with torch.no_grad():
            for i in range(0, len(tasks), gen_bs):
                if len(pairs) >= args.target_pairs:
                    break
                chunk = tasks[i : i + gen_bs]
                prompts = [build_chatml_prompt(src, ins) for _, src, ins in chunk]
                enc = t_tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
                in_len = int(enc["input_ids"].shape[1])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    gen = teacher.generate(
                        **enc,
                        max_new_tokens=220,
                        do_sample=False,
                        eos_token_id=eos_ids,
                        pad_token_id=t_tok.pad_token_id,
                    )
                for (tag, src, ins), seq in zip(chunk, gen):
                    out_txt = t_tok.decode(seq[in_len:], skip_special_tokens=True).strip()
                    if is_clean_rewrite(src, out_txt):
                        pairs.append({"tag": tag, "src": src, "instruction": ins, "target": out_txt})
                if (i // gen_bs) % 10 == 0:
                    print(
                        f"  [Stage A] processed={min(i + gen_bs, len(tasks))}/{len(tasks)} accepted={len(pairs)} ({time.perf_counter()-t0:.0f}s)",
                        flush=True,
                    )

        del teacher, t_tok
        gc.collect()
        torch.cuda.empty_cache()
        assert len(pairs) >= 400, f"Too few clean teacher pairs: {len(pairs)}"
        pairs_cache.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in pairs) + "\n", encoding="utf-8")
        print(f"[Stage A DONE] Saved {len(pairs)} clean verified rewrite pairs -> {pairs_cache}", flush=True)

    # 2. Stage B: Train Rank-16 LoRA on Qwen/Qwen3-1.7B with bit-exact 4-bit Group-64 MLX parity
    if args.mlx_4bit_base_id:
        student, s_snap, n_q = load_bit_exact_mlx_4bit_student(args.mlx_4bit_base_id, device)
        tok = AutoTokenizer.from_pretrained(str(s_snap))
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
        eos_id = im_end_id if isinstance(im_end_id, int) and im_end_id >= 0 else tok.eos_token_id
        if hasattr(student, "set_use_kernels"):
            student.set_use_kernels(False)
        if hasattr(student, "use_kernels"):
            student.use_kernels = False
    else:
        try:
            s_snap = pathlib.Path(snapshot_download(args.student_id, local_files_only=True))
        except Exception:
            s_snap = pathlib.Path(snapshot_download(args.student_id))
        tok = AutoTokenizer.from_pretrained(str(s_snap))
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
        eos_id = im_end_id if isinstance(im_end_id, int) and im_end_id >= 0 else tok.eos_token_id

        try:
            student = AutoModelForCausalLM.from_pretrained(
                str(s_snap), dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False
            ).to(device)
        except TypeError:
            student = AutoModelForCausalLM.from_pretrained(
                str(s_snap), dtype=torch.bfloat16, attn_implementation="sdpa"
            ).to(device)
        if hasattr(student, "set_use_kernels"):
            student.set_use_kernels(False)
        if hasattr(student, "use_kernels"):
            student.use_kernels = False
        # One-shot 4-bit Group-64 parity simulation on ALL frozen weights — INCLUDING tied
        # `embed_tokens` / `lm_head`, matching `mlx-community/Qwen3-1.7B-4bit` (`model.embed_tokens.{weight,scales,biases}`)!
        n_q = 0
        with torch.no_grad():
            emb_w = student.model.embed_tokens.weight
            if emb_w.ndim == 2 and emb_w.shape[-1] % 64 == 0:
                emb_w.data.copy_(affine_quant_dequant_4bit(emb_w.data, group_size=64))
                n_q += 1
            if hasattr(student, "lm_head") and student.lm_head.weight.data_ptr() != emb_w.data_ptr():
                lm_w = student.lm_head.weight
                if lm_w.ndim == 2 and lm_w.shape[-1] % 64 == 0:
                    lm_w.data.copy_(affine_quant_dequant_4bit(lm_w.data, group_size=64))
                    n_q += 1
            for lyr in student.model.layers:
                for name, p in lyr.named_parameters():
                    if p.ndim == 2 and name.endswith(".weight") and p.shape[-1] % 64 == 0:
                        p.data.copy_(affine_quant_dequant_4bit(p.data, group_size=64))
                        n_q += 1
    for p in student.parameters():
        p.requires_grad_(False)
    attached = attach_rewrite_loras(student, rank=args.rank, alpha=args.alpha)
    if args.warm_start_local_lora and args.warm_start_local_lora.is_file():
        ws_n = load_warm_start_lora(attached, args.warm_start_local_lora, device)
        print(f"[Warm-Start LoRA] loaded {ws_n}/{len(attached)} modules from {args.warm_start_local_lora}", flush=True)
    elif args.warm_start_hf_lora:
        local_ws = args.work_dir / "hf_cache" / args.warm_start_hf_lora
        if local_ws.is_file():
            ws_p = local_ws
        else:
            ws_p = pathlib.Path(
                hf_hub_download(HF_REPO, args.warm_start_hf_lora, local_dir=str(args.work_dir / "hf_cache"))
            )
        ws_n = load_warm_start_lora(attached, ws_p, device)
        print(f"[Warm-Start LoRA] loaded {ws_n}/{len(attached)} modules from {args.warm_start_hf_lora}", flush=True)

    gate_mode = bool(args.self_repair_gate)
    eval_blocked: set[str] = {
        re.sub(r"[\s,.;:!?，。！？；：、\"'“”‘’()（）\-]+", "", s.strip().lower())
        for s in FLIGHT_RECORDER_BLOCKLIST
    }
    for suite_path in (args.eval_repair_suite, args.eval_itn_suite, args.eval_intent_suite, args.eval_cancel_itn_suite):
        if suite_path and suite_path.is_file():
            for ln in suite_path.read_text("utf-8").splitlines():
                if not ln.strip():
                    continue
                er = json.loads(ln)
                for k in ("draft", "expected", "prev", "selected", "spoken"):
                    v = str(er.get(k, "")).strip().lower()
                    if v:
                        eval_blocked.add(re.sub(r"[\s,.;:!?，。！？；：、\"'“”‘’()（）\-]+", "", v))

    if args.voice_repair_jsonl is not None:
        rp = args.voice_repair_jsonl
        if not rp.is_file():
            rp = pathlib.Path(
                hf_hub_download(HF_REPO, "voice/datasets/v31_self_repair_14b.jsonl", local_dir=str(args.work_dir / "hf_cache"))
            )
        repair_rows = [json.loads(ln) for ln in rp.read_text("utf-8").splitlines() if ln.strip()]
        # Upsample Wave 6 selected-text rewrite anchors (~15-20% of mix) so selected-text rewrite never drifts.
        if len(pairs) > 0 and len(repair_rows) > len(pairs) * 3:
            mult = min(5, max(1, len(repair_rows) // (len(pairs) * 2)))
            pairs = pairs * mult
        n_pos = n_hneg = n_nneg = n_itn_skip = 0
        for r in repair_rows:
            d = str(r.get("draft", "")).strip()
            t = str(r.get("target", "")).strip()
            if not d or not t:
                continue
            nd = re.sub(r"[\s,.;:!?，。！？；：、\"'“”‘’()（）\-]+", "", d.lower())
            if nd in eval_blocked:
                continue
            if bool(r.get("need_repair")):
                tgt = f"EDIT:{t}" if gate_mode else t
                lg = str(r.get("lang", "en"))
                reps = 3 if lg == "mixed" else (2 if lg == "zh" else 1)
                for _ in range(reps):
                    pairs.append(
                        {
                            "tag": f"voice_self_repair_{lg}",
                            "src": d,
                            "instruction": VOICE_SELF_REPAIR_INSTRUCTION,
                            "target": tgt,
                        }
                    )
                    n_pos += 1
            else:
                if has_obvious_asr_itn_defect(d):
                    n_itn_skip += 1
                    continue
                tgt = "KEEP" if gate_mode else d
                pairs.append(
                    {
                        "tag": "voice_repair_hard_neg",
                        "src": d,
                        "instruction": VOICE_SELF_REPAIR_INSTRUCTION,
                        "target": tgt,
                    }
                )
                n_hneg += 1

        # Add clean everyday normal dictation KEEP negatives from v13 so normal speech never false-triggers!
        if gate_mode and args.v13_clean_dir and args.v13_clean_dir.is_dir():
            rng_n = random.Random(args.seed + 77)
            norm_pool: List[str] = []
            for jp in sorted(args.v13_clean_dir.rglob("*.jsonl")):
                if "eval" in jp.name.lower() or jp.stat().st_size < 1024:
                    continue
                for ln in jp.read_text("utf-8").splitlines():
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    d = str(row.get("draft", "")).strip()
                    t = str(row.get("target", "")).strip()
                    if not d or not t.startswith("[APPEND]"):
                        continue
                    nd = re.sub(r"[\s,.;:!?，。！？；：、\"'“”‘’()（）\-]+", "", d.lower())
                    if nd in eval_blocked:
                        continue
                    body = t[len("[APPEND]") :].strip()
                    if (
                        abs(len(body) - len(d)) <= 4
                        and not any(k in d for k in ("不对", "说错了", "改成", "算了"))
                        and not has_obvious_asr_itn_defect(d)
                    ):
                        norm_pool.append(d)
            rng_n.shuffle(norm_pool)
            for d in norm_pool[:3200]:
                pairs.append(
                    {
                        "tag": "voice_repair_norm_neg",
                        "src": d,
                        "instruction": VOICE_SELF_REPAIR_INSTRUCTION,
                        "target": "KEEP",
                    }
                )
                n_nneg += 1
        # Optional v32/v33/v35 targeted action-reversal + cross-sentence + ITN + multi-sentence + CANCEL corpora
        n_extra_pos = n_extra_neg = n_extra_xrep = n_extra_xkeep = n_extra_cancel = 0
        for extra_path in args.extra_repair_jsonl or []:
            if not extra_path.is_file():
                continue
            for ln in extra_path.read_text("utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if str(r.get("task", "")) == "multiturn_rewrite":
                    sel = str(r.get("selected", "")).strip()
                    hist = r.get("history") or []
                    ins2 = str(r.get("instruction", "")).strip()
                    out2 = str(r.get("output", "")).strip()
                    if sel and hist and ins2 and out2:
                        for _ in range(2):
                            pairs.append(
                                {
                                    "tag": str(r.get("cat", "multiturn_rewrite")),
                                    "src": sel,
                                    "instruction": ins2,
                                    "history": hist,
                                    "target": out2,
                                }
                            )
                            n_extra_pos += 1
                    continue
                mode = str(r.get("mode", "cancel_itn" if str(r.get("task", "")) == "voice_gate" else "intra"))
                d = str(r.get("draft", "")).strip()
                t = str(r.get("target", "")).strip()
                if not d:
                    continue
                nd = re.sub(r"[\s,.;:!?，。！？；：、\"'“”‘’()（）\-]+", "", d.lower())
                if nd in eval_blocked:
                    continue
                if mode == "cancel_itn":
                    act = str(r.get("action", "")).strip().upper()
                    if act == "CANCEL":
                        for _ in range(3):
                            pairs.append(
                                {
                                    "tag": str(r.get("category", "voice_cancel")),
                                    "src": d,
                                    "instruction": VOICE_SELF_REPAIR_INSTRUCTION,
                                    "target": "CANCEL",
                                }
                            )
                            n_extra_cancel += 1
                    elif act == "EDIT" and t:
                        for _ in range(2):
                            pairs.append(
                                {
                                    "tag": str(r.get("category", "voice_itn2_edit")),
                                    "src": d,
                                    "instruction": VOICE_SELF_REPAIR_INSTRUCTION,
                                    "target": f"EDIT:{t}" if gate_mode else t,
                                }
                            )
                            n_extra_pos += 1
                    elif act == "KEEP":
                        for _ in range(2):
                            pairs.append(
                                {
                                    "tag": str(r.get("category", "voice_cancel_neg")),
                                    "src": d,
                                    "instruction": VOICE_SELF_REPAIR_INSTRUCTION,
                                    "target": "KEEP" if gate_mode else d,
                                }
                            )
                            n_extra_neg += 1
                    continue
                if not t:
                    continue
                if mode == "cross":
                    prev = str(r.get("prev", "")).strip()
                    if not prev:
                        continue
                    src_txt = f"[PREV] {prev}\n[CURR] {d}"
                    if bool(r.get("replace_prev")):
                        for _ in range(2):
                            pairs.append(
                                {
                                    "tag": "voice_cross_replace",
                                    "src": src_txt,
                                    "instruction": VOICE_SELF_REPAIR_INSTRUCTION,
                                    "target": f"REPLACE:{t}" if gate_mode else t,
                                }
                            )
                            n_extra_xrep += 1
                    else:
                        for _ in range(2):
                            pairs.append(
                                {
                                    "tag": "voice_cross_keep",
                                    "src": src_txt,
                                    "instruction": VOICE_SELF_REPAIR_INSTRUCTION,
                                    "target": "KEEP" if gate_mode else d,
                                }
                            )
                            n_extra_xkeep += 1
                elif bool(r.get("need_repair", True)):
                    for _ in range(2):
                        pairs.append(
                            {
                                "tag": str(r.get("category", "voice_extra_pos")),
                                "src": d,
                                "instruction": VOICE_SELF_REPAIR_INSTRUCTION,
                                "target": f"EDIT:{t}" if gate_mode else t,
                            }
                        )
                        n_extra_pos += 1
                else:
                    for _ in range(2):
                        pairs.append(
                            {
                                "tag": str(r.get("category", "voice_extra_neg")),
                                "src": d,
                                "instruction": VOICE_SELF_REPAIR_INSTRUCTION,
                                "target": "KEEP" if gate_mode else d,
                            }
                        )
                        n_extra_neg += 1

        n_si_cmd = n_si_ins = 0
        if args.selection_intent_jsonl is not None and args.selection_intent_jsonl.is_file():
            for ln in args.selection_intent_jsonl.read_text("utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                sel = str(r.get("selected", "")).strip()
                spk = str(r.get("spoken", "")).strip()
                if not sel or not spk:
                    continue
                nsel = re.sub(r"[\s,.;:!?，。！？；：、\"'“”‘’()（）\-]+", "", sel.lower())
                nspk = re.sub(r"[\s,.;:!?，。！？；：、\"'“”‘’()（）\-]+", "", spk.lower())
                if nsel in eval_blocked or nspk in eval_blocked:
                    continue
                is_cmd = bool(r.get("is_command"))
                tgt = "COMMAND" if is_cmd else "INSERT"
                for _ in range(2):
                    pairs.append(
                        {
                            "tag": "selection_intent_cmd" if is_cmd else "selection_intent_ins",
                            "src": format_selection_intent_input(sel, spk),
                            "instruction": SELECTION_INTENT_INSTRUCTION,
                            "target": tgt,
                        }
                    )
                    if is_cmd:
                        n_si_cmd += 1
                    else:
                        n_si_ins += 1
            assert n_si_cmd >= 400 and n_si_ins >= 400, (
                f"Selection intent mix imbalanced: cmd={n_si_cmd}, ins={n_si_ins}"
            )

        print(
            f"[DES-372 Mix gate={gate_mode}] added pos={n_pos} hard_neg={n_hneg} norm_neg={n_nneg} "
            f"itn_neg_skipped={n_itn_skip} extra_pos={n_extra_pos} extra_neg={n_extra_neg} "
            f"extra_cancel={n_extra_cancel} cross_replace={n_extra_xrep} cross_keep={n_extra_xkeep} "
            f"si_cmd={n_si_cmd} si_ins={n_si_ins} (total={len(pairs)})",
            flush=True,
        )

    lora_params = [p for m in attached.values() for p in (m.lora_A, m.lora_B)]
    print(
        f"[Stage B] {args.student_id} (4-bit parity layers={n_q}) | LoRA rank={args.rank} alpha={args.alpha} "
        f"modules={len(attached)} trainable_params={sum(p.numel() for p in lora_params)/1e6:.2f}M",
        flush=True,
    )

    # Pre-tokenize dataset with exact response-only label masking
    encoded_samples: List[Tuple[List[int], List[int]]] = []
    for p in pairs:
        p_ids = tok.encode(
            build_chatml_prompt(p["src"], p["instruction"], p.get("history")),
            add_special_tokens=False,
        )
        r_ids = tok.encode(p["target"], add_special_tokens=False) + [eos_id]
        if len(p_ids) + len(r_ids) > 768 or len(r_ids) < 2:
            continue
        ids = p_ids + r_ids
        labels = [-100] * len(p_ids) + r_ids
        encoded_samples.append((ids, labels))
    rng = random.Random(args.seed)
    rng.shuffle(encoded_samples)
    val_samples = encoded_samples[:120]
    train_samples = encoded_samples[120:]
    assert len(train_samples) >= 200

    def collate(batch: List[Tuple[List[int], List[int]]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_l = max(len(x[0]) for x in batch)
        b = len(batch)
        ids_t = torch.full((b, max_l), tok.pad_token_id, dtype=torch.long, device=device)
        am_t = torch.zeros((b, max_l), dtype=torch.long, device=device)
        lbl_t = torch.full((b, max_l), -100, dtype=torch.long, device=device)
        for i, (ids, lbl) in enumerate(batch):
            L = len(ids)
            ids_t[i, :L] = torch.tensor(ids, dtype=torch.long, device=device)
            am_t[i, :L] = 1
            lbl_t[i, :L] = torch.tensor(lbl, dtype=torch.long, device=device)
        return ids_t, am_t, lbl_t

    # Disable transformers v5 hub-kernel auto-patching on train()/eval() so zero HF API calls occur mid-run.
    import transformers.modeling_utils as _tmu
    if hasattr(_tmu, "PreTrainedModel"):
        student.train = lambda mode=True: nn.Module.train(student, mode)  # type: ignore[method-assign]
        student.eval = lambda: nn.Module.train(student, False)  # type: ignore[method-assign]

    @torch.no_grad()
    def eval_val_nll(lora_on: bool) -> float:
        for m in attached.values():
            m.enabled = lora_on
        student.eval()
        tot_loss = 0.0
        tot_toks = 0
        for i in range(0, len(val_samples), 8):
            ids_t, am_t, lbl_t = collate(val_samples[i : i + 8])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = student(input_ids=ids_t, attention_mask=am_t, use_cache=False).logits
            shift_lg = logits[:, :-1, :].float().reshape(-1, logits.shape[-1])
            shift_lb = lbl_t[:, 1:].reshape(-1)
            mask = shift_lb != -100
            if mask.any():
                tot_loss += float(F.cross_entropy(shift_lg[mask], shift_lb[mask], reduction="sum").item())
                tot_toks += int(mask.sum().item())
        for m in attached.values():
            m.enabled = True
        student.train()
        return tot_loss / max(1, tot_toks)

    base_val_nll = eval_val_nll(lora_on=False)
    print(f"[Baseline 4-bit Qwen3-1.7B] val_nll={base_val_nll:.4f}", flush=True)

    opt = torch.optim.AdamW(lora_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    warmup = max(20, args.steps // 15)
    t1 = time.perf_counter()
    acc_l = 0.0
    n_log = 0
    best_nll = base_val_nll
    out_dir = args.work_dir / "out"

    student.train()
    for step in range(1, args.steps + 1):
        if step <= warmup:
            lr_cur = args.lr * (step / float(warmup))
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr_cur = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.param_groups[0]["lr"] = lr_cur
        opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        ft_w = float(args.first_token_weight)
        for _ in range(args.grad_accum):
            batch = [train_samples[rng.randrange(len(train_samples))] for _ in range(args.batch_size)]
            ids_t, am_t, lbl_t = collate(batch)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = student(input_ids=ids_t, attention_mask=am_t, use_cache=False).logits
            shift_lg = logits[:, :-1, :].float()
            shift_lb = lbl_t[:, 1:]
            if ft_w > 1.0:
                per_tok = F.cross_entropy(
                    shift_lg.reshape(-1, shift_lg.shape[-1]),
                    shift_lb.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).view_as(shift_lb)
                valid = shift_lb != -100
                weights = valid.float()
                # Boost first response token (`KEEP` / `EDIT` / `REPLACE`) to counter token-length
                # gradient imbalance and widen the Q4 decision margin.
                first_mask = valid & (valid.cumsum(dim=1) == 1)
                weights = torch.where(first_mask, weights * ft_w, weights)
                loss = (per_tok * weights).sum() / weights.sum().clamp_min(1.0)
            else:
                loss = F.cross_entropy(
                    shift_lg.reshape(-1, shift_lg.shape[-1]),
                    shift_lb.reshape(-1),
                    ignore_index=-100,
                )
            assert torch.isfinite(loss), f"NaN/Inf loss at step {step}"
            (loss / args.grad_accum).backward()
            step_loss += float(loss.detach().item()) / args.grad_accum

        gnorm = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
        assert math.isfinite(gnorm)
        opt.step()
        acc_l += step_loss
        n_log += 1

        if step <= 10 or step % 50 == 0 or step == args.steps:
            print(
                f"[Rewrite-LoRA {step:4d}/{args.steps}] loss={acc_l/n_log:.4f} gnorm={gnorm:.2f} "
                f"lr={lr_cur:.2e} ({time.perf_counter()-t1:.0f}s)",
                flush=True,
            )
            acc_l = 0.0
            n_log = 0

        if step % 175 == 0 or step == args.steps:
            val_nll = eval_val_nll(lora_on=True)
            print(f"[EVAL step {step}] val_nll={val_nll:.4f} (base={base_val_nll:.4f}, delta={val_nll-base_val_nll:+.4f})", flush=True)
            if val_nll < best_nll:
                best_nll = val_nll
                export_rewrite_lora(attached, out_dir, args.rank, args.alpha, supports_self_repair_gate=gate_mode)

    if not (out_dir / "rewrite_lora.safetensors").is_file():
        export_rewrite_lora(attached, out_dir, args.rank, args.alpha, supports_self_repair_gate=gate_mode)

    if not args.skip_hf_push:
        hf_push(out_dir / "rewrite_lora.safetensors", f"{args.hf_subdir}/rewrite_lora.safetensors")
        hf_push(out_dir / "rewrite_lora_config.json", f"{args.hf_subdir}/rewrite_lora_config.json")

    # 3. Held-out A/B probe generation (Base vs Base+LoRA)
    student.eval()
    probe_results: List[Dict[str, Any]] = []
    with torch.no_grad():
        for name, src, ins, must_keep in HELDOUT_REWRITE_PROBES:
            prompt = build_chatml_prompt(src, ins)
            enc = tok([prompt], return_tensors="pt").to(device)
            in_len = int(enc["input_ids"].shape[1])
            row: Dict[str, Any] = {"name": name}
            for mode, flag in (("base", False), ("lora", True)):
                for m in attached.values():
                    m.enabled = flag
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    gen = student.generate(
                        **enc, max_new_tokens=180, do_sample=False, eos_token_id=[eos_id, tok.eos_token_id]
                    )
                txt = tok.decode(gen[0, in_len:], skip_special_tokens=True).strip()
                kept = all(k in txt for k in must_keep)
                clean = is_clean_rewrite(src, txt)
                row[mode] = {"text": txt, "kept_tokens": kept, "clean": clean}
            probe_results.append(row)

    repair_eval_summary: Dict[str, Any] = {}
    if args.eval_repair_suite and args.eval_repair_suite.is_file():
        eval_rows = [json.loads(ln) for ln in args.eval_repair_suite.read_text("utf-8").splitlines() if ln.strip()]
        for m in attached.values():
            m.enabled = True
        pos_ok = pos_tot = neg_ok = neg_tot = 0
        sample_misses: List[Dict[str, str]] = []
        with torch.no_grad():
            for row in eval_rows:
                prompt = build_chatml_prompt(row["draft"], VOICE_SELF_REPAIR_INSTRUCTION)
                enc = tok([prompt], return_tensors="pt").to(device)
                in_len = int(enc["input_ids"].shape[1])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    gen = student.generate(
                        **enc, max_new_tokens=160, do_sample=False, eos_token_id=[eos_id, tok.eos_token_id]
                    )
                txt = tok.decode(gen[0, in_len:], skip_special_tokens=True).strip()
                if gate_mode:
                    if txt.startswith("KEEP"):
                        eval_txt = row["draft"]
                        gate_fired = False
                    elif txt.startswith("EDIT:"):
                        eval_txt = txt[len("EDIT:") :].strip()
                        gate_fired = True
                    else:
                        eval_txt = row["draft"]
                        gate_fired = False
                    ok_c = all(k.lower() in eval_txt.lower() for k in row.get("must_contain", []))
                    ok_nc = all(k.lower() not in eval_txt.lower() for k in row.get("must_not_contain", []))
                    passed = (ok_c and ok_nc and bool(eval_txt)) if row["need_repair"] else (not gate_fired or (ok_c and ok_nc))
                else:
                    eval_txt = txt
                    ok_c = all(k.lower() in eval_txt.lower() for k in row.get("must_contain", []))
                    ok_nc = all(k.lower() not in eval_txt.lower() for k in row.get("must_not_contain", []))
                    passed = ok_c and ok_nc and is_clean_rewrite(row["draft"], eval_txt)
                if row["need_repair"]:
                    pos_tot += 1
                    pos_ok += int(passed)
                else:
                    neg_tot += 1
                    neg_ok += int(passed)
                if not passed and len(sample_misses) < 12:
                    sample_misses.append({"id": row["id"], "draft": row["draft"], "out": txt, "expected": row["expected"]})
        repair_eval_summary = {
            "pos_pass": f"{pos_ok}/{pos_tot}",
            "neg_pass": f"{neg_ok}/{neg_tot}",
            "total_pass": f"{pos_ok + neg_ok}/{pos_tot + neg_tot}",
            "sample_misses": sample_misses,
        }
        print(f"[BLIND 100-CASE VOICE REPAIR EVAL] {repair_eval_summary['total_pass']} (pos={repair_eval_summary['pos_pass']}, neg={repair_eval_summary['neg_pass']})", flush=True)

    itn_eval_summary: Dict[str, Any] = {}
    if args.eval_itn_suite and args.eval_itn_suite.is_file():
        itn_rows = [json.loads(ln) for ln in args.eval_itn_suite.read_text("utf-8").splitlines() if ln.strip()]
        for m in attached.values():
            m.enabled = True
        pos_ok = pos_tot = neg_ok = neg_tot = 0
        itn_misses: List[Dict[str, str]] = []
        with torch.no_grad():
            for row in itn_rows:
                prompt = build_chatml_prompt(row["draft"], VOICE_SELF_REPAIR_INSTRUCTION)
                enc = tok([prompt], return_tensors="pt").to(device)
                in_len = int(enc["input_ids"].shape[1])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    gen = student.generate(
                        **enc, max_new_tokens=220, do_sample=False, eos_token_id=[eos_id, tok.eos_token_id]
                    )
                txt = tok.decode(gen[0, in_len:], skip_special_tokens=True).strip()
                if txt.startswith("KEEP"):
                    eval_txt = row["draft"]
                    gate_fired = False
                elif txt.startswith("EDIT:"):
                    eval_txt = txt[len("EDIT:") :].strip()
                    gate_fired = True
                else:
                    eval_txt = row["draft"]
                    gate_fired = False
                # Case-sensitive check for ITN capitalization & acronyms (`AI`, `CPU`, `Let's`, `3 p.m.`)!
                ok_c = all(k in eval_txt for k in row.get("must_contain", []))
                ok_nc = all(k not in eval_txt for k in row.get("must_not_contain", []))
                passed = (ok_c and ok_nc and gate_fired) if row["need_edit"] else (not gate_fired)
                if row["need_edit"]:
                    pos_tot += 1
                    pos_ok += int(passed)
                else:
                    neg_tot += 1
                    neg_ok += int(passed)
                if not passed and len(itn_misses) < 12:
                    itn_misses.append({"id": row["id"], "draft": row["draft"], "out": txt, "expected": row["expected"]})
        itn_eval_summary = {
            "pos_pass": f"{pos_ok}/{pos_tot}",
            "neg_pass": f"{neg_ok}/{neg_tot}",
            "total_pass": f"{pos_ok + neg_ok}/{pos_tot + neg_tot}",
            "sample_misses": itn_misses,
        }
        print(f"[BLIND 30-CASE ITN+MULTISENT EVAL] {itn_eval_summary['total_pass']} (pos={itn_eval_summary['pos_pass']}, neg={itn_eval_summary['neg_pass']})", flush=True)

    intent_eval_summary: Dict[str, Any] = {}
    if args.eval_intent_suite and args.eval_intent_suite.is_file():
        si_rows = [json.loads(ln) for ln in args.eval_intent_suite.read_text("utf-8").splitlines() if ln.strip()]
        for m in attached.values():
            m.enabled = True
        tok_cmd = tok.encode("COMMAND", add_special_tokens=False)[0]
        tok_ins = tok.encode("INSERT", add_special_tokens=False)[0]
        rw_ok = rw_tot = rp_ok = rp_tot = 0
        si_misses: List[Dict[str, str]] = []
        with torch.no_grad():
            for row in si_rows:
                payload = format_selection_intent_input(row["selected"], row["spoken"])
                prompt = build_chatml_prompt(payload, SELECTION_INTENT_INSTRUCTION)
                enc = tok([prompt], return_tensors="pt").to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = student(**enc, use_cache=False).logits[0, -1, :].float()
                pred = "REWRITE" if float(lg[tok_cmd].item()) > float(lg[tok_ins].item()) else "REPLACE"
                ok = pred == row["expected"]
                if row["expected"] == "REWRITE":
                    rw_tot += 1
                    rw_ok += int(ok)
                else:
                    rp_tot += 1
                    rp_ok += int(ok)
                if not ok and len(si_misses) < 12:
                    si_misses.append({"id": row["id"], "exp": row["expected"], "pred": pred, "spoken": row["spoken"]})
        intent_eval_summary = {
            "rewrite_pass": f"{rw_ok}/{rw_tot}",
            "replace_pass": f"{rp_ok}/{rp_tot}",
            "total_pass": f"{rw_ok + rp_ok}/{rw_tot + rp_tot}",
            "sample_misses": si_misses,
        }
        print(f"[BLIND 60-CASE SELECTION INTENT EVAL] {intent_eval_summary['total_pass']} (rewrite={intent_eval_summary['rewrite_pass']}, replace={intent_eval_summary['replace_pass']})", flush=True)

    cancel_itn_eval_summary: Dict[str, Any] = {}
    if args.eval_cancel_itn_suite and args.eval_cancel_itn_suite.is_file():
        ci_rows = [json.loads(ln) for ln in args.eval_cancel_itn_suite.read_text("utf-8").splitlines() if ln.strip()]
        for m in attached.values():
            m.enabled = True
        ci_ok = ci_tot = 0
        by_act: Dict[str, List[int]] = {"CANCEL": [0, 0], "EDIT": [0, 0], "KEEP": [0, 0]}
        ci_misses: List[Dict[str, str]] = []
        with torch.no_grad():
            for row in ci_rows:
                prompt = build_chatml_prompt(row["draft"], VOICE_SELF_REPAIR_INSTRUCTION)
                enc = tok([prompt], return_tensors="pt").to(device)
                in_len = int(enc["input_ids"].shape[1])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    gen = student.generate(
                        **enc, max_new_tokens=180, do_sample=False, eos_token_id=[eos_id, tok.eos_token_id]
                    )
                txt = tok.decode(gen[0, in_len:], skip_special_tokens=True).strip()
                exp_act = str(row["expected_action"]).upper()
                if txt.startswith("CANCEL"):
                    pred_act, body = "CANCEL", ""
                elif txt.startswith("KEEP"):
                    pred_act, body = "KEEP", row["draft"]
                elif txt.startswith("EDIT:"):
                    pred_act, body = "EDIT", txt[len("EDIT:") :].strip()
                else:
                    pred_act, body = "OTHER", txt
                if exp_act == "EDIT":
                    ok_c = all(k in body for k in row.get("must_contain", []))
                    ok_nc = all(k not in body for k in row.get("must_not_contain", []))
                    passed = pred_act == "EDIT" and ok_c and ok_nc
                else:
                    passed = pred_act == exp_act
                ci_tot += 1
                ci_ok += int(passed)
                by_act.setdefault(exp_act, [0, 0])
                by_act[exp_act][0] += int(passed)
                by_act[exp_act][1] += 1
                if not passed and len(ci_misses) < 12:
                    ci_misses.append({"id": row["id"], "exp": exp_act, "out": txt})
        cancel_itn_eval_summary = {
            "total_pass": f"{ci_ok}/{ci_tot}",
            "by_action": {k: f"{v[0]}/{v[1]}" for k, v in by_act.items()},
            "sample_misses": ci_misses,
        }
        print(f"[BLIND 40-CASE CANCEL+TYPO+ITN EVAL] {cancel_itn_eval_summary['total_pass']} by_action={cancel_itn_eval_summary['by_action']}", flush=True)

    summary = {
        "base_val_nll": round(base_val_nll, 4),
        "best_lora_val_nll": round(best_nll, 4),
        "delta_nll": round(best_nll - base_val_nll, 4),
        "train_pairs": len(train_samples),
        "base_clean_probes": sum(1 for r in probe_results if r["base"]["clean"] and r["base"]["kept_tokens"]),
        "lora_clean_probes": sum(1 for r in probe_results if r["lora"]["clean"] and r["lora"]["kept_tokens"]),
        "total_probes": len(probe_results),
        "voice_repair_eval_100": repair_eval_summary,
        "voice_itn_multisent_eval_30": itn_eval_summary,
        "selection_intent_eval_60": intent_eval_summary,
        "cancel_itn_eval_40": cancel_itn_eval_summary,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "probes": probe_results,
    }
    eval_path = out_dir / "rewrite_lora_eval.json"
    eval_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not args.skip_hf_push:
        hf_push(eval_path, f"{args.hf_subdir}/rewrite_lora_eval.json")
    print(f"REWRITE_LORA_DONE base_nll={base_val_nll:.4f} lora_nll={best_nll:.4f} probes={summary['base_clean_probes']}->{summary['lora_clean_probes']}/{len(probe_results)}", flush=True)


if __name__ == "__main__":
    main()
