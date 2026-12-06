#!/usr/bin/env python3
"""
Chime v0.28.0 (DES-370 §1.3): Direct Online `Qwen/Qwen3-14B-Base` Distillation into
`Chime-iOS-4L-Q4` (4L, d=384, 6Q/2KV, head_dim=64, mlp=1024, tied 16,384 bilingual vocab).

Key engineering invariants (ml-training Gates 0-4):
- Zero-contamination streaming corpus (strictly excludes `m-a-p/COIG-CQIA` and `clue/clue`).
- Curated 16,384-token bilingual vocabulary (specials + space + single ASCII + top 4,500 CJK
  single chars + top 2,000 clean English/tech + top Chinese words), 1-to-1 mapped into
  `Qwen/Qwen3-14B-Base`'s native `lm_head` for exact zero-approximation logit KL distillation.
- Sequence block length `64` matching iOS `CoreMLMicroReranker.maxSequenceLength == 64`.
- Joint objective: full-16K temperature-scaled KL + homophone subspace KL + CE + SNLM `log Z`
  anchor + 4-bit group-64 affine STE QAT (matching CoreML 4-bit palettized export).
- Immediate HuggingFace Hub persistence (`mlpupil/chime-models` -> `ios/micro_4l_q4_v1/`) right
  after best-checkpoint export and strict reload verification.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import random
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from train_ios_micro_snlm import (  # noqa: E402
    ChimeIOS4LConfig,
    ChimeIOS4LForCausalLM,
    load_clean_state_dict,
    save_clean_checkpoint,
    seed_everything,
)

HF_REPO = "mlpupil/chime-models"
HF_BASE_VOCAB_PATH = "tier1/soup50_bi12l_fp16/vocab.json"
DEFAULT_SUB_K = 24
BANNED_CORPUS_REPOS = ("m-a-p/COIG-CQIA", "clue/clue")

HOMOPHONE_PROBES: Tuple[Tuple[str, str, str], ...] = (
    ("。，", "这件事交给我吧", "这件事交给我爸"),
    ("。，", "还是你想得比较周到", "还是你想的比较周到"),
    ("。，", "他说得非常有道理", "他说的非常有道理"),
    ("。，", "干得漂亮", "干的漂亮"),
    ("。，", "不好意思让你久等了", "不好意思让你就等了"),
    ("。，", "盛了一碗米饭", "剩了一碗米饭"),
    ("。，", "电影院的座位已经选好了", "电影院的作为已经选好了"),
    ("。，", "把手机从口袋里拿出来", "拔手机从口袋里拿出来"),
    ("。如果把人比作食物的话，", "我是一个饼", "我是一个病"),
    ("。我家养了一只橘猫，每天早上跳到床上叫我起床，今天", "它", "他"),
    ("。这一版和", "上一版", "上一般"),
    ("。保护公民合法", "权利", "权力"),
    ("。绝不能滥用", "权力", "权利"),
    ("。，", "请再试一次", "请在试一次"),
    ("。，", "慢慢地走过来", "慢慢的走过来"),
    ("。，", "这个问题必须解决", "这个问题必需解决"),
    ("。，", "部署到生产环境", "部属到生产环境"),
    ("。，", "代码评审已经通过了", "代码平审已经通过了"),
    ("。，", "我们需要重新梳理一下需求", "我们需要重新书理一下需求"),
    ("。，", "银行卡余额不足", "银行卡于额不足"),
    ("。，", "帮我 review 这个 PR", "帮我 review 这哥 PR"),
    ("。，", "用 Rust 写个 CLI", "用 Rust 写哥 CLI"),
    ("。，", "借助 Copilot 补全样板代码", "借助 Copilot 不全样板代码"),
    ("。，", "这个模型支持多语言推理", "这个模型支持多语言推里"),
)


def curate_16k_vocab(base_vocab_36k: Sequence[str], target_size: int = 16_384) -> List[str]:
    """Curates an exact `target_size` bilingual vocabulary from Chime's 36K base vocabulary."""
    selected: List[str] = []
    seen: set[str] = set()

    def add(tok: str) -> None:
        if tok not in seen and len(selected) < target_size:
            seen.add(tok)
            selected.append(tok)

    # 1. Special tokens, space, and core punctuation
    add("<|endoftext|>")
    add("<unk>")
    add(" ")
    for t in base_vocab_36k[:128]:
        add(t)

    # 2. All single ASCII printable chars (letters, digits, punctuation) for zero-OOV English/code
    for code in range(33, 127):
        add(chr(code))

    # 3. Top 4,500 common single CJK characters
    cjk_singles = [
        t for t in base_vocab_36k[:24_000] if len(t) == 1 and "\u4e00" <= t <= "\u9fff"
    ]
    for t in cjk_singles[:4_500]:
        add(t)

    # 4. Top 2,000 clean English / tech tokens
    en_clean = [
        t
        for t in base_vocab_36k
        if t.isascii()
        and any(c.isalpha() for c in t)
        and 2 <= len(t) <= 14
        and all(c.isalnum() or c in " -_." for c in t)
    ]
    for t in en_clean[:2_000]:
        add(t)

    # 5. Fill remaining slots with highest-frequency Chinese multi-char words
    for t in base_vocab_36k[:24_000]:
        add(t)
    for t in base_vocab_36k:
        add(t)

    assert len(selected) == target_size, f"expected {target_size} tokens, got {len(selected)}"
    return selected


class GreedyCompactTokenizer:
    """Deterministic longest-match tokenizer mirroring iOS `CoreMLMicroReranker.swift`."""

    def __init__(self, vocab: Sequence[str]) -> None:
        self.vocab = list(vocab)
        self.t2i: Dict[str, int] = {t: i for i, t in enumerate(self.vocab)}
        self.bos_id = 0
        self.unk_id = 1
        self.max_len = min(14, max((len(t) for t in self.vocab[2:]), default=1))

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        i = 0
        n = len(text)
        t2i = self.t2i
        max_len = self.max_len
        while i < n:
            matched_id: Optional[int] = None
            matched_len = 0
            lim = min(max_len, n - i)
            for L in range(lim, 0, -1):
                tid = t2i.get(text[i : i + L])
                if tid is not None:
                    matched_id = tid
                    matched_len = L
                    break
            if matched_id is not None:
                ids.append(matched_id)
                i += matched_len
            else:
                ids.append(self.unk_id)
                i += 1
        return ids


def fake_quant_affine_g64(w: torch.Tensor, bits: int = 4, group_size: int = 64) -> torch.Tensor:
    """Group-wise affine STE fake quantization matching CoreML 4-bit grouped palettization."""
    if w.ndim < 2 or w.shape[-1] % group_size != 0:
        return w
    orig_shape = w.shape
    w_g = w.reshape(-1, group_size)
    w_min = w_g.amin(dim=-1, keepdim=True)
    w_max = w_g.amax(dim=-1, keepdim=True)
    qmax = float((1 << bits) - 1)
    scale = ((w_max - w_min) / qmax).clamp_min(1e-6)
    q = torch.round((w_g - w_min) / scale).clamp(0.0, qmax)
    w_deq = (q * scale + w_min).reshape(orig_shape)
    return w + (w_deq - w).detach()


class QatLinearWrapper(nn.Module):
    """Lightweight STE QAT wrapper for nn.Linear; strips cleanly on export."""

    def __init__(self, linear: nn.Linear, bits: int = 4, group_size: int = 64) -> None:
        super().__init__()
        self.linear = linear
        self.bits = bits
        self.group_size = group_size
        self.qat_enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = (
            fake_quant_affine_g64(self.linear.weight, self.bits, self.group_size)
            if self.qat_enabled
            else self.linear.weight
        )
        return F.linear(x, w, self.linear.bias)


def attach_qat_wrappers(model: ChimeIOS4LForCausalLM, bits: int = 4, group_size: int = 64) -> None:
    """Replaces linear projections in transformer blocks with STE QAT wrappers."""
    for layer in model.layers:
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            orig = getattr(layer.self_attn, attr)
            if isinstance(orig, nn.Linear):
                setattr(layer.self_attn, attr, QatLinearWrapper(orig, bits, group_size))
        for attr in ("gate_proj", "up_proj", "down_proj"):
            orig = getattr(layer.mlp, attr)
            if isinstance(orig, nn.Linear):
                setattr(layer.mlp, attr, QatLinearWrapper(orig, bits, group_size))


def set_qat_enabled(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, QatLinearWrapper):
            m.qat_enabled = enabled


def extract_clean_state_dict(model: ChimeIOS4LForCausalLM) -> Dict[str, torch.Tensor]:
    """Extracts clean unwrapped FP16 state dict with zero QAT wrapper prefixes or duplicate lm_head."""
    clean: Dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        # Strip `.linear.` introduced by QatLinearWrapper
        clean_name = name.replace(".linear.", ".")
        if clean_name.startswith("lm_head."):
            continue
        clean[clean_name] = param.detach().to(torch.float16).cpu().contiguous()
    return clean


def build_new_to_old_qwen_map(vocab: Sequence[str], teacher_snap: pathlib.Path) -> torch.Tensor:
    """Maps each compact vocab token 1-to-1 to its Qwen3-14B native token ID (`-1` if multi-piece)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(teacher_snap), trust_remote_code=False)
    mapping = torch.full((len(vocab),), -1, dtype=torch.long)
    eos_id = int(tok.eos_token_id if tok.eos_token_id is not None else 151643)
    mapping[0] = eos_id
    mapped = 1
    for i, surface in enumerate(vocab):
        if i in (0, 1):
            continue
        ids = tok.encode(surface, add_special_tokens=False)
        if len(ids) == 1:
            mapping[i] = int(ids[0])
            mapped += 1
    coverage = 100.0 * mapped / max(1, len(vocab))
    print(f"[vocab-map] 1-to-1 Qwen3-14B mapped tokens: {mapped}/{len(vocab)} ({coverage:.2f}%)", flush=True)
    assert mapped >= int(len(vocab) * 0.70), f"too few 1-to-1 mapped tokens: {mapped}/{len(vocab)}"
    return mapping


def build_homophone_table(vocab: Sequence[str], max_group: int = DEFAULT_SUB_K) -> Dict[str, torch.Tensor]:
    """Groups single/multi-char CJK tokens sharing identical Pinyin into homophone confusion sets."""
    from pypinyin import Style, lazy_pinyin

    py_groups: Dict[str, List[int]] = {}
    for idx, surface in enumerate(vocab):
        if idx < 2:
            continue
        if not all("\u4e00" <= ch <= "\u9fff" for ch in surface):
            continue
        if len(surface) > 4:
            continue
        py = "".join(lazy_pinyin(surface, style=Style.NORMAL))
        if py and py.isascii():
            py_groups.setdefault(py, []).append(idx)

    v = len(vocab)
    group_ids = torch.zeros((v, max_group), dtype=torch.long)
    group_mask = torch.zeros((v, max_group), dtype=torch.bool)
    group_weight = torch.zeros((v,), dtype=torch.float32)

    multi_groups = 0
    for ids in py_groups.values():
        if len(ids) < 2:
            continue
        multi_groups += 1
        top = ids[:max_group]
        for tid in top:
            others = [x for x in top if x != tid]
            row = [tid] + others[: max_group - 1]
            group_ids[tid, : len(row)] = torch.tensor(row, dtype=torch.long)
            group_mask[tid, : len(row)] = True
            group_weight[tid] = 1.0

    # Explicitly merge polyphonic/high-impact IME confusion sets that `lazy_pinyin` splits
    # (e.g. `地` defaults to `di` instead of `de`, leaving it out of `{的, 地, 得}`!) and boost
    # high-frequency daily typing confusables (`3.0x` homophone subspace KL weight).
    vocab_to_id = {t: i for i, t in enumerate(vocab)}
    HIGH_IMPACT_CONFUSABLES: Tuple[Tuple[str, ...], ...] = (
        ("的", "地", "得"),
        ("在", "再"),
        ("做", "作"),
        ("他", "她", "它"),
        ("那", "哪"),
        ("以", "已"),
        ("吧", "爸", "把", "拔"),
        ("像", "象"),
        ("须", "需"),
        ("带", "代"),
        ("长", "常"),
        ("进", "近"),
        ("连", "联"),
        ("记", "纪"),
        ("分", "份"),
        ("必须", "必需"),
        ("权利", "权力"),
        ("座位", "作为"),
        ("部署", "部属"),
        ("反应", "反映"),
        ("启用", "起用"),
        ("盈利", "营利"),
        ("截止", "截至"),
        ("爆发", "暴发"),
        ("制定", "制订"),
    )
    boosted_ids: set[int] = set()
    for cset in HIGH_IMPACT_CONFUSABLES:
        present = [vocab_to_id[w] for w in cset if w in vocab_to_id]
        if len(present) < 2:
            continue
        for tid in present:
            boosted_ids.add(tid)
            existing = [
                int(x)
                for x, m in zip(group_ids[tid].tolist(), group_mask[tid].tolist())
                if m and int(x) != tid
            ]
            merged = [tid] + [x for x in present if x != tid]
            for x in existing:
                if x not in merged and len(merged) < max_group:
                    merged.append(x)
            group_ids[tid].zero_()
            group_mask[tid].zero_()
            group_ids[tid, : len(merged)] = torch.tensor(merged, dtype=torch.long)
            group_mask[tid, : len(merged)] = True
            group_weight[tid] = 3.0

    print(
        f"[homophone-table] built {multi_groups:,} multi-entry homophone groups "
        f"(active tokens={int((group_weight > 0).sum().item()):,}/{v}, high_impact_boosted={len(boosted_ids)})",
        flush=True,
    )
    return {
        "group_ids": group_ids,
        "group_mask": group_mask,
        "group_weight": group_weight,
    }


def collect_zero_contamination_passages(target_chars: int = 80_000_000) -> List[str]:
    """Streams diverse Chinese + bilingual tech prose strictly excluding holdout benchmarks."""
    from datasets import load_dataset

    sources = [
        ("BelleGroup/train_0.5M_CN", None, "train", ["instruction", "output"], 0.30),
        ("opencsg/FineWeb-Edu-Chinese-V2.1", None, "train", ["text"], 0.42),
        ("FreedomIntelligence/Alpaca-GPT4-ZH", None, "train", ["instruction", "output"], 0.10),
        ("wikimedia/wikipedia", "20231101.zh", "train", ["text"], 0.18),
    ]
    for repo, _, _, _, _ in sources:
        assert repo not in BANNED_CORPUS_REPOS, f"contaminated repo forbidden: {repo}"

    passages: List[str] = []
    total_chars = 0
    for repo, subset, split, fields, frac in sources:
        if total_chars >= target_chars:
            break
        cap = int(target_chars * frac)
        try:
            print(f"[corpus] streaming {repo} ({subset or 'default'}, cap={cap/1e6:.1f}M chars)...", flush=True)
            ds = (
                load_dataset(repo, subset, split=split, streaming=True)
                if subset
                else load_dataset(repo, split=split, streaming=True)
            )
            src_chars = 0
            taken = 0
            for row in ds:
                parts = [str(row.get(f, "")).strip() for f in fields if row.get(f)]
                merged = "\n".join(p for p in parts if p)
                if len(merged) < 20:
                    continue
                cjk = sum(1 for c in merged[:240] if "\u4e00" <= c <= "\u9fff")
                if cjk < 10:
                    continue
                snippet = merged[:512].replace("\n\n", "\n")
                passages.append(snippet)
                total_chars += len(snippet)
                src_chars += len(snippet)
                taken += 1
                if src_chars >= cap or total_chars >= target_chars:
                    break
            print(f"  -> {taken:,} passages ({src_chars/1e6:.2f}M chars)", flush=True)
        except Exception as exc:
            print(f"  -> skipped {repo}: {exc}", flush=True)

    assert len(passages) >= 1_000, f"corpus too small: {len(passages)} passages"
    random.Random(2028).shuffle(passages)
    print(f"[corpus] total={len(passages):,} passages ({total_chars/1e6:.2f}M chars)", flush=True)
    return passages


def pack_blocks(
    passages: Sequence[str],
    tok: GreedyCompactTokenizer,
    seq_len: int = 64,
    max_blocks: int = 240_000,
) -> torch.Tensor:
    """Packs passages into fixed `[N, seq_len]` token blocks starting with BOS (`0`)."""
    buf: List[int] = [tok.bos_id]
    blocks: List[List[int]] = []
    sep = tok.t2i.get("。", tok.bos_id)
    for text in passages:
        ids = tok.encode(text)
        if not ids:
            continue
        buf.extend(ids)
        buf.append(sep)
        while len(buf) >= seq_len:
            blocks.append(buf[:seq_len])
            buf = [tok.bos_id] + buf[seq_len:]
            if len(blocks) >= max_blocks:
                break
        if len(blocks) >= max_blocks:
            break
    assert len(blocks) >= 512, f"insufficient packed blocks: {len(blocks)}"
    packed = torch.tensor(blocks, dtype=torch.int32)
    print(f"[pack] blocks shape={tuple(packed.shape)} (seq_len={seq_len})", flush=True)
    return packed


def compute_distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    valid_vocab_mask: torch.Tensor,
    valid_tok_mask: torch.Tensor,
    group_ids_gpu: torch.Tensor,
    group_mask_gpu: torch.Tensor,
    group_weight_gpu: torch.Tensor,
    snlm_c: torch.Tensor,
    kl_temp: float,
    ce_weight: float,
    hom_weight: float,
    snlm_lambda: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Computes full-16K KL + homophone subspace KL + CE + SNLM logZ anchor with strict masking."""
    v = student_logits.shape[-1]
    z_s = student_logits.reshape(-1, v).float()
    z_t = teacher_logits.reshape(-1, v).float()
    tgt = targets.reshape(-1)
    vtok = valid_tok_mask.reshape(-1)

    if not vtok.any():
        zero = z_s.sum() * 0.0
        return zero, {"kl": 0.0, "ce": 0.0, "hom": 0.0, "snlm": 0.0}

    z_s_v = z_s[vtok]
    z_t_v = z_t[vtok]
    tgt_v = tgt[vtok].clamp(0, v - 1)

    # Mask unmapped vocab entries out of KL so fallback tokens never corrupt KL gradients
    z_s_kl = z_s_v.masked_fill(~valid_vocab_mask.unsqueeze(0), -1e4)
    z_t_kl = z_t_v.masked_fill(~valid_vocab_mask.unsqueeze(0), -1e4)
    log_p_s = F.log_softmax(z_s_kl / kl_temp, dim=-1)
    p_t = F.softmax(z_t_kl / kl_temp, dim=-1)
    kl_loss = F.kl_div(log_p_s, p_t, reduction="batchmean") * (kl_temp * kl_temp)

    ce_loss = F.cross_entropy(z_s_v, tgt_v)

    # SNLM log-partition calibration anchor: E[(logsumexp(z_s) - c)^2]
    log_z = torch.logsumexp(z_s_v, dim=-1)
    snlm_loss = ((log_z - snlm_c) ** 2).mean()

    # Homophone subspace KL (sharpens same-pinyin discrimination for iOS top-6 reranking)
    g_ids = group_ids_gpu[tgt_v]
    g_msk = group_mask_gpu[tgt_v]
    g_w = group_weight_gpu[tgt_v]
    has_g = g_w > 0.0
    if has_g.any():
        idx_h = has_g.nonzero(as_tuple=False).squeeze(-1)
        sub_s = z_s_v[idx_h].gather(1, g_ids[idx_h]).masked_fill(~g_msk[idx_h], -1e4)
        sub_t = z_t_v[idx_h].gather(1, g_ids[idx_h]).masked_fill(~g_msk[idx_h], -1e4)
        per_tok_hom = F.kl_div(
            F.log_softmax(sub_s, dim=-1),
            F.softmax(sub_t, dim=-1),
            reduction="none",
        ).sum(dim=-1)
        w_h = g_w[idx_h]
        hom_loss = (per_tok_hom * w_h).sum() / w_h.sum().clamp_min(1.0)
    else:
        hom_loss = z_s_v.sum() * 0.0

    total = kl_loss + ce_weight * ce_loss + hom_weight * hom_loss + snlm_lambda * snlm_loss
    return total, {
        "kl": float(kl_loss.detach().item()),
        "ce": float(ce_loss.detach().item()),
        "hom": float(hom_loss.detach().item()),
        "snlm": float(snlm_loss.detach().item()),
    }


@torch.no_grad()
def evaluate_homophone_probes(
    student: ChimeIOS4LForCausalLM,
    tok: GreedyCompactTokenizer,
    device: torch.device,
) -> Tuple[int, int]:
    student.eval()
    passed = 0
    for ctx, good, bad in HOMOPHONE_PROBES:
        ctx_ids = [i for i in tok.encode(ctx) if i != tok.unk_id] or [tok.bos_id]
        scores = []
        for cand in (good, bad):
            c_ids = [i for i in tok.encode(cand) if i != tok.unk_id]
            if not c_ids:
                scores.append(-1e9)
                continue
            full = torch.tensor([ctx_ids + c_ids], dtype=torch.long, device=device)
            logits = student(full).float()
            lp = F.log_softmax(logits[0], dim=-1)
            s = sum(float(lp[len(ctx_ids) - 1 + j, c_ids[j]]) for j in range(len(c_ids)))
            scores.append(s)
        if scores[0] > scores[1]:
            passed += 1
    student.train()
    return passed, len(HOMOPHONE_PROBES)


def push_to_hf_hub(out_dir: pathlib.Path, hf_subdir: str) -> None:
    """Uploads exported checkpoint files immediately to private `mlpupil/chime-models`."""
    from huggingface_hub import HfApi

    api = HfApi()
    for fname in (
        "config.json",
        "vocab.json",
        "model.safetensors",
        "training_summary.json",
        "model_final.safetensors",
        "final_summary.json",
    ):
        fpath = out_dir / fname
        if fpath.is_file():
            remote = f"{hf_subdir.rstrip('/')}/{fname}"
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=remote,
                repo_id=HF_REPO,
                repo_type="model",
            )
            print(f"[hf-push] uploaded {remote} ({fpath.stat().st_size:,} bytes)", flush=True)


def run_smoke_test() -> None:
    """Gate-3 local CPU smoke test exercising vocab curation, QAT4, -1 masking, and clean export."""
    seed_everything(42)
    device = torch.device("cpu")
    synthetic_base = [f"词{i}" for i in range(25_000)] + [f"word{i}" for i in range(5_000)]
    vocab = curate_16k_vocab(synthetic_base, target_size=256)
    assert len(vocab) == 256 and vocab[0] == "<|endoftext|>" and vocab[1] == "<unk>" and vocab[2] == " "

    cfg = ChimeIOS4LConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        intermediate_size=256,
        vocab_size=256,
        max_position_embeddings=64,
    )
    cfg.validate()
    student = ChimeIOS4LForCausalLM(cfg).to(device)
    attach_qat_wrappers(student, bits=4, group_size=64)
    snlm_c = nn.Parameter(torch.tensor(10.0, device=device))

    # Exercise -1 sentinel masking + valid_vocab_mask
    inp = torch.randint(0, 256, (2, 16), device=device)
    raw_targets = inp[:, 1:].clone()
    raw_targets[0, -2:] = -1
    valid_tok = raw_targets >= 0
    safe_targets = raw_targets.clamp(0, 255)
    valid_vocab_mask = torch.ones(256, dtype=torch.bool, device=device)
    valid_vocab_mask[1] = False

    group_ids = torch.zeros((256, 4), dtype=torch.long, device=device)
    group_mask = torch.zeros((256, 4), dtype=torch.bool, device=device)
    group_weight = torch.zeros((256,), dtype=torch.float32, device=device)
    group_ids[5] = torch.tensor([5, 6, 7, 0])
    group_mask[5, :3] = True
    group_weight[5] = 1.0

    opt = torch.optim.AdamW(list(student.parameters()) + [snlm_c], lr=1e-3)
    student_logits = student(inp)[:, :-1, :]
    teacher_logits = torch.randn_like(student_logits)
    loss, parts = compute_distill_loss(
        student_logits,
        teacher_logits,
        safe_targets,
        valid_vocab_mask,
        valid_tok,
        group_ids,
        group_mask,
        group_weight,
        snlm_c,
        kl_temp=1.2,
        ce_weight=0.1,
        hom_weight=0.5,
        snlm_lambda=0.4,
    )
    assert torch.isfinite(loss), f"non-finite smoke loss: {loss}"
    loss.backward()
    for name, p in student.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"missing/bad grad on {name}"
    opt.step()

    clean_sd = extract_clean_state_dict(student)
    assert all(".linear." not in k and not k.startswith("lm_head.") for k in clean_sd)
    with tempfile.TemporaryDirectory() as td:
        out_dir = pathlib.Path(td)
        from safetensors.torch import load_file, save_file

        save_file(clean_sd, str(out_dir / "model.safetensors"))
        (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
        (out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
        fresh = ChimeIOS4LForCausalLM(cfg).to(device)
        load_clean_state_dict(fresh, load_file(str(out_dir / "model.safetensors")))
        set_qat_enabled(student, False)
        student.eval()
        fresh.eval()
        with torch.no_grad():
            diff = (student(inp).float() - fresh(inp).float()).abs().max().item()
        assert diff < 1e-2, f"reload mismatch: {diff}"

    print(
        f"[SMOKE-TEST PASS] loss={loss.item():.4f} parts={parts} "
        f"clean_keys={len(clean_sd)} reload_max_diff={diff:.6f}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke-test", action="store_true", help="Run Gate-3 local CPU smoke test")
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/work_micro"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/work_micro/out"))
    ap.add_argument("--teacher-base", default="Qwen/Qwen3-14B-Base")
    ap.add_argument("--hf-subdir", default="ios/micro_4l_q4_v1")
    ap.add_argument("--skip-hf-push", action="store_true")
    ap.add_argument("--corpus-chars", type=int, default=80_000_000)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--steps", type=int, default=6_000)
    ap.add_argument("--num-layers", type=int, default=4, help="Student transformer layer count (4 or 6)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--kl-temp", type=float, default=1.25)
    ap.add_argument("--ce-weight", type=float, default=0.10)
    ap.add_argument("--hom-weight", type=float, default=0.60)
    ap.add_argument("--snlm-lambda", type=float, default=0.50)
    ap.add_argument("--qat-start-frac", type=float, default=0.55)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument(
        "--warm-start",
        type=pathlib.Path,
        default=None,
        help="Optional existing model.safetensors to warm-start from (Wave 2 QAT4 refinement)",
    )
    ap.add_argument(
        "--anchor-kl-weight",
        type=float,
        default=0.0,
        help="Optional frozen warm-start Self-KL anchor weight (locks general-domain basin during refinement)",
    )
    ap.add_argument(
        "--bilingual-focus",
        action="store_true",
        help="Mix HF chime_text_datasets_v13 + wave12 spoken/engineering bilingual lines into training blocks",
    )
    ap.add_argument(
        "--extra-jsonl",
        type=pathlib.Path,
        default=None,
        help="Optional clean JSONL (e.g. t1_dev_combined.jsonl) to gently mix into train_blocks (Wave 8d)",
    )
    ap.add_argument("--extra-blocklist", type=pathlib.Path, default=None, help="Holdout blocklist JSON used to strictly filter --extra-jsonl")
    ap.add_argument("--extra-mix-frac", type=float, default=0.10, help="Target fraction of --extra-jsonl blocks (default 0.10)")
    ap.add_argument("--local-base-vocab", type=pathlib.Path, default=None, help="Optional local 36K base vocab.json (avoids private HF download)")
    ap.add_argument("--local-focus-dir", type=pathlib.Path, default=None, help="Optional local dir of clean bilingual JSONLs to mix into focus blocks")
    ap.add_argument("--seed", type=int, default=2028)
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    seed_everything(args.seed)
    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required for online 14B distillation"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download, snapshot_download
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM

    # 1. Build / reuse curated 16,384 bilingual vocabulary
    vocab_path = args.work_dir / "vocab_16k.json"
    warm_vocab_path = (args.warm_start.parent / "vocab.json") if args.warm_start is not None else None
    if warm_vocab_path is not None and warm_vocab_path.is_file():
        vocab = json.loads(warm_vocab_path.read_text("utf-8"))
        vocab_path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
        print(f"[vocab] exact warm-start vocab from {warm_vocab_path} ({len(vocab)} tokens)", flush=True)
    elif vocab_path.is_file():
        vocab = json.loads(vocab_path.read_text("utf-8"))
        print(f"[vocab] reused {vocab_path} ({len(vocab)} tokens)", flush=True)
    else:
        if args.local_base_vocab and args.local_base_vocab.is_file():
            base_vocab_36k = json.loads(args.local_base_vocab.read_text("utf-8"))
        else:
            base_vocab_file = hf_hub_download(
                HF_REPO, HF_BASE_VOCAB_PATH, local_dir=str(args.work_dir / "hf_cache")
            )
            base_vocab_36k = json.loads(pathlib.Path(base_vocab_file).read_text("utf-8"))
        vocab = curate_16k_vocab(base_vocab_36k, target_size=16_384)
        vocab_path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
        print(f"[vocab] curated and saved {vocab_path} ({len(vocab)} tokens)", flush=True)

    tok = GreedyCompactTokenizer(vocab)

    # 2. Build / reuse homophone table & packed seq_len=64 zero-contamination corpus blocks
    hom_path = args.work_dir / "homophone_table.pt"
    if hom_path.is_file():
        hom = torch.load(hom_path, weights_only=True)
    else:
        hom = build_homophone_table(vocab, max_group=DEFAULT_SUB_K)
        torch.save(hom, hom_path)

    blocks_path = args.work_dir / f"blocks_seq{args.seq_len}.pt"
    if blocks_path.is_file():
        packed = torch.load(blocks_path, weights_only=True)
        print(f"[pack] reused {blocks_path}: shape={tuple(packed.shape)}", flush=True)
    else:
        passages = collect_zero_contamination_passages(target_chars=args.corpus_chars)
        packed = pack_blocks(passages, tok, seq_len=args.seq_len)
        torch.save(packed, blocks_path)
        del passages
        gc.collect()

    val_blocks = packed[:512]
    train_blocks = packed[512:]
    if args.bilingual_focus:
        focus_path = args.work_dir / f"blocks_bilingual_focus_seq{args.seq_len}.pt"
        if focus_path.is_file():
            focus_blocks = torch.load(focus_path, weights_only=True)
            print(f"[pack] reused bilingual focus blocks {focus_path}: {tuple(focus_blocks.shape)}", flush=True)
        else:
            import tarfile

            focus_passages: List[str] = []
            if args.local_focus_dir and args.local_focus_dir.is_dir():
                for jp in sorted(args.local_focus_dir.rglob("*.jsonl")):
                    if "eval" in jp.name.lower() or "selection_intent" in jp.name.lower():
                        continue
                    for ln in jp.read_text("utf-8", errors="ignore").splitlines()[:30_000]:
                        ln = ln.strip()
                        if not ln:
                            continue
                        try:
                            obj = json.loads(ln)
                        except Exception:
                            continue
                        for k in ("target", "text", "output", "clean", "zh", "sentence"):
                            v = obj.get(k)
                            if isinstance(v, str):
                                s = v.strip()
                                for pfx in ("[APPEND]", "[REWRITE]", "EDIT:", "REPLACE:"):
                                    if s.startswith(pfx):
                                        s = s[len(pfx) :].strip()
                                if len(s) >= 8 and s not in ("KEEP", "CANCEL", "[NOOP]"):
                                    focus_passages.append(s)
                print(f"[focus] loaded {len(focus_passages)} local bilingual spoken/tech passages from {args.local_focus_dir}", flush=True)
            else:
                try:
                    dlv = hf_hub_download(
                        HF_REPO,
                        "voice/datasets/wave12_graduation_deliver.jsonl",
                        local_dir=str(args.work_dir / "hf_cache"),
                    )
                    for line in pathlib.Path(dlv).read_text("utf-8").splitlines():
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        for key in ("target", "draft", "prev"):
                            txt = str(row.get(key, "")).strip()
                            if len(txt) >= 8:
                                focus_passages.append(txt)
                except Exception as exc:
                    print(f"[focus WARN] wave12_graduation_deliver: {exc}", flush=True)
                try:
                    tar_p = hf_hub_download(
                        HF_REPO,
                        "voice/datasets/chime_text_datasets_v13.tar.gz",
                        local_dir=str(args.work_dir / "hf_cache"),
                    )
                    with tarfile.open(tar_p, "r:gz") as tf:
                        for member in tf.getmembers():
                            if not member.isfile() or not member.name.endswith((".jsonl", ".txt")):
                                continue
                            f = tf.extractfile(member)
                            if f is None:
                                continue
                            raw_lines = f.read().decode("utf-8", errors="ignore").splitlines()
                            for ln in raw_lines[:30_000]:
                                ln = ln.strip()
                                if not ln:
                                    continue
                                if member.name.endswith(".jsonl"):
                                    try:
                                        obj = json.loads(ln)
                                    except Exception:
                                        continue
                                    for k in ("target", "text", "output", "clean", "zh", "sentence"):
                                        v = obj.get(k)
                                        if isinstance(v, str) and len(v.strip()) >= 8:
                                            focus_passages.append(v.strip())
                                elif len(ln) >= 8:
                                    focus_passages.append(ln)
                except Exception as exc:
                    print(f"[focus WARN] chime_text_datasets_v13: {exc}", flush=True)
            if focus_passages:
                random.Random(args.seed).shuffle(focus_passages)
                focus_blocks = pack_blocks(focus_passages, tok, seq_len=args.seq_len)
                torch.save(focus_blocks, focus_path)
                print(f"[pack] built bilingual focus blocks: {tuple(focus_blocks.shape)}", flush=True)
            else:
                focus_blocks = torch.empty((0, args.seq_len), dtype=train_blocks.dtype)
        if int(focus_blocks.shape[0]) > 0:
            # Mix ~40% bilingual spoken/engineering + ~60% general zero-contamination blocks
            rep = max(1, int(train_blocks.shape[0] * 0.65) // max(1, int(focus_blocks.shape[0])))
            train_blocks = torch.cat([train_blocks, focus_blocks.repeat(min(rep, 8), 1)], dim=0)
            print(f"[pack] merged bilingual-focus train_blocks: {tuple(train_blocks.shape)}", flush=True)
    if args.extra_jsonl is not None and args.extra_jsonl.is_file():
        blocked_t: set[str] = set()
        if args.extra_blocklist is not None and args.extra_blocklist.is_file():
            bl = json.loads(args.extra_blocklist.read_text("utf-8"))
            for t in bl.get("expected_texts", bl.get("texts", [])):
                blocked_t.add(str(t).strip())
            assert len(blocked_t) > 0, f"Empty blocklist {args.extra_blocklist}"
        extra_passages: List[str] = []
        for ln in args.extra_jsonl.read_text("utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            exp = row.get("expected")
            if isinstance(exp, list) and exp:
                txt = str(exp[0]).strip()
            else:
                txt = str(row.get("target") or row.get("text") or "").strip()
            if len(txt) < 4 or (len(txt) >= 4 and txt in blocked_t):
                continue
            extra_passages.append(txt)
        if extra_passages:
            random.Random(args.seed + 7).shuffle(extra_passages)
            ex_blocks = pack_blocks(extra_passages, tok, seq_len=args.seq_len)
            if int(ex_blocks.shape[0]) > 0:
                target_extra = int(train_blocks.shape[0] * args.extra_mix_frac / max(0.05, 1.0 - args.extra_mix_frac))
                rep_ex = max(1, min(32, target_extra // int(ex_blocks.shape[0])))
                train_blocks = torch.cat([train_blocks, ex_blocks.repeat(rep_ex, 1)], dim=0)
                print(
                    f"[pack] merged clean extra_jsonl ({len(extra_passages)} passages, {int(ex_blocks.shape[0])}x{rep_ex} blocks, "
                    f"blocked={len(blocked_t)}) -> train_blocks={tuple(train_blocks.shape)}",
                    flush=True,
                )
    n_train = int(train_blocks.shape[0])
    assert n_train >= 1_000, f"train_blocks too small: {n_train}"

    group_ids_gpu = hom["group_ids"].to(device)
    group_mask_gpu = hom["group_mask"].to(device)
    group_weight_gpu = hom["group_weight"].to(device)

    # 3. Load frozen BF16 Qwen/Qwen3-14B-Base super-teacher + exact 16K lm_head slice
    print(f"[teacher] downloading/loading {args.teacher_base}...", flush=True)
    t_snap = pathlib.Path(snapshot_download(args.teacher_base))
    new_to_old = build_new_to_old_qwen_map(vocab, t_snap)
    valid_vocab_mask = (new_to_old >= 0).to(device)
    safe_new_to_old_gpu = new_to_old.clamp_min(0).to(device)

    teacher = AutoModelForCausalLM.from_pretrained(str(t_snap), dtype=torch.bfloat16).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    t_head_src = (
        teacher.model.embed_tokens.weight
        if (getattr(teacher.config, "tie_word_embeddings", True) or not hasattr(teacher, "lm_head"))
        else teacher.lm_head.weight
    )
    teacher_lm_w = t_head_src.index_select(0, safe_new_to_old_gpu).detach().contiguous()
    if hasattr(teacher, "lm_head"):
        teacher.lm_head = nn.Identity()
    torch.cuda.empty_cache()

    # 4. Initialize Chime-iOS-4L student (12.59M tied params) with QAT wrappers
    cfg = ChimeIOS4LConfig(
        hidden_size=384,
        num_hidden_layers=args.num_layers,
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=64,
        intermediate_size=1024,
        vocab_size=len(vocab),
        max_position_embeddings=args.seq_len,
    )
    cfg.validate()
    student = ChimeIOS4LForCausalLM(cfg).to(device)
    warm_start_sd_cpu: Optional[Dict[str, torch.Tensor]] = None
    anchor_model: Optional[ChimeIOS4LForCausalLM] = None
    if args.warm_start is not None:
        assert args.warm_start.is_file(), f"warm-start checkpoint not found: {args.warm_start}"
        warm_start_sd_cpu = load_file(str(args.warm_start))
        load_clean_state_dict(student, warm_start_sd_cpu)
        print(f"[warm-start] loaded clean weights from {args.warm_start}", flush=True)
        if args.anchor_kl_weight > 0.0:
            anchor_model = ChimeIOS4LForCausalLM(cfg).to(device)
            load_clean_state_dict(anchor_model, warm_start_sd_cpu)
            anchor_model.eval()
            for p in anchor_model.parameters():
                p.requires_grad_(False)
            print(f"[warm-start] frozen anchor model enabled (anchor_kl_weight={args.anchor_kl_weight})", flush=True)
    attach_qat_wrappers(student, bits=4, group_size=64)
    qat_start_step = int(args.steps * args.qat_start_frac)
    set_qat_enabled(student, qat_start_step <= 0)  # Phase 1: BF16 KD; Phase 2 (or warm-start): QAT4

    init_log_z = 11.5
    if args.warm_start is not None:
        for meta_name, key in (("config.json", "snlm_log_z"), ("training_summary.json", "log_z_mean")):
            mp = args.warm_start.parent / meta_name
            if mp.is_file():
                try:
                    val = json.loads(mp.read_text("utf-8")).get(key)
                    if val is not None:
                        init_log_z = float(val)
                        break
                except Exception:
                    pass
    snlm_c = nn.Parameter(torch.tensor(init_log_z, device=device, dtype=torch.float32))
    print(f"[snlm] initialized snlm_c={init_log_z:.4f}", flush=True)
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for n, p in student.named_parameters() if p.ndim >= 2], "lr": args.lr, "weight_decay": 0.01},
            {"params": [p for n, p in student.named_parameters() if p.ndim < 2], "lr": args.lr, "weight_decay": 0.0},
            {"params": [snlm_c], "lr": args.lr * 10.0, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )
    warmup = min(300, max(50, args.steps // 20))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / max(1, warmup)
        if s < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
    )

    @torch.no_grad()
    def eval_student() -> Tuple[float, float, float, float, int, int]:
        student.eval()
        total_nll = 0.0
        total_toks = 0
        hom_ok = 0
        hom_tot = 0
        all_logz = []
        for i in range(0, 512, 32):
            batch = val_blocks[i : i + 32].long().to(device)
            targets = batch[:, 1:].reshape(-1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z_s = student(batch)[:, :-1, :].reshape(-1, len(vocab)).float()
            all_logz.append(torch.logsumexp(z_s, dim=-1).cpu())
            total_nll += float(F.cross_entropy(z_s, targets, reduction="sum").item())
            total_toks += int(targets.numel())
            g_ids = group_ids_gpu[targets]
            g_msk = group_mask_gpu[targets]
            has_g = g_msk.any(dim=-1)
            if has_g.any():
                idx_h = has_g.nonzero(as_tuple=False).squeeze(-1)
                sub_logits = z_s[idx_h].gather(1, g_ids[idx_h]).masked_fill(~g_msk[idx_h], -1e9)
                hom_ok += int((sub_logits.argmax(dim=-1) == 0).sum().item())
                hom_tot += int(idx_h.numel())
        lz = torch.cat(all_logz)
        p_ok, p_tot = evaluate_homophone_probes(student, tok, device)
        student.train()
        return (
            total_nll / max(1, total_toks),
            100.0 * hom_ok / max(1, hom_tot),
            float(lz.mean().item()),
            float(lz.std().item()),
            p_ok,
            p_tot,
        )

    print(
        f"=== [Chime-iOS-4L-Q4 Online 14B KD] GPU={torch.cuda.get_device_name(0)} "
        f"params={sum(p.numel() for p in student.parameters()):,} steps={args.steps} "
        f"bs={args.batch_size}x{args.grad_accum} qat_start={qat_start_step} ===",
        flush=True,
    )

    best_val_nll = float("inf")
    best_metrics: Dict[str, object] = {}
    if args.warm_start is not None:
        base_nll, base_hom, base_zm, base_zs, base_p_ok, base_p_tot = eval_student()
        print(
            f"[BASELINE warm-start] val_nll={base_nll:.4f} val_hom={base_hom:.2f}% "
            f"probes={base_p_ok}/{base_p_tot} logZ={base_zm:.4f}±{base_zs:.4f}",
            flush=True,
        )
        best_val_nll = base_nll
        cfg.snlm_log_z = round(base_zm, 4)
        save_file(extract_clean_state_dict(student), str(args.out_dir / "model.safetensors"))
        (args.out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
        (args.out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
        best_metrics = {
            "step": 0,
            "phase": "QAT4" if qat_start_step <= 0 else "BF16",
            "val_nll": round(base_nll, 4),
            "val_hom_pct": round(base_hom, 2),
            "probes_passed": base_p_ok,
            "probes_total": base_p_tot,
            "log_z_mean": round(base_zm, 4),
            "log_z_std": round(base_zs, 4),
            "gpu": torch.cuda.get_device_name(0),
            "elapsed_secs": 0.0,
        }
    rng = torch.Generator(device="cpu").manual_seed(args.seed)

    student.train()
    for step in range(1, args.steps + 1):
        if step == qat_start_step and qat_start_step > 0:
            set_qat_enabled(student, True)
            print(f"[step {step}] enabled 4-bit group-64 STE QAT phase!", flush=True)

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        last_parts: Dict[str, float] = {}

        for _ in range(args.grad_accum):
            idx = torch.randint(0, n_train, (args.batch_size,), generator=rng)
            batch = train_blocks[idx].long().to(device, non_blocking=True)
            targets = batch[:, 1:]
            valid_tok = targets != tok.unk_id

            # Map compact student input IDs to Qwen3-14B native input IDs (safe clamp + mask)
            t_in = safe_new_to_old_gpu[batch]
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_out = teacher.model(input_ids=t_in, use_cache=False)
                t_hidden = t_out.last_hidden_state[:, :-1, :]
                t_logits = F.linear(t_hidden, teacher_lm_w)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_logits = student(batch)[:, :-1, :]

            loss, parts = compute_distill_loss(
                s_logits,
                t_logits,
                targets,
                valid_vocab_mask,
                valid_tok,
                group_ids_gpu,
                group_mask_gpu,
                group_weight_gpu,
                snlm_c,
                kl_temp=args.kl_temp,
                ce_weight=args.ce_weight,
                hom_weight=args.hom_weight,
                snlm_lambda=args.snlm_lambda,
            )
            if anchor_model is not None and args.anchor_kl_weight > 0.0:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    a_logits = anchor_model(batch)[:, :-1, :]
                vtok_a = valid_tok.reshape(-1)
                if vtok_a.any():
                    z_sa = s_logits.reshape(-1, len(vocab)).float()[vtok_a]
                    z_aa = a_logits.reshape(-1, len(vocab)).float()[vtok_a]
                    z_sa = z_sa.masked_fill(~valid_vocab_mask.unsqueeze(0), -1e4)
                    z_aa = z_aa.masked_fill(~valid_vocab_mask.unsqueeze(0), -1e4)
                    anchor_kl = F.kl_div(
                        F.log_softmax(z_sa, dim=-1),
                        F.softmax(z_aa, dim=-1),
                        reduction="batchmean",
                    )
                    loss = loss + args.anchor_kl_weight * anchor_kl
                    parts["akl"] = float(anchor_kl.detach().item())
            assert torch.isfinite(loss), f"NaN/Inf loss at step {step}: {parts}"
            (loss / args.grad_accum).backward()
            accum_loss += float(loss.detach().item()) / args.grad_accum
            last_parts = parts

        grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0).item())
        assert math.isfinite(grad_norm), f"non-finite grad_norm at step {step}"
        optimizer.step()
        scheduler.step()

        if step <= 20 or step % 100 == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"[step {step:5d}/{args.steps}] loss={accum_loss:.4f} "
                f"kl={last_parts['kl']:.4f} ce={last_parts['ce']:.4f} "
                f"hom={last_parts['hom']:.4f} snlm={last_parts['snlm']:.4f} "
                f"c={snlm_c.item():.3f} gnorm={grad_norm:.2f} "
                f"lr={scheduler.get_last_lr()[0]:.2e} elapsed={elapsed:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            val_nll, val_hom, zm, zs, p_ok, p_tot = eval_student()
            phase = "QAT4" if step >= qat_start_step else "BF16"
            print(
                f"[EVAL step {step} {phase}] val_nll={val_nll:.4f} val_hom={val_hom:.2f}% "
                f"probes={p_ok}/{p_tot} logZ={zm:.4f}±{zs:.4f}",
                flush=True,
            )
            # Prefer best QAT checkpoint once QAT has started, or best overall before QAT
            should_save = (step >= qat_start_step and (best_metrics.get("phase") != "QAT4" or val_nll < best_val_nll)) or (
                step < qat_start_step and val_nll < best_val_nll
            )
            if should_save:
                best_val_nll = val_nll
                cfg.snlm_log_z = round(zm, 4)
                clean_sd = extract_clean_state_dict(student)
                save_file(clean_sd, str(args.out_dir / "model.safetensors"))
                (args.out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
                (args.out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
                best_metrics = {
                    "step": step,
                    "phase": phase,
                    "val_nll": round(val_nll, 4),
                    "val_hom_pct": round(val_hom, 2),
                    "probes_passed": p_ok,
                    "probes_total": p_tot,
                    "log_z_mean": round(zm, 4),
                    "log_z_std": round(zs, 4),
                    "gpu": torch.cuda.get_device_name(0),
                    "elapsed_secs": round(time.perf_counter() - t0, 1),
                }
                (args.out_dir / "training_summary.json").write_text(
                    json.dumps(best_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                print(f"  -> saved best checkpoint ({phase}) val_nll={val_nll:.4f}", flush=True)

    # Also save final checkpoint (especially valuable for warm-start domain refinement where
    # spoken/bilingual probes & val_hom jump even if general-prose val_nll shifts by ~0.001)
    fin_nll, fin_hom, fin_zm, fin_zs, fin_p_ok, fin_p_tot = eval_student()
    cfg_fin = ChimeIOS4LConfig(**cfg.to_dict())
    cfg_fin.snlm_log_z = round(fin_zm, 4)
    save_file(extract_clean_state_dict(student), str(args.out_dir / "model_final.safetensors"))
    (args.out_dir / "final_summary.json").write_text(
        json.dumps(
            {
                "step": args.steps,
                "val_nll": round(fin_nll, 4),
                "val_hom_pct": round(fin_hom, 2),
                "probes_passed": fin_p_ok,
                "probes_total": fin_p_tot,
                "log_z_mean": round(fin_zm, 4),
                "log_z_std": round(fin_zs, 4),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        f"[FINAL] val_nll={fin_nll:.4f} val_hom={fin_hom:.2f}% probes={fin_p_ok}/{fin_p_tot} logZ={fin_zm:.4f}±{fin_zs:.4f}",
        flush=True,
    )

    # Strict reload round-trip verification before uploading
    verify_model = ChimeIOS4LForCausalLM(cfg).cpu()
    best_sd_cpu = load_file(str(args.out_dir / "model.safetensors"))
    load_clean_state_dict(verify_model, best_sd_cpu)
    print(f"[verify] clean reload OK! best={best_metrics}", flush=True)

    # Export same-basin 50/50 Model Soup with warm-start checkpoint
    if warm_start_sd_cpu is not None:
        soup_sd: Dict[str, torch.Tensor] = {}
        cos_vals: List[float] = []
        for k, v_best in best_sd_cpu.items():
            v_base = warm_start_sd_cpu[k].to(dtype=torch.float32)
            v_new = v_best.to(dtype=torch.float32)
            if v_new.ndim >= 2:
                c = float(F.cosine_similarity(v_base.reshape(-1), v_new.reshape(-1), dim=0).item())
                cos_vals.append(c)
            soup_sd[k] = (0.5 * v_base + 0.5 * v_new).to(dtype=v_best.dtype)
        mean_cos = sum(cos_vals) / max(1, len(cos_vals))
        save_file(soup_sd, str(args.out_dir / "model_soup50.safetensors"))
        soup_model = ChimeIOS4LForCausalLM(cfg).to(device)
        load_clean_state_dict(soup_model, soup_sd)
        soup_model.eval()
        p_ok_s, p_tot_s = evaluate_homophone_probes(soup_model, tok, device)
        print(
            f"[soup50] saved model_soup50.safetensors (mean_weight_cos={mean_cos:.4f}, probes={p_ok_s}/{p_tot_s})",
            flush=True,
        )
        del soup_model

    if not args.skip_hf_push:
        push_to_hf_hub(args.out_dir, args.hf_subdir)

    print(f"=== DONE Chime-iOS-4L-Q4 in {(time.perf_counter() - t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
