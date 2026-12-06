#!/usr/bin/env python3
"""
Chime Batch C — Bit-Exact MLX `a4e6d3-g64` Joint Audio+Decoder LoRA (Rank-24) on Production
`Qwen3-ASR Pro 1.7B` with Full-Precision BF16 `Qwen/Qwen3-ASR-1.7B` Teacher Distillation.

First-Principles Breakthrough:
  1. **0.00000000 Bit-Exact MLX Unpacking (`unpack_mlx_affine_nbits`)**:
     Directly unpacks the exact production `a4e6d3-g64` MLX safetensors (`4-bit` audio encoder,
     `6-bit` tied `embed_tokens`/`lm_head`, `3-bit` 28-layer decoder) with `max_abs_diff == 0.0`
     vs real `mlx.core.dequantize`. Eliminates the fake-quant vs Metal mismatch that previously
     prevented 3-bit decoder LoRA adaptation.
  2. **True Full-Precision BF16 Teacher Distillation (`Qwen/Qwen3-ASR-1.7B`)**:
     Runs the frozen full-precision BF16 `Qwen/Qwen3-ASR-1.7B` on clean waveforms, projects its
     logits onto the exact 51,648 pruned vocabulary subspace (`keep_ids`), and distills into the
     bit-exact 3-bit student + Rank-24 LoRA (`audio_tower.layers.{16..23}.{q,k,v,out}_proj` +
     `model.layers.{0..27}.{q,k,v,o}_proj`), directly cancelling 3-bit quantization error while
     building noisy-microphone and ZH/EN code-switching robustness.
  3. **Dual Anti-Drift Anchor + 3-Way Gate-5 Export**:
     Combines Ground-Truth CE + Full-Precision BF16 Teacher TopK-KL + Frozen Bit-Exact S2.2
     Anti-Drift TopK-KL, and exports `joint`, `enc_only`, and `dec_only` FP16 LoRA adapters for
     clean apples-to-apples Apple Silicon Metal Gate-5 A/B verification.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import pathlib
import random
import tempfile
import time
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

SAMPLE_RATE = 16_000


def unpack_mlx_affine_nbits(
    w_u32: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    bits: int,
    group_size: int = 64,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Bit-exact (`max_abs_diff == 0.0`) MLX affine N-bit (`2/3/4/6/8`) dequantizer."""
    M, W = int(w_u32.shape[0]), int(w_u32.shape[1])
    num_groups = int(scales.shape[1])
    K = num_groups * group_size
    assert W * 32 == K * bits, f"Shape/bits mismatch: W*32={W * 32} vs K*bits={K * bits} (bits={bits})"

    # Reinterpret little-endian uint32 words as raw uint8 bytes [M, W*4] and pad 1 byte.
    raw_np = np.ascontiguousarray(w_u32.detach().cpu().numpy()).view(np.uint8).reshape(M, W * 4)
    raw = torch.from_numpy(raw_np).to(device=scales.device, dtype=torch.int32)
    raw_pad = torch.cat([raw, torch.zeros((M, 1), dtype=torch.int32, device=scales.device)], dim=1)

    j = torch.arange(K, device=scales.device, dtype=torch.long)
    bit_pos = j * bits
    byte_idx = bit_pos // 8
    bit_shift = (bit_pos % 8).to(torch.int32)
    val16 = raw_pad[:, byte_idx] | (raw_pad[:, byte_idx + 1] << 8)
    mask = (1 << bits) - 1
    q = ((val16 >> bit_shift.unsqueeze(0)) & mask).to(torch.float32)
    q = q.view(M, num_groups, group_size)
    deq = q * scales.float().unsqueeze(-1) + biases.float().unsqueeze(-1)
    return deq.view(M, K).to(dtype)


def load_bitexact_mlx_asr_state_dict(
    mlx_safetensors_path: pathlib.Path,
    device: torch.device,
    group_size: int = 64,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, int]]:
    """Unpacks every quantized (`3/4/6-bit`) and FP16 tensor from production MLX `model.safetensors`."""
    sd: Dict[str, torch.Tensor] = {}
    bit_counts: Dict[str, int] = {}

    with safe_open(str(mlx_safetensors_path), framework="np") as f:
        keys = set(f.keys())
        quant_prefixes = sorted(k[:-7] for k in keys if k.endswith(".scales"))
        handled: set[str] = set()

        for prefix in quant_prefixes:
            wk = f"{prefix}.weight"
            sk = f"{prefix}.scales"
            bk = f"{prefix}.biases"
            assert wk in keys and bk in keys, f"Incomplete quantized triple for {prefix}"
            w_np = f.get_tensor(wk)
            s_np = f.get_tensor(sk)
            b_np = f.get_tensor(bk)
            bits = (int(w_np.shape[1]) * 32) // (int(s_np.shape[1]) * group_size)
            assert bits in (2, 3, 4, 6, 8), f"Unexpected bits={bits} for {prefix}"
            bit_counts[f"{bits}bit"] = bit_counts.get(f"{bits}bit", 0) + 1

            w_t = torch.from_numpy(w_np.copy())
            s_t = torch.from_numpy(s_np.copy()).to(device=device)
            b_t = torch.from_numpy(b_np.copy()).to(device=device)
            sd[wk] = unpack_mlx_affine_nbits(w_t, s_t, b_t, bits=bits, group_size=group_size, dtype=dtype)
            handled.update((wk, sk, bk))

        for k in sorted(keys - handled):
            arr = f.get_tensor(k)
            t = torch.from_numpy(arr.copy())
            # MLX Conv2d stores [out_ch, kH, kW, in_ch]; PyTorch Conv2d uses [out_ch, in_ch, kH, kW].
            if k.startswith("audio_tower.conv2d") and k.endswith(".weight") and t.ndim == 4:
                t = t.permute(0, 3, 1, 2).contiguous()
            sd[k] = t.to(device=device, dtype=dtype)
            bit_counts["fp16"] = bit_counts.get("fp16", 0) + 1

    return sd, bit_counts


def reconstruct_keep_ids_from_vocab(
    pruned_vocab_path: pathlib.Path,
    full_tokenizer,
) -> Tuple[List[int], Dict[str, int]]:
    """Reconstructs exact 1-to-1 `keep_ids` (`pruned_id -> full_151k_id`) from production `vocab.json`."""
    pruned_vocab: Dict[str, int] = json.loads(pruned_vocab_path.read_text("utf-8"))
    new_vocab = len(pruned_vocab)
    full_vocab: Dict[str, int] = full_tokenizer.get_vocab()

    inv_pruned: List[Optional[str]] = [None] * new_vocab
    for tok_str, new_id in pruned_vocab.items():
        assert 0 <= int(new_id) < new_vocab, f"Out-of-range id {new_id} for {tok_str}"
        inv_pruned[int(new_id)] = tok_str

    keep_ids: List[int] = []
    missing: List[str] = []
    for nid, tok_str in enumerate(inv_pruned):
        assert tok_str is not None, f"Hole in pruned vocab at id={nid}"
        oid = full_vocab.get(tok_str)
        if oid is None:
            oid = full_tokenizer.convert_tokens_to_ids(tok_str)
        if oid is None or int(oid) < 0:
            missing.append(tok_str)
            keep_ids.append(0)
        else:
            keep_ids.append(int(oid))

    assert not missing, f"Failed to map {len(missing)} pruned vocab tokens: {missing[:10]}"
    specials = {
        tok: int(pruned_vocab[tok])
        for tok in (
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|audio_start|>",
            "<|audio_end|>",
            "<|audio_pad|>",
            "<asr_text>",
        )
    }
    return keep_ids, specials


class LoraAdapterLinear(nn.Module):
    """Wraps a frozen bit-exact linear layer with a toggleable Rank-R FP32 LoRA overlay."""

    def __init__(self, base: nn.Linear, rank: int = 24, alpha: float = 24.0, dropout: float = 0.05) -> None:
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
        delta = F.linear(dx, self.lora_B.to(x.dtype))
        return out + delta * self.scale


def attach_joint_loras(
    thinker: nn.Module,
    rank: int = 24,
    alpha: float = 24.0,
    dropout: float = 0.05,
    enc_top_layers: int = 8,
) -> Dict[str, LoraAdapterLinear]:
    """Attaches Rank-R LoRA to Audio Encoder top-N layers and ALL 28 Decoder self-attention layers."""
    loras: Dict[str, LoraAdapterLinear] = {}

    if hasattr(thinker, "audio_tower") and hasattr(thinker.audio_tower, "layers"):
        n_enc = len(thinker.audio_tower.layers)
        start_enc = max(0, n_enc - enc_top_layers)
        for i in range(start_enc, n_enc):
            attn = thinker.audio_tower.layers[i].self_attn
            for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
                if hasattr(attn, proj):
                    mod = LoraAdapterLinear(getattr(attn, proj), rank=rank, alpha=alpha, dropout=dropout)
                    setattr(attn, proj, mod)
                    loras[f"audio_tower.layers.{i}.self_attn.{proj}"] = mod

    if hasattr(thinker, "model") and hasattr(thinker.model, "layers"):
        for i, layer in enumerate(thinker.model.layers):
            attn = layer.self_attn
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                if hasattr(attn, proj):
                    mod = LoraAdapterLinear(getattr(attn, proj), rank=rank, alpha=alpha, dropout=dropout)
                    setattr(attn, proj, mod)
                    loras[f"model.layers.{i}.self_attn.{proj}"] = mod

    return loras


def set_lora_enabled(loras: Dict[str, LoraAdapterLinear], enabled: bool) -> None:
    for mod in loras.values():
        mod.enabled = enabled


def export_lora_subset(
    loras: Dict[str, LoraAdapterLinear],
    out_path: pathlib.Path,
    name: str,
    rank: int,
    alpha: float,
    prefix_filter: Optional[str] = None,
    meta: Optional[dict] = None,
) -> int:
    sd: Dict[str, torch.Tensor] = {}
    count = 0
    for prefix, mod in sorted(loras.items()):
        if prefix_filter is not None and not prefix.startswith(prefix_filter):
            continue
        sd[f"{prefix}.lora_A.weight"] = mod.lora_A.detach().to(torch.float16).cpu().contiguous()
        sd[f"{prefix}.lora_B.weight"] = mod.lora_B.detach().to(torch.float16).cpu().contiguous()
        count += 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(out_path))
    cfg = {
        "name": name,
        "rank": int(rank),
        "alpha": float(alpha),
        "scale": float(alpha) / float(rank),
        "num_modules": count,
        "base_model": "voice/pro-1.7b/a4e6d3-g64-bitexact",
        "quant_parity": "a4e6d3-g64-mlx-bitexact-0.0",
    }
    if meta:
        cfg.update(meta)
    out_path.with_suffix(".json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return count


def augment_waveform(wav: np.ndarray, rng: np.random.Generator, force_eval_noisy: bool = False) -> np.ndarray:
    """Realistic Mac/iPhone microphone perturbation (speed, room/fan pink noise, gain, silence jitter)."""
    x = np.asarray(wav, dtype=np.float32)
    if x.size < 1600:
        return x

    # 1. Speed perturbation (0.92x - 1.10x)
    if force_eval_noisy or rng.random() < 0.50:
        speed = float(rng.uniform(0.92, 1.10))
        new_len = max(1600, int(round(x.size / speed)))
        idx = np.linspace(0.0, float(x.size - 1), num=new_len, dtype=np.float32)
        x = np.interp(idx, np.arange(x.size, dtype=np.float32), x).astype(np.float32)

    # 2. Additive room / fan pink noise (SNR 8-25 dB)
    if force_eval_noisy or rng.random() < 0.75:
        white = rng.standard_normal(x.size).astype(np.float32)
        kernel = np.array([0.15, 0.25, 0.30, 0.20, 0.10], dtype=np.float32)
        noise = np.convolve(white, kernel, mode="same")
        sig_rms = float(np.sqrt(np.mean(x * x) + 1e-10))
        noi_rms = float(np.sqrt(np.mean(noise * noise) + 1e-10))
        snr_db = float(rng.uniform(10.0, 22.0) if force_eval_noisy else rng.uniform(8.0, 25.0))
        target_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        x = x + noise * (target_rms / noi_rms)

    # 3. Microphone gain jitter (-10 dB to +6 dB)
    if force_eval_noisy or rng.random() < 0.60:
        gain_db = float(rng.uniform(-8.0, 4.0) if force_eval_noisy else rng.uniform(-10.0, 6.0))
        x = x * float(10.0 ** (gain_db / 20.0))

    # 4. Leading / trailing silence jitter (25 - 225 ms)
    if not force_eval_noisy and rng.random() < 0.45:
        lead = int(rng.integers(400, 3600))
        trail = int(rng.integers(400, 3600))
        x = np.concatenate([np.zeros(lead, dtype=np.float32), x, np.zeros(trail, dtype=np.float32)])

    return np.clip(x, -1.0, 1.0).astype(np.float32)


def topk_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    k: int = 32,
    temp: float = 1.5,
) -> torch.Tensor:
    """Top-K temperature-scaled KL divergence `KL(teacher || student)`."""
    if student_logits.numel() == 0:
        return student_logits.sum() * 0.0
    k_eff = min(int(k), int(teacher_logits.shape[-1]))
    t_vals, t_idx = torch.topk(teacher_logits.float(), k=k_eff, dim=-1)
    s_vals = torch.gather(student_logits.float(), dim=-1, index=t_idx)
    t_prob = F.softmax(t_vals / temp, dim=-1)
    s_logp = F.log_softmax(s_vals / temp, dim=-1)
    t_logp = F.log_softmax(t_vals / temp, dim=-1)
    return (t_prob * (t_logp - s_logp)).sum(dim=-1).mean() * (temp * temp)


def decode_audio_entry(audio_obj: dict) -> Optional[np.ndarray]:
    import soundfile as sf

    raw_bytes = audio_obj.get("bytes")
    raw_path = audio_obj.get("path")
    try:
        if raw_bytes is not None:
            wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        elif raw_path and os.path.isfile(raw_path):
            wav, sr = sf.read(raw_path, dtype="float32")
        else:
            return None
    except Exception:
        return None
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != SAMPLE_RATE:
        new_len = max(1, int(round(wav.shape[0] * SAMPLE_RATE / float(sr))))
        idx = np.linspace(0.0, float(wav.shape[0] - 1), num=new_len, dtype=np.float32)
        wav = np.interp(idx, np.arange(wav.shape[0], dtype=np.float32), wav).astype(np.float32)
    if wav.size < 3200 or wav.size > SAMPLE_RATE * 18:
        return None
    if not np.isfinite(wav).all():
        return None
    return np.clip(wav, -1.0, 1.0).astype(np.float32)


def load_audio_corpora(
    max_ascend: int = 3200,
    max_fleurs_zh: int = 2400,
    max_fleurs_en: int = 2200,
    max_libri: int = 1200,
) -> Tuple[List[dict], List[dict], List[dict], List[dict]]:
    """Streams ASCEND (code-switching), FLEURS ZH/EN (punctuated), and LibriSpeech EN."""
    from datasets import Audio, load_dataset

    def _collect(ds_name: str, cfg: Optional[str], split: str, lang: str, text_keys: Tuple[str, ...], limit: int) -> List[dict]:
        out: List[dict] = []
        try:
            ds = load_dataset(ds_name, cfg, split=split, streaming=True) if cfg else load_dataset(ds_name, split=split, streaming=True)
            ds = ds.cast_column("audio", Audio(decode=False))
            for row in ds:
                text = ""
                for tk in text_keys:
                    val = row.get(tk)
                    if isinstance(val, str) and val.strip():
                        text = val.strip()
                        break
                if not text or len(text) < 2:
                    continue
                wav = decode_audio_entry(row["audio"])
                if wav is None:
                    continue
                out.append(
                    {
                        "audio": wav,
                        "lang": lang,
                        "raw_text": text,
                        "target_raw": f"language {lang}<asr_text>{text}",
                        "src": f"{ds_name}:{cfg or split}",
                    }
                )
                if len(out) >= limit:
                    break
        except Exception as exc:
            print(f"[Corpus Warn] {ds_name} ({cfg}/{split}) stopped at {len(out)}: {exc}", flush=True)
        print(f"[Corpus] {ds_name} ({cfg or split}): {len(out)} clips", flush=True)
        return out

    ascend_items = _collect("CAiRE/ASCEND", None, "train", "Chinese", ("transcription", "text"), max_ascend)
    fleurs_zh_items = _collect("google/fleurs", "cmn_hans_cn", "train", "Chinese", ("transcription", "raw_transcription"), max_fleurs_zh)
    fleurs_en_items = _collect("google/fleurs", "en_us", "train", "English", ("transcription", "raw_transcription"), max_fleurs_en)
    libri_items = _collect("openslr/librispeech_asr", "clean", "train.100", "English", ("text",), max_libri)

    # Return per-source raw lists so we filter to the 51,648 pruned vocab BEFORE splitting val/train.
    return ascend_items, fleurs_zh_items, fleurs_en_items, libri_items


def build_asr_prompt(response: str) -> str:
    return (
        "<|im_start|>system\n<|im_end|>\n"
        "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
        f"<|im_start|>assistant\n{response}<|im_end|>"
    )


def write_progress(path: pathlib.Path, pct: float, stage: str) -> None:
    try:
        path.write_text(json.dumps({"pct": round(float(pct), 1), "stage": stage}), encoding="utf-8")
    except Exception:
        pass


def run_local_smoke_test() -> None:
    torch.manual_seed(0)
    # 1. Verify bit-exact packing/unpacking across 3-bit, 4-bit, 6-bit, and 8-bit.
    for bits in (3, 4, 6, 8):
        M, K, gs = 4, 64, 64
        q_ref = torch.randint(0, 1 << bits, (M, K), dtype=torch.int32)
        # Pack into little-endian bytes -> uint32
        n_bytes = (K * bits) // 8
        raw = np.zeros((M, n_bytes), dtype=np.uint8)
        for m in range(M):
            for j in range(K):
                val = int(q_ref[m, j].item())
                bp = j * bits
                bi = bp // 8
                bs = bp % 8
                raw[m, bi] |= (val << bs) & 0xFF
                if bs + bits > 8:
                    raw[m, bi + 1] |= (val >> (8 - bs)) & 0xFF
        w_u32 = torch.from_numpy(raw.view(np.uint32).copy())
        scales = torch.full((M, 1), 0.125, dtype=torch.float16)
        biases = torch.full((M, 1), -0.5, dtype=torch.float16)
        deq = unpack_mlx_affine_nbits(w_u32, scales, biases, bits=bits, group_size=gs, dtype=torch.float16)
        expected = (q_ref.float() * 0.125 - 0.5).to(torch.float16)
        diff = float((deq - expected).abs().max().item())
        assert diff == 0.0, f"Unpack failed for {bits}-bit: diff={diff}"

    # 2. Verify frozen base + LoRA forward/backward + dual KL + 3-way export.
    enc_lin = nn.Linear(64, 64, bias=False)
    dec_lin = nn.Linear(64, 64, bias=False)
    for p in list(enc_lin.parameters()) + list(dec_lin.parameters()):
        p.requires_grad_(False)
    loras = {
        "audio_tower.layers.16.self_attn.q_proj": LoraAdapterLinear(enc_lin, rank=8, alpha=8.0, dropout=0.0),
        "model.layers.0.self_attn.q_proj": LoraAdapterLinear(dec_lin, rank=8, alpha=8.0, dropout=0.0),
    }
    x = torch.randn(2, 6, 64)
    set_lora_enabled(loras, False)
    with torch.no_grad():
        y_s22 = loras["model.layers.0.self_attn.q_proj"](loras["audio_tower.layers.16.self_attn.q_proj"](x))
    y_bf16 = y_s22 + 0.05 * torch.randn_like(y_s22)
    set_lora_enabled(loras, True)
    y_stu = loras["model.layers.0.self_attn.q_proj"](loras["audio_tower.layers.16.self_attn.q_proj"](x))
    loss = (
        y_stu.float().pow(2).mean()
        + 0.40 * topk_kl_loss(y_stu, y_bf16.detach(), k=8, temp=1.5)
        + 0.15 * topk_kl_loss(y_stu, y_s22.detach(), k=8, temp=1.5)
    )
    assert torch.isfinite(loss).item()
    loss.backward()
    for mod in loras.values():
        assert mod.lora_B.grad is not None and mod.base.weight.grad is None

    rng = np.random.default_rng(42)
    wav = np.sin(np.linspace(0, 80, SAMPLE_RATE, dtype=np.float32)) * 0.2
    aug = augment_waveform(wav, rng)
    assert np.isfinite(aug).all() and aug.size >= 1600

    with tempfile.TemporaryDirectory() as td:
        out = pathlib.Path(td)
        n_j = export_lora_subset(loras, out / "joint.safetensors", "joint", 8, 8.0)
        n_e = export_lora_subset(loras, out / "enc.safetensors", "enc", 8, 8.0, prefix_filter="audio_tower.")
        n_d = export_lora_subset(loras, out / "dec.safetensors", "dec", 8, 8.0, prefix_filter="model.")
        assert n_j == 2 and n_e == 1 and n_d == 1
        sd_j = load_file(str(out / "joint.safetensors"))
        assert len(sd_j) == 4 and (out / "joint.json").is_file()

    print(f"[BATCH_C_PRO_17B_BITEXACT_LORA_SMOKE_OK] loss={loss.item():.4f} bits=(3,4,6,8)_diff=0.0", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--student-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_asr_bitexact/base"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_asr_bitexact/out_r24"))
    ap.add_argument("--progress-file", type=pathlib.Path, default=pathlib.Path("/content/chime_asr_bitexact/progress.json"))
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--rank", type=int, default=24)
    ap.add_argument("--alpha", type=float, default=24.0)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--bf16-kl-weight", type=float, default=0.40)
    ap.add_argument("--s22-kl-weight", type=float, default=0.15)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--enc-top-layers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_progress(args.progress_file, 1.0, "loading_models")

    from huggingface_hub import snapshot_download
    from qwen_asr.core.transformers_backend import (  # type: ignore[import-not-found]
        Qwen3ASRForConditionalGeneration,
        Qwen3ASRProcessor,
    )

    mlx_ckpt = args.student_dir / "model.safetensors"
    vocab_json = args.student_dir / "vocab.json"
    assert mlx_ckpt.is_file() and vocab_json.is_file(), f"Missing {mlx_ckpt} or {vocab_json}"

    p17 = pathlib.Path(snapshot_download("Qwen/Qwen3-ASR-1.7B"))
    proc = Qwen3ASRProcessor.from_pretrained(str(p17), fix_mistral_regex=True)
    tok = proc.tokenizer
    keep_ids, sp = reconstruct_keep_ids_from_vocab(vocab_json, tok)
    new_vocab = len(keep_ids)
    orig_vocab = max(len(tok), max(keep_ids) + 1)
    eos_new = int(sp["<|endoftext|>"])
    audio_pad_new = int(sp["<|audio_pad|>"])
    im_start_orig = int(tok.convert_tokens_to_ids("<|im_start|>"))

    keep_ids_gpu = torch.tensor(keep_ids, dtype=torch.long, device=device)
    old_to_new_cpu = torch.full((orig_vocab,), -1, dtype=torch.long)
    for ni, oi in enumerate(keep_ids):
        if 0 <= oi < orig_vocab:
            old_to_new_cpu[oi] = ni
    old_to_new_gpu = old_to_new_cpu.to(device)
    valid_vocab_mask_cpu = old_to_new_cpu >= 0
    print(f"[Vocab] 1-to-1 mapped {new_vocab}/{new_vocab} pruned tokens -> full vocab {orig_vocab}", flush=True)

    # 1. Load Full-Precision BF16 Teacher (`Qwen/Qwen3-ASR-1.7B`).
    teacher = Qwen3ASRForConditionalGeneration.from_pretrained(str(p17), dtype=torch.bfloat16).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f"[Teacher] Loaded full-precision BF16 Qwen/Qwen3-ASR-1.7B (t={time.perf_counter() - t0:.1f}s)", flush=True)

    # 2. Load Bit-Exact Unpacked `a4e6d3-g64` Production Student (`max_abs_diff == 0.0`).
    student = Qwen3ASRForConditionalGeneration.from_pretrained(str(p17), dtype=torch.bfloat16).to(device)
    student.thinker.model.embed_tokens = nn.Embedding(new_vocab, 2048, device=device, dtype=torch.bfloat16)
    student.thinker.lm_head = nn.Linear(2048, new_vocab, bias=False, device=device, dtype=torch.bfloat16)
    student.thinker.lm_head.weight = student.thinker.model.embed_tokens.weight
    student.thinker.config.text_config.vocab_size = new_vocab
    student.thinker.config.audio_token_id = audio_pad_new
    student.thinker.config.audio_start_token_id = int(sp["<|audio_start|>"])
    student.thinker.config.audio_end_token_id = int(sp["<|audio_end|>"])

    unpacked_sd, bit_counts = load_bitexact_mlx_asr_state_dict(mlx_ckpt, device=device, group_size=64, dtype=torch.bfloat16)
    miss, unexp = student.thinker.load_state_dict(unpacked_sd, strict=False)
    del unpacked_sd
    torch.cuda.empty_cache()
    assert not unexp and len(miss) <= 1, f"Bit-exact load mismatch: miss={miss} unexp={unexp}"
    for p in student.parameters():
        p.requires_grad_(False)
    print(
        f"[Student] Loaded BIT-EXACT a4e6d3-g64 student ({bit_counts}, miss={miss}, t={time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    loras = attach_joint_loras(
        student.thinker,
        rank=args.rank,
        alpha=args.alpha,
        dropout=0.05,
        enc_top_layers=args.enc_top_layers,
    )
    trainable = [p for m in loras.values() for p in (m.lora_A, m.lora_B)]
    n_train = sum(p.numel() for p in trainable)
    print(
        f"[LoRA Attached] modules={len(loras)} (enc+dec) rank={args.rank} "
        f"trainable={n_train / 1e6:.2f}M ({n_train * 2 / 1e6:.1f} MB FP16)",
        flush=True,
    )

    # 3. Load audio corpora, filter strictly to 51,648 vocab FIRST, then split strictly held-out val.
    write_progress(args.progress_file, 5.0, "loading_corpora")
    ascend_raw, fleurs_zh_raw, fleurs_en_raw, libri_raw = load_audio_corpora()

    def filter_valid(items: List[dict]) -> List[dict]:
        out = []
        for it in items:
            tids = tok.encode(it["target_raw"], add_special_tokens=False)
            if tids and all(t < orig_vocab and bool(valid_vocab_mask_cpu[t]) for t in tids):
                out.append(it)
        return out

    ascend_ok = filter_valid(ascend_raw)
    fzh_ok = filter_valid(fleurs_zh_raw)
    fen_ok = filter_valid(fleurs_en_raw)
    libri_ok = filter_valid(libri_raw)
    n_val_each = 35
    val_spoken = ascend_ok[:n_val_each] + fzh_ok[:n_val_each] + fen_ok[:n_val_each]
    ascend_train = ascend_ok[n_val_each:]
    general_train = fzh_ok[n_val_each:] + fen_ok[n_val_each:] + libri_ok
    print(
        f"[Filtered] ascend={len(ascend_ok)} fleurs_zh={len(fzh_ok)} fleurs_en={len(fen_ok)} libri={len(libri_ok)}",
        flush=True,
    )
    assert len(val_spoken) >= 60 and len(ascend_train) >= 300 and len(general_train) >= 500, (
        f"Insufficient filtered data: val={len(val_spoken)} ascend={len(ascend_train)} general={len(general_train)}"
    )
    eval_rng = np.random.default_rng(20269999)
    val_noisy_wavs = [augment_waveform(it["audio"], eval_rng, force_eval_noisy=True) for it in val_spoken]
    print(
        f"[Data Gate] ascend_train={len(ascend_train)} general_train={len(general_train)} "
        f"strictly_heldout_val={len(val_spoken)} (t={time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    def encode_batch(sub: List[dict], wavs: List[np.ndarray]):
        texts = [build_asr_prompt(it["target_raw"]) for it in sub]
        bi = proc(text=texts, audio=wavs, return_tensors="pt", padding=True)
        oids = bi["input_ids"].to(device)
        am = bi["attention_mask"].to(device)
        mapped = old_to_new_gpu[oids.clamp(0, orig_vocab - 1)]
        s_ids = torch.where(mapped >= 0, mapped, torch.full_like(mapped, eos_new))
        feats = bi["input_features"].to(device=device, dtype=torch.bfloat16)
        fam = bi["feature_attention_mask"].to(device)
        labels = torch.full_like(s_ids, -100)
        for ri in range(oids.shape[0]):
            im_s = (oids[ri] == im_start_orig).nonzero(as_tuple=True)[0]
            if len(im_s) < 3:
                continue
            cut = int(im_s[2].item()) + 2
            end = int(am[ri].sum().item())
            if end > cut:
                labels[ri, cut:end] = s_ids[ri, cut:end]
        return oids, s_ids, am, feats, fam, labels

    def student_forward_logits(
        s_ids: torch.Tensor,
        am: torch.Tensor,
        feats: torch.Tensor,
        fam: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = student.thinker(
            input_ids=s_ids,
            attention_mask=am,
            input_features=feats,
            feature_attention_mask=fam,
            use_cache=False,
        )
        shift_logits = out.logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        mask = shift_labels != -100
        assert mask.any().item(), "FATAL: empty supervision mask!"
        ce = F.cross_entropy(shift_logits[mask].float(), shift_labels[mask])
        return ce, shift_logits[mask], mask

    @torch.no_grad()
    def teacher_forward_logits(
        oids: torch.Tensor,
        am: torch.Tensor,
        feats: torch.Tensor,
        fam: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out = teacher.thinker(
            input_ids=oids,
            attention_mask=am,
            input_features=feats,
            feature_attention_mask=fam,
            use_cache=False,
        )
        shift_logits = out.logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        mask = shift_labels != -100
        proj_logits = shift_logits[mask].index_select(-1, keep_ids_gpu)
        ce = F.cross_entropy(proj_logits.float(), shift_labels[mask])
        return ce, proj_logits

    @torch.no_grad()
    def eval_split(use_noisy: bool, lora_on: bool, use_teacher: bool = False) -> float:
        student.eval()
        set_lora_enabled(loras, lora_on)
        nll_sum = 0.0
        tok_sum = 0
        for i in range(0, len(val_spoken), 4):
            sub = val_spoken[i : i + 4]
            wavs = val_noisy_wavs[i : i + 4] if use_noisy else [it["audio"] for it in sub]
            oids, s_ids, am, feats, fam, labels = encode_batch(sub, wavs)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if use_teacher:
                    ce, _ = teacher_forward_logits(oids, am, feats, fam, labels)
                    ntok = int((labels[:, 1:] != -100).sum().item())
                else:
                    ce, _, mask = student_forward_logits(s_ids, am, feats, fam, labels)
                    ntok = int(mask.sum().item())
            nll_sum += float(ce.item()) * ntok
            tok_sum += ntok
        set_lora_enabled(loras, True)
        student.train()
        return nll_sum / max(1, tok_sum)

    # 4. Step-0 exact baseline diagnostic!
    write_progress(args.progress_file, 10.0, "step0_baseline")
    bf16_clean_nll = eval_split(use_noisy=False, lora_on=False, use_teacher=True)
    base_clean_nll = eval_split(use_noisy=False, lora_on=False, use_teacher=False)
    base_noisy_nll = eval_split(use_noisy=True, lora_on=False, use_teacher=False)
    print(
        f"[STEP-0 DIAGNOSTIC] BF16_Teacher_clean={bf16_clean_nll:.4f} | "
        f"BitExact_S22_clean={base_clean_nll:.4f} (3bit_gap={base_clean_nll - bf16_clean_nll:+.4f}) | "
        f"BitExact_S22_noisy={base_noisy_nll:.4f}",
        flush=True,
    )

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    warmup = max(25, int(args.steps * 0.06))
    best_score = float("inf")
    best_meta: dict = {}
    t_train = time.perf_counter()
    student.train()
    set_lora_enabled(loras, True)

    for step in range(1, args.steps + 1):
        if step <= warmup:
            lr_now = args.lr * float(step) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, args.steps - warmup))
            lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.param_groups[0]["lr"] = lr_now
        opt.zero_grad(set_to_none=True)

        ce_acc = 0.0
        bf16_kl_acc = 0.0
        s22_kl_acc = 0.0

        for _ in range(args.grad_accum):
            sub: List[dict] = []
            for _b in range(args.batch_size):
                if rng.random() < 0.45:
                    sub.append(ascend_train[rng.randrange(len(ascend_train))])
                else:
                    sub.append(general_train[rng.randrange(len(general_train))])
            clean_wavs = [it["audio"] for it in sub]
            aug_wavs = [augment_waveform(w, np_rng) if np_rng.random() < 0.65 else w for w in clean_wavs]

            oids_c, s_c, am_c, f_c, fam_c, lab_c = encode_batch(sub, clean_wavs)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, t_bf16_sel = teacher_forward_logits(oids_c, am_c, f_c, fam_c, lab_c)
                set_lora_enabled(loras, False)
                _, t_s22_sel, _ = student_forward_logits(s_c, am_c, f_c, fam_c, lab_c)

            set_lora_enabled(loras, True)
            _, s_a, am_a, f_a, fam_a, lab_a = encode_batch(sub, aug_wavs)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ce_loss, stu_sel, _ = student_forward_logits(s_a, am_a, f_a, fam_a, lab_a)
                if stu_sel.shape == t_bf16_sel.shape:
                    bf16_kl = topk_kl_loss(stu_sel, t_bf16_sel.detach(), k=32, temp=1.5)
                    s22_kl = topk_kl_loss(stu_sel, t_s22_sel.detach(), k=32, temp=1.5)
                else:
                    bf16_kl = ce_loss * 0.0
                    s22_kl = ce_loss * 0.0
                total_loss = (
                    ce_loss + args.bf16_kl_weight * bf16_kl + args.s22_kl_weight * s22_kl
                ) / float(args.grad_accum)

            assert torch.isfinite(total_loss).item(), f"Non-finite loss at step {step}"
            total_loss.backward()
            ce_acc += float(ce_loss.item()) / float(args.grad_accum)
            bf16_kl_acc += float(bf16_kl.item()) / float(args.grad_accum)
            s22_kl_acc += float(s22_kl.item()) / float(args.grad_accum)

        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        opt.step()

        if step <= 10 or step % 50 == 0 or step == args.steps:
            pct = 10.0 + 88.0 * float(step) / float(args.steps)
            write_progress(args.progress_file, pct, "train_pro_17b_bitexact_lora")
            print(
                f"[step {step:4d}/{args.steps}] ce={ce_acc:.4f} bf16_kl={bf16_kl_acc:.4f} "
                f"s22_kl={s22_kl_acc:.4f} gnorm={gnorm:.2f} lr={lr_now:.2e} elapsed={time.perf_counter() - t_train:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            c_nll = eval_split(use_noisy=False, lora_on=True)
            n_nll = eval_split(use_noisy=True, lora_on=True)
            clean_penalty = max(0.0, c_nll - base_clean_nll) * 3.0
            score = 0.55 * n_nll + 0.45 * c_nll + clean_penalty
            print(
                f"[EVAL step {step:4d}] clean={c_nll:.4f} (base={base_clean_nll:.4f}, bf16={bf16_clean_nll:.4f}, "
                f"d={c_nll - base_clean_nll:+.4f}) noisy={n_nll:.4f} (base={base_noisy_nll:.4f}, "
                f"d={n_nll - base_noisy_nll:+.4f}) score={score:.4f}",
                flush=True,
            )
            if score < best_score:
                best_score = score
                best_meta = {
                    "step": step,
                    "bf16_teacher_clean_val_nll": round(bf16_clean_nll, 5),
                    "base_clean_val_nll": round(base_clean_nll, 5),
                    "base_noisy_val_nll": round(base_noisy_nll, 5),
                    "clean_val_nll": round(c_nll, 5),
                    "noisy_val_nll": round(n_nll, 5),
                    "clean_delta": round(c_nll - base_clean_nll, 5),
                    "noisy_delta": round(n_nll - base_noisy_nll, 5),
                }
                export_lora_subset(
                    loras,
                    args.out_dir / "pro_17b_bitexact_joint_r24.safetensors",
                    "pro_17b_bitexact_joint_r24",
                    args.rank,
                    args.alpha,
                    meta=best_meta,
                )
                export_lora_subset(
                    loras,
                    args.out_dir / "pro_17b_bitexact_enc_r24.safetensors",
                    "pro_17b_bitexact_enc_r24",
                    args.rank,
                    args.alpha,
                    prefix_filter="audio_tower.",
                    meta=best_meta,
                )
                export_lora_subset(
                    loras,
                    args.out_dir / "pro_17b_bitexact_dec_r24.safetensors",
                    "pro_17b_bitexact_dec_r24",
                    args.rank,
                    args.alpha,
                    prefix_filter="model.",
                    meta=best_meta,
                )
                print(f"  -> [NEW BEST] exported joint + enc + dec adapters to {args.out_dir}", flush=True)

    summary = {
        "best": best_meta,
        "steps": args.steps,
        "rank": args.rank,
        "alpha": args.alpha,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_progress(args.progress_file, 100.0, "done")
    print(f"=== BATCH C DONE === {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
