#!/usr/bin/env python3
"""
Chime Wave 9 — Self-Contained Pure Pass-1 Acoustic LoRA (Rank-24) on Frozen Golden `Pro 1.7B S2.2`:

Keeps Golden `Pro 1.7B S2.2` (`voice/pro-1.7b/s2_2_q3_qat_fp16/model.safetensors`, `51,648` vocab)
100% BIT-FROZEN with exact production `a4e6d3-g64` STE QAT (`audio_bits=4, embed_bits=6,
decoder_bits=3, group_size=64`) ALWAYS ON, and trains a compact `~18 MB` FP16 `Rank-24` (`alpha=24`)
acoustic + 3-bit-compensation LoRA overlay natively loaded by `crates/voice/src/model.rs`:
  - Audio Encoder top 8 layers: `audio_tower.layers.{16..23}.self_attn.{q_proj,k_proj,v_proj,out_proj}`
  - Decoder attention:          `model.layers.{0..27}.self_attn.{q_proj,v_proj,o_proj}`

Objective:
  1. Pure Pass-1 acoustic ASR over `CAiRE/ASCEND` (ZH/EN code-switching) +
     `google/fleurs` (`cmn_hans_cn`, `en_us`, punctuated) + `librispeech_asr` (EN clean).
  2. Realistic on-the-fly acoustic augmentation on 65% of training clips (speed perturbation,
     pink/room noise `SNR 8-25 dB`, gain jitter `-10..+6 dB`, lead/trail silence).
  3. **Noisy-Student Clean-Speech KL Anchor (`0.35 * TopK-KL(LoRA(aug) || FrozenBase(clean))`)**:
     Toggles LoRA OFF on the SAME model for clean-waveform teacher logits — zero extra VRAM,
     compensates 3-bit decoder quantization noise while preventing clean-speech drift!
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

os.environ.setdefault("HF_HUB_DISABLE_XET", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

HF_REPO = "mlpupil/chime-models"
SAMPLE_RATE = 16_000


def hf_push(local_path: pathlib.Path, remote_path: str) -> None:
    from huggingface_hub import HfApi

    HfApi().upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=remote_path,
        repo_id=HF_REPO,
        repo_type="model",
    )
    print(f"[HF Push] {local_path.name} -> {HF_REPO}:{remote_path}", flush=True)


def fake_quant_affine_group(w: torch.Tensor, bits: int, group_size: int = 64) -> torch.Tensor:
    """Straight-through affine per-group weight fake quantization matching MLX `mx.quantize`."""
    orig_shape = w.shape
    last = orig_shape[-1]
    if last % group_size != 0:
        return w
    wf = w.float().view(-1, group_size)
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    qmax = float((1 << bits) - 1)
    scale = (w_max - w_min).clamp(min=1e-8) / qmax
    q = torch.round((wf - w_min) / scale).clamp(0.0, qmax)
    deq = (q * scale + w_min).view(orig_shape).to(w.dtype)
    return w + (deq - w).detach()


class QatLinear(nn.Module):
    """Frozen linear wrapper applying exact production MLX `bits/group_size` STE quantization."""

    def __init__(self, linear: nn.Linear, bits: int, group_size: int = 64) -> None:
        super().__init__()
        self.linear = linear
        self.bits = bits
        self.group_size = group_size
        self.qat_enabled = True

    @property
    def weight(self) -> torch.Tensor:
        return self.linear.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.linear.weight
        if self.qat_enabled:
            w = fake_quant_affine_group(w, self.bits, self.group_size)
        return F.linear(x, w, self.linear.bias)


class QatEmbedding(nn.Module):
    """Frozen embedding wrapper applying exact production `embed_bits/group_size` STE quantization."""

    def __init__(self, embed: nn.Embedding, bits: int, group_size: int = 64) -> None:
        super().__init__()
        self.embed = embed
        self.bits = bits
        self.group_size = group_size
        self.qat_enabled = True

    @property
    def weight(self) -> torch.Tensor:
        return self.embed.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        w = self.embed.weight
        if self.qat_enabled:
            w = fake_quant_affine_group(w, self.bits, self.group_size)
        return F.embedding(
            input_ids,
            w,
            self.embed.padding_idx,
            self.embed.max_norm,
            self.embed.norm_type,
            self.embed.scale_grad_by_freq,
            self.embed.sparse,
        )


def wrap_thinker_for_qat(
    thinker: nn.Module,
    audio_bits: int = 4,
    embed_bits: int = 6,
    decoder_bits: int = 3,
    group_size: int = 64,
) -> List[nn.Module]:
    """Wrap `audio_tower`, `embed_tokens`, and `model.layers` in exact production STE QAT."""
    wrapped: List[nn.Module] = []

    def _replace_linears(parent: nn.Module, bits: int) -> None:
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and child.weight.shape[1] % group_size == 0:
                q = QatLinear(child, bits=bits, group_size=group_size)
                setattr(parent, name, q)
                wrapped.append(q)
            else:
                _replace_linears(child, bits)

    if hasattr(thinker, "audio_tower"):
        _replace_linears(thinker.audio_tower, audio_bits)
    if hasattr(thinker, "model"):
        if hasattr(thinker.model, "embed_tokens") and isinstance(thinker.model.embed_tokens, nn.Embedding):
            qe = QatEmbedding(thinker.model.embed_tokens, bits=embed_bits, group_size=group_size)
            thinker.model.embed_tokens = qe
            wrapped.append(qe)
        if hasattr(thinker.model, "layers"):
            _replace_linears(thinker.model.layers, decoder_bits)
    return wrapped


class LoraAdapterLinear(nn.Module):
    """Wraps a frozen (QAT-wrapped) linear layer with a toggleable Rank-R FP32/BF16 LoRA overlay."""

    def __init__(self, base: nn.Module, rank: int = 24, alpha: float = 24.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        w = getattr(base, "weight", None)
        if w is None and hasattr(base, "linear"):
            w = base.linear.weight
        assert w is not None and w.ndim == 2, f"Cannot infer weight shape from {type(base)}"
        out_f, in_f = int(w.shape[0]), int(w.shape[1])
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / float(rank)
        self.enabled = True
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(rank, in_f, device=w.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank, device=w.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        dx = F.linear(self.drop(x), self.lora_A.to(x.dtype))
        delta = F.linear(dx, self.lora_B.to(x.dtype))
        return out + delta * self.scale


def attach_pass1_acoustic_loras(
    thinker: nn.Module,
    rank: int = 24,
    alpha: float = 24.0,
    dropout: float = 0.05,
) -> Dict[str, LoraAdapterLinear]:
    loras: Dict[str, LoraAdapterLinear] = {}

    if hasattr(thinker, "audio_tower") and hasattr(thinker.audio_tower, "layers"):
        n_enc = len(thinker.audio_tower.layers)
        start_enc = max(0, n_enc - 8)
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
            for proj in ("q_proj", "v_proj", "o_proj"):
                if hasattr(attn, proj):
                    mod = LoraAdapterLinear(getattr(attn, proj), rank=rank, alpha=alpha, dropout=dropout)
                    setattr(attn, proj, mod)
                    loras[f"model.layers.{i}.self_attn.{proj}"] = mod

    return loras


def set_lora_enabled(loras: Dict[str, LoraAdapterLinear], enabled: bool) -> None:
    for mod in loras.values():
        mod.enabled = enabled


def export_lora_safetensors(
    loras: Dict[str, LoraAdapterLinear],
    out_path: pathlib.Path,
    rank: int,
    alpha: float,
    meta: Optional[dict] = None,
) -> None:
    sd: Dict[str, torch.Tensor] = {}
    for prefix, mod in sorted(loras.items()):
        sd[f"{prefix}.lora_A.weight"] = mod.lora_A.detach().to(torch.float16).cpu().contiguous()
        sd[f"{prefix}.lora_B.weight"] = mod.lora_B.detach().to(torch.float16).cpu().contiguous()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(out_path))
    cfg = {
        "name": "acoustic_pro_17b_r24",
        "rank": int(rank),
        "alpha": float(alpha),
        "scale": float(alpha) / float(rank),
        "num_modules": len(loras),
        "base_model": "voice/pro-1.7b/s2_2_q3_qat_fp16",
        "quant_parity": "a4e6d3-g64",
    }
    if meta:
        cfg.update(meta)
    out_path.with_suffix(".json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def augment_waveform(wav: np.ndarray, rng: np.random.Generator, force_eval_noisy: bool = False) -> np.ndarray:
    """Realistic Mac/iPhone microphone perturbation (speed, pink/room noise, gain, silence jitter)."""
    x = np.asarray(wav, dtype=np.float32)
    if x.size < 1600:
        return x

    # 1. Speed perturbation (0.90x - 1.12x)
    if force_eval_noisy or rng.random() < 0.50:
        speed = float(rng.uniform(0.92, 1.10))
        new_len = max(1600, int(round(x.size / speed)))
        idx = np.linspace(0.0, float(x.size - 1), num=new_len, dtype=np.float32)
        x = np.interp(idx, np.arange(x.size, dtype=np.float32), x).astype(np.float32)

    # 2. Additive pink / fan / room noise (SNR 8-25 dB)
    if force_eval_noisy or rng.random() < 0.75:
        white = rng.standard_normal(x.size).astype(np.float32)
        # 1-pole low-pass creates realistic fan/room pink-ish spectrum.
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

    # 4. Leading / trailing silence jitter (50 - 300 ms)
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
    """Top-K temperature-scaled KL divergence anchoring LoRA outputs to frozen clean base."""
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
    """Decode HF `Audio(decode=False)` bytes via soundfile + linear resample to 16 kHz mono."""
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
    max_ascend: int = 2200,
    max_fleurs_zh: int = 1600,
    max_fleurs_en: int = 1200,
    max_libri: int = 1000,
) -> Tuple[List[dict], List[dict], List[dict]]:
    """Stream ASCEND (code-switching), FLEURS ZH/EN (punctuated), and LibriSpeech EN."""
    from datasets import Audio, load_dataset

    ascend_items: List[dict] = []
    fleurs_zh_items: List[dict] = []
    fleurs_en_items: List[dict] = []
    libri_items: List[dict] = []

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

    # Strictly held-out validation sets: first 30 ASCEND + first 30 FLEURS ZH + first 30 FLEURS EN.
    val_items = ascend_items[:30] + fleurs_zh_items[:30] + fleurs_en_items[:30]
    ascend_train = ascend_items[30:]
    general_train = fleurs_zh_items[30:] + fleurs_en_items[30:] + libri_items
    return ascend_train, general_train, val_items


def build_asr_prompt(response: str) -> str:
    return (
        "<|im_start|>system\n<|im_end|>\n"
        "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
        f"<|im_start|>assistant\n{response}<|im_end|>"
    )


def run_local_smoke_test() -> None:
    torch.manual_seed(0)
    base = nn.Linear(64, 64, bias=False)
    for p in base.parameters():
        p.requires_grad_(False)
    qbase = QatLinear(base, bits=3, group_size=64)
    lora = LoraAdapterLinear(qbase, rank=8, alpha=8.0, dropout=0.0)
    x_clean = torch.randn(2, 6, 64)
    x_noisy = x_clean + 0.05 * torch.randn_like(x_clean)
    lora.enabled = False
    with torch.no_grad():
        y_teacher = lora(x_clean)
    lora.enabled = True
    y_student = lora(x_noisy)
    loss = y_student.float().pow(2).mean() + topk_kl_loss(y_student, y_teacher.detach(), k=8, temp=1.5)
    assert torch.isfinite(loss).item()
    loss.backward()
    assert lora.lora_B.grad is not None and lora.base.linear.weight.grad is None

    rng = np.random.default_rng(42)
    wav = np.sin(np.linspace(0, 80, SAMPLE_RATE, dtype=np.float32)) * 0.2
    aug = augment_waveform(wav, rng)
    assert np.isfinite(aug).all() and aug.size >= 1600

    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "acoustic_r24.safetensors"
        export_lora_safetensors({"model.layers.0.self_attn.q_proj": lora}, p, rank=8, alpha=8.0)
        sd = load_file(str(p))
        assert "model.layers.0.self_attn.q_proj.lora_A.weight" in sd
        assert sd["model.layers.0.self_attn.q_proj.lora_A.weight"].shape == (8, 64)
        assert sd["model.layers.0.self_attn.q_proj.lora_B.weight"].shape == (64, 8)
        assert p.with_suffix(".json").is_file()
    print(f"[WAVE9_PRO_S22_ACOUSTIC_LORA_SMOKE_OK] loss={loss.item():.4f} aug_len={aug.size}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/work_acoustic_lora"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/work_acoustic_lora/out_r24"))
    ap.add_argument(
        "--pro-s22-path",
        type=pathlib.Path,
        default=pathlib.Path("/content/work_eagle_top4k/pro_s22_model.safetensors"),
    )
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--rank", type=int, default=24)
    ap.add_argument("--alpha", type=float, default=24.0)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--kl-weight", type=float, default=0.35)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--hf-subdir", type=str, default="voice/loras/acoustic_pro_17b_r24")
    ap.add_argument("--seed", type=int, default=20261312)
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
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download, snapshot_download
    from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor  # type: ignore[import-not-found]

    # 1. Load vocab_map + Golden Pro 1.7B S2.2 checkpoint (reuse cached disk file when present).
    vocab_map_path = pathlib.Path(hf_hub_download(HF_REPO, "voice/vocab_map.json", local_dir=str(args.work_dir / "hf_cache")))
    vocab_map = json.loads(vocab_map_path.read_text("utf-8"))
    keep_ids = [int(x) for x in vocab_map["keep_ids"]]
    new_vocab = int(vocab_map.get("new_vocab_size", len(keep_ids)))
    sp = vocab_map["specials"]
    eos_new = int(sp["<|endoftext|>"])
    audio_pad_new = int(sp["<|audio_pad|>"])

    golden_ckpt = args.pro_s22_path
    if not golden_ckpt.is_file():
        golden_ckpt = pathlib.Path(
            hf_hub_download(HF_REPO, "voice/pro-1.7b/s2_2_q3_qat_fp16/model.safetensors", local_dir=str(args.work_dir / "hf_cache"))
        )
    print(f"[Base] Golden Pro 1.7B S2.2: {golden_ckpt} ({golden_ckpt.stat().st_size / 1e9:.2f} GB)", flush=True)

    p17 = pathlib.Path(snapshot_download("Qwen/Qwen3-ASR-1.7B"))
    proc = Qwen3ASRProcessor.from_pretrained(str(p17), fix_mistral_regex=True)
    tok = proc.tokenizer
    orig_vocab = max(len(tok), max(keep_ids) + 1)
    keep_ids_gpu = torch.tensor(keep_ids, dtype=torch.long, device=device)
    old_to_new_cpu = torch.full((orig_vocab,), -1, dtype=torch.long)
    for ni, oi in enumerate(keep_ids):
        if 0 <= oi < orig_vocab:
            old_to_new_cpu[oi] = ni
    old_to_new_gpu = old_to_new_cpu.to(device)
    valid_vocab_mask_cpu = old_to_new_cpu >= 0

    # 2. Load corpora & filter strictly to 51,648 pruned vocab.
    ascend_raw, general_raw, val_raw = load_audio_corpora()

    def filter_valid(items: List[dict]) -> List[dict]:
        out = []
        for it in items:
            tids = tok.encode(it["target_raw"], add_special_tokens=False)
            if tids and all(t < orig_vocab and bool(valid_vocab_mask_cpu[t]) for t in tids):
                out.append(it)
        return out

    ascend_train = filter_valid(ascend_raw)
    general_train = filter_valid(general_raw)
    val_spoken = filter_valid(val_raw)
    assert len(val_spoken) >= 40 and len(ascend_train) >= 200 and len(general_train) >= 400, (
        f"Insufficient filtered data: val={len(val_spoken)} ascend={len(ascend_train)} general={len(general_train)}"
    )

    eval_rng = np.random.default_rng(20269999)
    val_noisy_wavs = [augment_waveform(it["audio"], eval_rng, force_eval_noisy=True) for it in val_spoken]
    print(
        f"[Data Gate] ascend_train={len(ascend_train)} general_train={len(general_train)} "
        f"strictly_heldout_val={len(val_spoken)} (t={time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    # 3. Load 100% BIT-FROZEN Golden Pro 1.7B S2.2 + exact `a4e6d3-g64` STE QAT ALWAYS ON.
    model = Qwen3ASRForConditionalGeneration.from_pretrained(str(p17), dtype=torch.bfloat16).to(device)
    ew = model.thinker.model.embed_tokens.weight.detach().index_select(0, keep_ids_gpu).clone()
    ne = nn.Embedding(new_vocab, ew.shape[1], device=device, dtype=torch.bfloat16)
    ne.weight = nn.Parameter(ew)
    model.thinker.model.embed_tokens = ne
    model.thinker.lm_head = nn.Linear(ew.shape[1], new_vocab, bias=False, device=device, dtype=torch.bfloat16)
    model.thinker.lm_head.weight = model.thinker.model.embed_tokens.weight
    model.thinker.config.text_config.vocab_size = new_vocab
    model.thinker.config.audio_token_id = audio_pad_new
    model.thinker.config.audio_start_token_id = int(sp["<|audio_start|>"])
    model.thinker.config.audio_end_token_id = int(sp["<|audio_end|>"])

    sd = load_file(str(golden_ckpt), device=str(device))
    clean_sd = {k: v.to(dtype=torch.bfloat16) for k, v in sd.items() if not k.startswith("lm_head.")}
    miss, unexp = model.thinker.load_state_dict(clean_sd, strict=False)
    assert not unexp and len(miss) <= 2, f"Unexpected load mismatch: miss={miss} unexp={unexp}"
    for p in model.parameters():
        p.requires_grad_(False)

    qat_mods = wrap_thinker_for_qat(model.thinker, audio_bits=4, embed_bits=6, decoder_bits=3, group_size=64)
    for p in model.parameters():
        p.requires_grad_(False)

    loras = attach_pass1_acoustic_loras(model.thinker, rank=args.rank, alpha=args.alpha, dropout=0.05)
    trainable = [p for m in loras.values() for p in (m.lora_A, m.lora_B)]
    n_train = sum(p.numel() for p in trainable)
    print(
        f"[LoRA Attached] qat_modules={len(qat_mods)} lora_modules={len(loras)} rank={args.rank} "
        f"trainable={n_train / 1e6:.2f}M ({n_train * 2 / 1e6:.1f} MB FP16)",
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
            im_s = (oids[ri] == 151644).nonzero(as_tuple=True)[0]
            if len(im_s) < 3:
                continue
            cut = int(im_s[2].item()) + 2
            end = int(am[ri].sum().item())
            if end > cut:
                labels[ri, cut:end] = s_ids[ri, cut:end]
        return s_ids, am, feats, fam, labels

    def compute_ce_and_logits(
        s_ids: torch.Tensor,
        am: torch.Tensor,
        feats: torch.Tensor,
        fam: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = model.thinker(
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
    def eval_split(use_noisy: bool, lora_on: bool) -> float:
        model.eval()
        set_lora_enabled(loras, lora_on)
        nll_sum = 0.0
        tok_sum = 0
        for i in range(0, len(val_spoken), 4):
            sub = val_spoken[i : i + 4]
            wavs = val_noisy_wavs[i : i + 4] if use_noisy else [it["audio"] for it in sub]
            s_ids, am, feats, fam, labels = encode_batch(sub, wavs)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ce, _, mask = compute_ce_and_logits(s_ids, am, feats, fam, labels)
            ntok = int(mask.sum().item())
            nll_sum += float(ce.item()) * ntok
            tok_sum += ntok
        set_lora_enabled(loras, True)
        model.train()
        return nll_sum / max(1, tok_sum)

    base_clean_nll = eval_split(use_noisy=False, lora_on=False)
    base_noisy_nll = eval_split(use_noisy=True, lora_on=False)
    print(
        f"[BASELINE Frozen Pro S2.2 a4e6d3-g64] clean_val_nll={base_clean_nll:.4f} noisy_val_nll={base_noisy_nll:.4f}",
        flush=True,
    )

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    warmup = max(20, int(args.steps * 0.06))
    best_score = float("inf")
    best_meta: dict = {}
    t_train = time.perf_counter()
    model.train()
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
        kl_acc = 0.0
        for _ in range(args.grad_accum):
            sub: List[dict] = []
            for _b in range(args.batch_size):
                if rng.random() < 0.45:
                    sub.append(ascend_train[rng.randrange(len(ascend_train))])
                else:
                    sub.append(general_train[rng.randrange(len(general_train))])
            clean_wavs = [it["audio"] for it in sub]
            aug_wavs = [
                augment_waveform(w, np_rng) if np_rng.random() < 0.65 else w
                for w in clean_wavs
            ]

            # Frozen Base teacher forward on CLEAN audio (LoRA OFF, no grad).
            s_c, am_c, f_c, fam_c, lab_c = encode_batch(sub, clean_wavs)
            set_lora_enabled(loras, False)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, teacher_sel, _ = compute_ce_and_logits(s_c, am_c, f_c, fam_c, lab_c)

            # Student LoRA forward on AUGMENTED audio (LoRA ON).
            set_lora_enabled(loras, True)
            s_a, am_a, f_a, fam_a, lab_a = encode_batch(sub, aug_wavs)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ce_loss, student_sel, _ = compute_ce_and_logits(s_a, am_a, f_a, fam_a, lab_a)
                if student_sel.shape == teacher_sel.shape:
                    kl_loss = topk_kl_loss(student_sel, teacher_sel.detach(), k=32, temp=1.5)
                else:
                    kl_loss = ce_loss * 0.0
                total_loss = (ce_loss + args.kl_weight * kl_loss) / float(args.grad_accum)

            assert torch.isfinite(total_loss).item(), f"Non-finite loss at step {step}"
            total_loss.backward()
            ce_acc += float(ce_loss.item()) / float(args.grad_accum)
            kl_acc += float(kl_loss.item()) / float(args.grad_accum)

        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        opt.step()

        if step <= 10 or step % 50 == 0 or step == args.steps:
            print(
                f"[step {step:4d}/{args.steps}] ce={ce_acc:.4f} kl={kl_acc:.4f} "
                f"gnorm={gnorm:.2f} lr={lr_now:.2e} elapsed={time.perf_counter() - t_train:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            c_nll = eval_split(use_noisy=False, lora_on=True)
            n_nll = eval_split(use_noisy=True, lora_on=True)
            # Composite score favors noisy gain while strictly penalizing any clean-speech regression.
            clean_penalty = max(0.0, c_nll - base_clean_nll) * 3.0
            score = 0.55 * n_nll + 0.45 * c_nll + clean_penalty
            print(
                f"[EVAL step {step:4d}] clean_val_nll={c_nll:.4f} (base={base_clean_nll:.4f}, d={c_nll - base_clean_nll:+.4f}) "
                f"noisy_val_nll={n_nll:.4f} (base={base_noisy_nll:.4f}, d={n_nll - base_noisy_nll:+.4f}) score={score:.4f}",
                flush=True,
            )
            if score < best_score:
                best_score = score
                best_meta = {
                    "step": step,
                    "base_clean_val_nll": round(base_clean_nll, 5),
                    "base_noisy_val_nll": round(base_noisy_nll, 5),
                    "clean_val_nll": round(c_nll, 5),
                    "noisy_val_nll": round(n_nll, 5),
                    "clean_delta": round(c_nll - base_clean_nll, 5),
                    "noisy_delta": round(n_nll - base_noisy_nll, 5),
                }
                best_path = args.out_dir / "acoustic_r24.safetensors"
                export_lora_safetensors(loras, best_path, rank=args.rank, alpha=args.alpha, meta=best_meta)
                print(f"  -> [NEW BEST] saved {best_path}", flush=True)

    summary = {
        "best": best_meta,
        "steps": args.steps,
        "rank": args.rank,
        "alpha": args.alpha,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Push weights & config immediately to HF Hub!
    for fname in ("acoustic_r24.safetensors", "acoustic_r24.json", "summary.json"):
        fp = args.out_dir / fname
        if fp.is_file():
            hf_push(fp, f"{args.hf_subdir}/{fname}")
    print(f"=== WAVE 9 DONE === {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
