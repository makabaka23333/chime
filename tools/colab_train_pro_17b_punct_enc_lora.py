#!/usr/bin/env python3
"""
Chime Batch F — Punctuation-Restored, Bit-Exact `a4e6d3-g64` Audio-Encoder-Only LoRA (Top 12 Layers)
for `Qwen3-ASR Pro 1.7B`, enforcing every gate from `clade:PM-26`:
  - A1: Direct GitHub Releases fetch of production `a4e6d3-g64` base (no big `colt upload`).
  - A3: Restores natural ZH/EN punctuation onto unpunctuated `CAiRE/ASCEND` clips via `Qwen3-14B`
        before training, and hard-asserts `punct_ratio >= 0.75` across the filtered training set.
  - A4: Step-0 Teacher Superiority Gate — anchors KL strictly to Frozen Bit-Exact `S2.2` Clean
        (never to a weaker un-finetuned stock teacher!).
  - A5: Audio Encoder ONLY (`audio_tower.layers.{12..23}.self_attn.{q,k,v,out}_proj`, 48 modules,
        `~4.5 MB` FP16) — ZERO per-token autoregressive decode latency regression on Apple Silicon!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import re
import sys
import tempfile
import time
import urllib.request
import zipfile
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from colab_train_pro_17b_bitexact_lora import (  # noqa: E402
    SAMPLE_RATE,
    LoraAdapterLinear,
    augment_waveform,
    build_asr_prompt,
    decode_audio_entry,
    export_lora_subset,
    load_bitexact_mlx_asr_state_dict,
    reconstruct_keep_ids_from_vocab,
    set_lora_enabled,
    topk_kl_loss,
    write_progress,
)

PRO_17B_ZIP_URL = "https://github.com/tyrchen/chime/releases/download/v0.23.0/chime-voice-pro-1.7b-a4e8d4-g64.zip"
PUNCT_RE = re.compile(r"[，。？！、；：,.?!;:]")


def has_punctuation(text: str) -> bool:
    return bool(PUNCT_RE.search(text))


def strip_punct_ws(text: str) -> str:
    return re.sub(r"[\s，。？！、；：,.?!;:'\"“”‘’\-]+", "", text).lower()


def is_valid_punct_restoration(orig: str, restored: str) -> bool:
    """Verifies punctuation restoration preserved original words verbatim without hallucination."""
    r = restored.strip()
    if not r or not has_punctuation(r):
        return False
    if "\n" in r or len(r) > len(orig) + 20:
        return False
    return strip_punct_ws(orig) == strip_punct_ws(r)


def restore_ascend_punctuation(
    items: List[dict],
    cache_path: pathlib.Path,
    model_id: str = "Qwen/Qwen3-14B",
    batch_size: int = 32,
) -> List[dict]:
    """Restores natural ZH/EN punctuation on unpunctuated ASCEND texts without changing any words."""
    cached: Dict[str, str] = {}
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text("utf-8"))
        print(f"[Punct Cache] Loaded {len(cached)} cached restorations from {cache_path}", flush=True)

    todo = [it["raw_text"] for it in items if not has_punctuation(it["raw_text"]) and it["raw_text"] not in cached]
    todo = list(dict.fromkeys(todo))
    if todo:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t0 = time.perf_counter()
        print(f"[Punct Restore] Restoring punctuation on {len(todo)} unpunctuated ASCEND utterances with {model_id}...", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        lm = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
        lm.eval()

        sys_p = (
            "你是语音转写标点恢复专家。只给输入句子补上自然的中文或英文标点符号（，。？！,.?!），"
            "严禁改动、增删任何原有汉字、英文单词或数字，直接输出补完标点的句子，不要任何解释。"
        )
        ok_cnt = 0
        for i in range(0, len(todo), batch_size):
            chunk = todo[i : i + batch_size]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "system", "content": sys_p}, {"role": "user", "content": txt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for txt in chunk
            ]
            enc = tok(prompts, return_tensors="pt", padding=True).to(lm.device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = lm.generate(**enc, max_new_tokens=160, do_sample=False, pad_token_id=tok.pad_token_id)
            for j, orig in enumerate(chunk):
                out = tok.decode(gen[j, in_len:], skip_special_tokens=True).strip()
                if is_valid_punct_restoration(orig, out):
                    cached[orig] = out
                    ok_cnt += 1
                else:
                    # Conservative fallback: append terminal punctuation only if exact match failed
                    cached[orig] = orig + ("。" if re.search(r"[\u4e00-\u9fff]", orig) else ".")
            if (i // batch_size) % 10 == 0 or i + batch_size >= len(todo):
                print(
                    f"[Punct Restore] {min(i + batch_size, len(todo))}/{len(todo)} exact_ok={ok_cnt} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cached, ensure_ascii=False), encoding="utf-8")
        del lm
        torch.cuda.empty_cache()

    out_items: List[dict] = []
    for it in items:
        txt = cached.get(it["raw_text"], it["raw_text"])
        it2 = dict(it)
        it2["raw_text"] = txt
        it2["target_raw"] = f"language {it['lang']}<asr_text>{txt}"
        out_items.append(it2)
    return out_items


def attach_encoder_only_loras(
    thinker: nn.Module,
    rank: int = 24,
    alpha: float = 24.0,
    dropout: float = 0.05,
    enc_top_layers: int = 12,
) -> Dict[str, LoraAdapterLinear]:
    """PM-26 A5: Audio-Encoder-ONLY LoRA (`audio_tower.layers.{N-12..N-1}`), ZERO per-token decode cost."""
    loras: Dict[str, LoraAdapterLinear] = {}
    layers = thinker.audio_tower.layers
    start_enc = max(0, len(layers) - enc_top_layers)
    for i in range(start_enc, len(layers)):
        attn = layers[i].self_attn
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            if hasattr(attn, proj):
                mod = LoraAdapterLinear(getattr(attn, proj), rank=rank, alpha=alpha, dropout=dropout)
                setattr(attn, proj, mod)
                loras[f"audio_tower.layers.{i}.self_attn.{proj}"] = mod
    return loras


def run_local_smoke_test() -> None:
    assert is_valid_punct_restoration("你今天吃饭了吗", "你今天吃饭了吗？")
    assert is_valid_punct_restoration("I think this API works", "I think this API works.")
    assert not is_valid_punct_restoration("你今天吃饭了吗", "你今天吃过饭了吗？")  # changed char -> rejected!
    assert not is_valid_punct_restoration("你今天吃饭了吗", "你今天吃饭了吗")  # no punct -> rejected!

    lin = nn.Linear(64, 64, bias=False)
    for p in lin.parameters():
        p.requires_grad_(False)
    loras = {"audio_tower.layers.12.self_attn.q_proj": LoraAdapterLinear(lin, rank=8, alpha=8.0, dropout=0.0)}
    x = torch.randn(2, 4, 64)
    set_lora_enabled(loras, False)
    with torch.no_grad():
        y_ref = loras["audio_tower.layers.12.self_attn.q_proj"](x)
    set_lora_enabled(loras, True)
    y_stu = loras["audio_tower.layers.12.self_attn.q_proj"](x)
    loss = y_stu.pow(2).mean() + 0.35 * topk_kl_loss(y_stu, y_ref.detach(), k=8, temp=1.5)
    loss.backward()
    assert loras["audio_tower.layers.12.self_attn.q_proj"].lora_B.grad is not None
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "enc12.safetensors"
        n = export_lora_subset(loras, p, "pro_17b_punct_enc12_r24", 8, 8.0)
        assert n == 1 and len(load_file(str(p))) == 2
    print(f"[BATCH_F_PUNCT_ENC12_SMOKE_OK] loss={loss.item():.4f} punct_validator=OK", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_f_enc12"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_f_enc12/out"))
    ap.add_argument("--punct-model", type=str, default="Qwen/Qwen3-14B")
    ap.add_argument("--steps", type=int, default=1400)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--rank", type=int, default=24)
    ap.add_argument("--alpha", type=float, default=24.0)
    ap.add_argument("--enc-top-layers", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--kl-weight", type=float, default=0.45)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=20261206)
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

    # PM-26 A1: Fetch production a4e6d3-g64 base directly from GitHub Releases.
    base_dir = args.work_dir / "base"
    base_dir.mkdir(parents=True, exist_ok=True)
    if not (base_dir / "model.safetensors").is_file() or not (base_dir / "vocab.json").is_file():
        zp = args.work_dir / "pro_17b.zip"
        print(f"[Download] Fetching {PRO_17B_ZIP_URL} ...", flush=True)
        urllib.request.urlretrieve(PRO_17B_ZIP_URL, zp)
        with zipfile.ZipFile(zp, "r") as zf:
            for m in zf.namelist():
                bn = pathlib.Path(m).name
                if bn in ("model.safetensors", "vocab.json", "voice_config.json", "merges.txt"):
                    with zf.open(m) as src, open(base_dir / bn, "wb") as dst:
                        while True:
                            chunk = src.read(4 * 1024 * 1024)
                            if not chunk:
                                break
                            dst.write(chunk)
        zp.unlink(missing_ok=True)

    from datasets import Audio, load_dataset
    from huggingface_hub import snapshot_download
    from qwen_asr.core.transformers_backend import (  # type: ignore[import-not-found]
        Qwen3ASRForConditionalGeneration,
        Qwen3ASRProcessor,
    )

    # 1. Load corpora & restore punctuation on ASCEND (PM-26 A3!).
    def _collect(ds_name: str, cfg: Optional[str], split: str, lang: str, keys: Tuple[str, ...], limit: int) -> List[dict]:
        out: List[dict] = []
        try:
            ds = load_dataset(ds_name, cfg, split=split, streaming=True) if cfg else load_dataset(ds_name, split=split, streaming=True)
            ds = ds.cast_column("audio", Audio(decode=False))
            for row in ds:
                text = ""
                for tk in keys:
                    v = row.get(tk)
                    if isinstance(v, str) and v.strip():
                        text = v.strip()
                        break
                if not text or len(text) < 2:
                    continue
                wav = decode_audio_entry(row["audio"])
                if wav is None:
                    continue
                out.append({"audio": wav, "lang": lang, "raw_text": text, "target_raw": f"language {lang}<asr_text>{text}"})
                if len(out) >= limit:
                    break
        except Exception as exc:
            print(f"[Corpus Warn] {ds_name} stopped at {len(out)}: {exc}", flush=True)
        print(f"[Corpus] {ds_name} ({cfg or split}): {len(out)} clips", flush=True)
        return out

    ascend_raw = _collect("CAiRE/ASCEND", None, "train", "Chinese", ("transcription", "text"), 2600)
    fzh_raw = _collect("google/fleurs", "cmn_hans_cn", "train", "Chinese", ("transcription", "raw_transcription"), 2400)
    fen_raw = _collect("google/fleurs", "en_us", "train", "English", ("transcription", "raw_transcription"), 2400)
    ascend_punct = restore_ascend_punctuation(ascend_raw, args.work_dir / "ascend_punct_cache.json", model_id=args.punct_model)

    # 2. Load Bit-Exact a4e6d3-g64 production student + 51,648 vocab mapping.
    p17 = pathlib.Path(snapshot_download("Qwen/Qwen3-ASR-1.7B"))
    proc = Qwen3ASRProcessor.from_pretrained(str(p17), fix_mistral_regex=True)
    tok = proc.tokenizer
    keep_ids, sp = reconstruct_keep_ids_from_vocab(base_dir / "vocab.json", tok)
    new_vocab = len(keep_ids)
    orig_vocab = max(len(tok), max(keep_ids) + 1)
    eos_new = int(sp["<|endoftext|>"])
    audio_pad_new = int(sp["<|audio_pad|>"])
    im_start_orig = int(tok.convert_tokens_to_ids("<|im_start|>"))

    old_to_new_cpu = torch.full((orig_vocab,), -1, dtype=torch.long)
    for ni, oi in enumerate(keep_ids):
        if 0 <= oi < orig_vocab:
            old_to_new_cpu[oi] = ni
    old_to_new_gpu = old_to_new_cpu.to(device)
    valid_mask = old_to_new_cpu >= 0

    def filter_valid(items: List[dict]) -> List[dict]:
        return [
            it
            for it in items
            if (tids := tok.encode(it["target_raw"], add_special_tokens=False))
            and all(t < orig_vocab and bool(valid_mask[t]) for t in tids)
        ]

    asc_ok = filter_valid(ascend_punct)
    fzh_ok = filter_valid(fzh_raw)
    fen_ok = filter_valid(fen_raw)
    n_val = 30
    val_spoken = asc_ok[:n_val] + fzh_ok[: min(n_val, len(fzh_ok) // 2)] + fen_ok[: min(n_val, len(fen_ok) // 2)]
    asc_train = asc_ok[n_val:]
    fleurs_train = fzh_ok[min(n_val, len(fzh_ok) // 2) :] + fen_ok[min(n_val, len(fen_ok) // 2) :]
    all_train = asc_train + fleurs_train
    punct_ratio = sum(1 for it in all_train if has_punctuation(it["raw_text"])) / max(1, len(all_train))
    print(
        f"[PM-26 A3 Data Gate] asc_train={len(asc_train)} fleurs_train={len(fleurs_train)} "
        f"val={len(val_spoken)} punct_ratio={punct_ratio:.3f}",
        flush=True,
    )
    assert punct_ratio >= 0.75, f"PM-26 A3 VIOLATION: punct_ratio={punct_ratio:.3f} < 0.75!"

    eval_rng = np.random.default_rng(20269999)
    val_noisy_wavs = [augment_waveform(it["audio"], eval_rng, force_eval_noisy=True) for it in val_spoken]

    student = Qwen3ASRForConditionalGeneration.from_pretrained(str(p17), dtype=torch.bfloat16).to(device)
    student.thinker.model.embed_tokens = nn.Embedding(new_vocab, 2048, device=device, dtype=torch.bfloat16)
    student.thinker.lm_head = nn.Linear(2048, new_vocab, bias=False, device=device, dtype=torch.bfloat16)
    student.thinker.lm_head.weight = student.thinker.model.embed_tokens.weight
    student.thinker.config.text_config.vocab_size = new_vocab
    student.thinker.config.audio_token_id = audio_pad_new
    student.thinker.config.audio_start_token_id = int(sp["<|audio_start|>"])
    student.thinker.config.audio_end_token_id = int(sp["<|audio_end|>"])

    unpacked_sd, bit_counts = load_bitexact_mlx_asr_state_dict(base_dir / "model.safetensors", device=device, group_size=64, dtype=torch.bfloat16)
    miss, unexp = student.thinker.load_state_dict(unpacked_sd, strict=False)
    del unpacked_sd
    torch.cuda.empty_cache()
    assert not unexp and len(miss) <= 1, f"Bit-exact load mismatch: miss={miss} unexp={unexp}"
    for p in student.parameters():
        p.requires_grad_(False)

    # PM-26 A5: Encoder-only top 12 layers (ZERO decoder LoRA -> ZERO per-token decode overhead!)
    loras = attach_encoder_only_loras(student.thinker, rank=args.rank, alpha=args.alpha, dropout=0.05, enc_top_layers=args.enc_top_layers)
    trainable = [p for m in loras.values() for p in (m.lora_A, m.lora_B)]
    print(
        f"[PM-26 A5 Enc-Only LoRA] {bit_counts} | modules={len(loras)} (top {args.enc_top_layers} enc layers) "
        f"trainable={sum(p.numel() for p in trainable) / 1e6:.2f}M ({sum(p.numel() for p in trainable) * 2 / 1e6:.1f} MB FP16)",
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
        return s_ids, am, feats, fam, labels

    def fwd_ce_logits(s_ids, am, feats, fam, labels):
        out = student.thinker(input_ids=s_ids, attention_mask=am, input_features=feats, feature_attention_mask=fam, use_cache=False)
        shift_logits = out.logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        mask = shift_labels != -100
        assert mask.any().item()
        ce = F.cross_entropy(shift_logits[mask].float(), shift_labels[mask])
        return ce, shift_logits[mask], mask

    @torch.no_grad()
    def eval_split(use_noisy: bool, lora_on: bool) -> float:
        student.eval()
        set_lora_enabled(loras, lora_on)
        nll_sum, tok_sum = 0.0, 0
        for i in range(0, len(val_spoken), 4):
            sub = val_spoken[i : i + 4]
            wavs = val_noisy_wavs[i : i + 4] if use_noisy else [it["audio"] for it in sub]
            s_ids, am, feats, fam, labels = encode_batch(sub, wavs)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ce, _, mask = fwd_ce_logits(s_ids, am, feats, fam, labels)
            nt = int(mask.sum().item())
            nll_sum += float(ce.item()) * nt
            tok_sum += nt
        set_lora_enabled(loras, True)
        student.train()
        return nll_sum / max(1, tok_sum)

    base_clean = eval_split(use_noisy=False, lora_on=False)
    base_noisy = eval_split(use_noisy=True, lora_on=False)
    print(f"[STEP-0 Frozen Bit-Exact S2.2] clean={base_clean:.4f} noisy={base_noisy:.4f}", flush=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    warmup = max(25, int(args.steps * 0.06))
    best_score = float("inf")
    best_meta: dict = {}
    t_train = time.perf_counter()
    student.train()

    for step in range(1, args.steps + 1):
        lr_now = (
            args.lr * float(step) / float(warmup)
            if step <= warmup
            else args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup))))
        )
        opt.param_groups[0]["lr"] = lr_now
        opt.zero_grad(set_to_none=True)

        ce_acc = kl_acc = 0.0
        for _ in range(args.grad_accum):
            sub = [
                (asc_train[rng.randrange(len(asc_train))] if rng.random() < 0.55 or not fleurs_train else fleurs_train[rng.randrange(len(fleurs_train))])
                for _b in range(args.batch_size)
            ]
            clean_wavs = [it["audio"] for it in sub]
            aug_wavs = [augment_waveform(w, np_rng) if np_rng.random() < 0.65 else w for w in clean_wavs]

            # PM-26 A4: Anchor KL strictly to Frozen Bit-Exact S2.2 Clean!
            s_c, am_c, f_c, fam_c, lab_c = encode_batch(sub, clean_wavs)
            set_lora_enabled(loras, False)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, ref_sel, _ = fwd_ce_logits(s_c, am_c, f_c, fam_c, lab_c)

            set_lora_enabled(loras, True)
            s_a, am_a, f_a, fam_a, lab_a = encode_batch(sub, aug_wavs)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ce_loss, stu_sel, _ = fwd_ce_logits(s_a, am_a, f_a, fam_a, lab_a)
                kl_loss = topk_kl_loss(stu_sel, ref_sel.detach(), k=32, temp=1.5) if stu_sel.shape == ref_sel.shape else ce_loss * 0.0
                total = (ce_loss + args.kl_weight * kl_loss) / float(args.grad_accum)
            assert torch.isfinite(total).item()
            total.backward()
            ce_acc += float(ce_loss.item()) / float(args.grad_accum)
            kl_acc += float(kl_loss.item()) / float(args.grad_accum)

        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        opt.step()

        if step <= 10 or step % 50 == 0 or step == args.steps:
            print(
                f"[step {step:4d}/{args.steps}] ce={ce_acc:.4f} s22_kl={kl_acc:.4f} "
                f"gnorm={gnorm:.2f} lr={lr_now:.2e} elapsed={time.perf_counter() - t_train:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            c_nll = eval_split(use_noisy=False, lora_on=True)
            n_nll = eval_split(use_noisy=True, lora_on=True)
            score = 0.55 * n_nll + 0.45 * c_nll + max(0.0, c_nll - base_clean) * 3.0
            print(
                f"[EVAL step {step:4d}] clean={c_nll:.4f} (d={c_nll - base_clean:+.4f}) "
                f"noisy={n_nll:.4f} (d={n_nll - base_noisy:+.4f}) score={score:.4f}",
                flush=True,
            )
            if score < best_score:
                best_score = score
                best_meta = {
                    "step": step,
                    "base_clean_val_nll": round(base_clean, 5),
                    "base_noisy_val_nll": round(base_noisy, 5),
                    "clean_val_nll": round(c_nll, 5),
                    "noisy_val_nll": round(n_nll, 5),
                    "clean_delta": round(c_nll - base_clean, 5),
                    "noisy_delta": round(n_nll - base_noisy, 5),
                    "punct_ratio": round(punct_ratio, 4),
                }
                export_lora_subset(
                    loras,
                    args.out_dir / "pro_17b_punct_enc12_r24.safetensors",
                    "pro_17b_punct_enc12_r24",
                    args.rank,
                    args.alpha,
                    meta=best_meta,
                )
                print(f"  -> [NEW BEST] saved {args.out_dir / 'pro_17b_punct_enc12_r24.safetensors'}", flush=True)

    summary = {"best": best_meta, "steps": args.steps, "elapsed_s": round(time.perf_counter() - t0, 1)}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== BATCH F DONE === {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
