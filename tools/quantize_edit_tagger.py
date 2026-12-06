#!/usr/bin/env python3
"""
Quantize a trained `BidirEditTagger` FP16 safetensors checkpoint into an Apple Silicon
MLX 4-bit BF16 bundle (`~69 MB` with lossless 51,648 bilingual vocab pruning, or `~137 MB` full).

CRITICAL HARDWARE NUMERICAL INVARIANT:
Qwen3-0.6B layer 27 (`layers[5]`) has `post_attention_layernorm.weight` up to `191.75`, which
overflows IEEE `float16` (`65,504`) during MLP activations on Apple Silicon Metal. Therefore this
quantizer ALWAYS stores scales, biases, norms, and dense head weights in **`mx.bfloat16`**
(same byte size as `float16`, `3e38` exponent range matching A100 BF16!).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
from typing import Dict, Optional, Sequence

import mlx.core as mx
import numpy as np


def prune_embeddings_lossless(
    embed_np: np.ndarray,
    src_dir: pathlib.Path,
    prune_vocab_dir: pathlib.Path,
) -> tuple[np.ndarray, dict, pathlib.Path, pathlib.Path]:
    """Losslessly slice `[151936, D]` embed_tokens to a smaller bilingual `vocab.json` (`51,648`)."""
    src_vocab = json.loads((src_dir / "vocab.json").read_text(encoding="utf-8"))
    tok_cfg_p = src_dir / "tokenizer_config.json"
    full_map: Dict[str, int] = dict(src_vocab)
    if tok_cfg_p.is_file():
        tc = json.loads(tok_cfg_p.read_text(encoding="utf-8"))
        for k_str, meta in tc.get("added_tokens_decoder", {}).items():
            content = meta.get("content")
            if isinstance(content, str):
                full_map[content] = int(k_str)

    dst_vocab_p = prune_vocab_dir / "vocab.json"
    dst_merges_p = prune_vocab_dir / "merges.txt"
    dst_vocab = json.loads(dst_vocab_p.read_text(encoding="utf-8"))
    new_n = max(dst_vocab.values()) + 1
    assert new_n == len(dst_vocab), f"Non-contiguous dst vocab: len={len(dst_vocab)} max+1={new_n}"
    assert "<|endoftext|>" in dst_vocab, "Target vocab.json MUST include <|endoftext|> for <bos>!"

    d = embed_np.shape[1]
    pruned = np.zeros((new_n, d), dtype=embed_np.dtype)
    missing = []
    for tok, new_id in dst_vocab.items():
        old_id = full_map.get(tok)
        if old_id is not None and 0 <= old_id < embed_np.shape[0]:
            pruned[new_id] = embed_np[old_id]
        else:
            missing.append(tok)
    # Only ASR-only special tokens (never present in plain text) may be missing.
    non_asr_missing = [t for t in missing if not (t.startswith("<|audio") or t == "<asr_text>")]
    assert not non_asr_missing, f"Unexpected missing text tokens during vocab pruning: {non_asr_missing[:10]}"
    print(
        f"[Vocab Prune] {embed_np.shape[0]} -> {new_n} rows (exact_mapped={new_n - len(missing)}, "
        f"asr_only_zeroed={len(missing)}: {missing})",
        flush=True,
    )
    return pruned, dst_vocab, dst_vocab_p, dst_merges_p


def quantize_edit_tagger(
    src_dir: pathlib.Path,
    out_dir: pathlib.Path,
    bits: int = 4,
    group_size: int = 64,
    embed_bits: int = 4,
    prune_vocab_dir: Optional[pathlib.Path] = None,
    version: Optional[str] = None,
    bayes_action_weights: Optional[Sequence[float]] = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    src_st = next(
        (
            p
            for p in (
                src_dir / "edit_tagger_v6_bf16.safetensors",
                src_dir / "edit_tagger_fp16.safetensors",
                src_dir / "model.safetensors",
            )
            if p.is_file()
        ),
        None,
    )
    assert src_st is not None, f"Missing safetensors in {src_dir}"

    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    raw = mx.load(str(src_st))

    if bayes_action_weights is not None:
        assert len(bayes_action_weights) == 4, "bayes_action_weights must have 4 entries"
        adj = mx.array([-math.log(float(w)) for w in bayes_action_weights], dtype=mx.float32)
        raw["action_head.2.bias"] = (raw["action_head.2.bias"].astype(mx.float32) + adj).astype(mx.bfloat16)
        cfg["bayes_action_prior_weights"] = [float(w) for w in bayes_action_weights]

    if prune_vocab_dir is not None:
        emb_np = np.array(raw["model.embed_tokens.weight"].astype(mx.float32))
        pruned_np, dst_vocab, dst_vocab_p, dst_merges_p = prune_embeddings_lossless(
            emb_np, src_dir, prune_vocab_dir
        )
        raw["model.embed_tokens.weight"] = mx.array(pruned_np, dtype=mx.bfloat16)
        cfg["vocab_size"] = len(dst_vocab)
        shutil.copy2(dst_vocab_p, out_dir / "vocab.json")
        shutil.copy2(dst_merges_p, out_dir / "merges.txt")
    else:
        for fn in ("vocab.json", "merges.txt", "tokenizer_config.json"):
            p = src_dir / fn
            if p.is_file():
                shutil.copy2(p, out_dir / fn)

    out_tensors: Dict[str, mx.array] = {}
    quantized_count = 0
    for k, v in raw.items():
        v_bf16 = v.astype(mx.bfloat16)
        is_embed = k == "model.embed_tokens.weight"
        is_layer_lin = (
            k.startswith("model.layers.")
            and k.endswith(".weight")
            and "norm" not in k
            and v_bf16.ndim == 2
        )
        if is_embed:
            q_w, q_s, q_b = mx.quantize(v_bf16, group_size=group_size, bits=embed_bits)
            out_tensors[k] = q_w
            out_tensors[k.replace(".weight", ".scales")] = q_s.astype(mx.bfloat16)
            out_tensors[k.replace(".weight", ".biases")] = q_b.astype(mx.bfloat16)
            quantized_count += 1
        elif is_layer_lin:
            q_w, q_s, q_b = mx.quantize(v_bf16, group_size=group_size, bits=bits)
            out_tensors[k] = q_w
            out_tensors[k.replace(".weight", ".scales")] = q_s.astype(mx.bfloat16)
            out_tensors[k.replace(".weight", ".biases")] = q_b.astype(mx.bfloat16)
            quantized_count += 1
        else:
            # Norms and compact MLP/bilinear heads stay unquantized in BF16 (matches A100 range!).
            out_tensors[k] = v_bf16

    mx.eval(*out_tensors.values())
    for k, arr in out_tensors.items():
        if arr.dtype in (mx.float16, mx.bfloat16, mx.float32):
            bad = int(mx.sum(mx.isnan(arr) | mx.isinf(arr)).item())
            assert bad == 0, f"FATAL: NaN/Inf detected in quantized tensor {k}!"

    mx.save_safetensors(str(out_dir / "model.safetensors"), out_tensors)
    cfg["quantization"] = {
        "bits": bits,
        "group_size": group_size,
        "embed_bits": embed_bits,
        "embed_group_size": group_size,
        "dtype": "bfloat16",
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if version:
        (out_dir / "version.json").write_text(json.dumps({"version": version}) + "\n", encoding="utf-8")

    sz_mb = (out_dir / "model.safetensors").stat().st_size / (1024 * 1024)
    print(
        f"[Quantize EditTagger OK] out={out_dir} quantized_tensors={quantized_count} "
        f"vocab={cfg['vocab_size']} model_size={sz_mb:.2f} MB dtype=bfloat16",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--embed-bits", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--prune-vocab-dir", type=pathlib.Path, default=None)
    ap.add_argument("--version", type=str, default=None)
    ap.add_argument("--bayes-action-weights", type=str, default=None, help="Comma-separated 4 training weights for exact -ln(w) prior-shift correction")
    args = ap.parse_args()
    baw = [float(x) for x in args.bayes_action_weights.split(",")] if args.bayes_action_weights else None
    quantize_edit_tagger(
        src_dir=args.src,
        out_dir=args.out,
        bits=args.bits,
        group_size=args.group_size,
        embed_bits=args.embed_bits,
        prune_vocab_dir=args.prune_vocab_dir,
        version=args.version,
        bayes_action_weights=baw,
    )


if __name__ == "__main__":
    main()
