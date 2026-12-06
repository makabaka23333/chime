#!/usr/bin/env python3
"""
Persistent NDJSON stdio CoreML ANE scoring server for `chime bench --external-reranker`
(`make gate-ios-ane` / `RES-150 Wave 11` mid-sentence ANE beam guidance evaluation).

Protocol (1 JSON line per request):
  stdin:  {"left_ctx": "...", "cands": ["...", ...]}
  stdout: {"scores": [float, ...], "ane_ms": float}
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Dict, List

import coremltools as ct
import numpy as np


def load_vocab(vocab_path: pathlib.Path) -> tuple[Dict[str, int], int, int, int]:
    raw = json.loads(vocab_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        tok_to_id = {t: i for i, t in enumerate(raw)}
    elif isinstance(raw, dict) and "tokens" in raw and isinstance(raw["tokens"], list):
        tok_to_id = {t: i for i, t in enumerate(raw["tokens"])}
    else:
        tok_to_id = {str(k): int(v) for k, v in raw.items()}
    bos_id = tok_to_id.get("<|endoftext|>", tok_to_id.get("<bos>", 1))
    unk_id = tok_to_id.get("<unk>", 0)
    max_tok_len = max((len(k) for k in tok_to_id if not k.startswith("<|")), default=4)
    return tok_to_id, bos_id, unk_id, max_tok_len


def encode_greedy(text: str, tok_to_id: Dict[str, int], unk_id: int, max_tok_len: int) -> List[int]:
    ids: List[int] = []
    i, n = 0, len(text)
    while i < n:
        hit = None
        for length in range(min(max_tok_len, n - i), 0, -1):
            sub = text[i : i + length]
            tid = tok_to_id.get(sub)
            if tid is not None:
                hit = tid
                i += length
                break
        if hit is None:
            ids.append(unk_id)
            i += 1
        else:
            ids.append(hit)
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=pathlib.Path, required=True)
    ap.add_argument("--scale", type=float, default=0.40, help="Additive scale applied to ANE log-prob sum")
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--seq-len", type=int, default=48)
    args = ap.parse_args()

    model = ct.models.CompiledMLModel(
        str(args.model_dir / "ChimeIOS4L.mlmodelc"),
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    tok_to_id, bos_id, unk_id, max_tok_len = load_vocab(args.model_dir / "vocab.json")
    bsz = int(args.batch_size)
    tlen = int(args.seq_len)
    out_key: str | None = None

    def score_chunk(ctx_ids: List[int], chunk: List[str]) -> tuple[List[float], float]:
        nonlocal out_key
        arr = np.full((bsz, tlen), bos_id, dtype=np.int32)
        spans: List[tuple[int, int]] = []
        max_c = tlen - 1 - len(ctx_ids)
        for ri, txt in enumerate(chunk[:bsz]):
            ci = encode_greedy(txt, tok_to_id, unk_id, max_tok_len)[:max_c]
            seq = [bos_id] + ctx_ids + ci
            arr[ri, : len(seq)] = seq
            spans.append((len(ctx_ids), len(ctx_ids) + len(ci)))
        t0 = time.perf_counter()
        pred = model.predict({"input_ids": arr})
        ms = (time.perf_counter() - t0) * 1000.0
        if out_key is None:
            out_key = next(iter(pred.keys()))
        out = pred[out_key]
        res: List[float] = []
        for ri, (s0, s1) in enumerate(spans):
            if s1 > s0:
                res.append(float(out[ri, s0:s1].sum()) * args.scale)
            else:
                res.append(-1e4)
        return res, ms

    # Warm up ANE before entering stdin loop.
    score_chunk([], ["今天天气真不错"] * bsz)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        left_ctx = str(req.get("left_ctx", ""))
        cands = [str(c) for c in req.get("cands", [])]
        ctx_ids = encode_greedy(left_ctx, tok_to_id, unk_id, max_tok_len)[-16:] if left_ctx else []
        scores: List[float] = []
        total_ms = 0.0
        for st in range(0, len(cands), bsz):
            ch = cands[st : st + bsz]
            sc, ms = score_chunk(ctx_ids, ch)
            scores.extend(sc[: len(ch)])
            total_ms += ms
        sys.stdout.write(json.dumps({"scores": scores, "ane_ms": round(total_ms, 3)}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
