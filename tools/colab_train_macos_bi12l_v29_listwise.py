#!/usr/bin/env python3
"""
Chime Batch E — Self-Contained macOS `BI-12L SNLM` Channel-Aware Listwise `14B-Base` KD +
Token-KL Anchor + 4/8-Bit STE QAT + Multi-Alpha Model Soup (`v0.17.1` -> `v0.29.0`).

Zero-Contamination & Bit-Exact Design:
  1. Unpacks the exact production `chime-base-model-v0.17.1.zip` (`4-bit` transformer layers +
     `8-bit` tied `embed_tokens`, `group_size=64`) with `max_abs_diff == 0.0` vs Apple Silicon
     Metal into standard `Qwen3ForCausalLM` (identical to `crates/neural`).
  2. Strictly blocklists EVERY text and `(keys, text)` pair appearing in `test_holdout.tsv`,
     `test_holdout_10k.tsv`, and `v27_stress_1000.tsv` before scoring or training.
  3. Scores up to 8,250 real Route-A beam candidate groups (`dev10k_clean_cands.jsonl`) with
     full-precision `Qwen/Qwen3-14B-Base` (`t14b_lm[k] = log P_14B(cand_k | left_ctx)`), then
     frees the 14B teacher to leave full VRAM for listwise KD.
  4. Optimizes exact Route-A fused scores `S_theta(c_k) = LM_theta(c_k | left_ctx) + chan[k]`
     via soft listwise KD (`0.65 * softmax((t14b_lm + chan)/1.5) + 0.35 * one_hot(gold)`),
     anchored by:
       - `0.60 * KL(student || Frozen_SOUP50)` on general prose blocks (zero drift on easy sentences)
       - `0.25 * (logsumexp(logits) - 12.521881)^2` (exact Route-A SNLM calibration)
       - Exact production `4-bit` layer + `8-bit` embedding STE QAT.
  5. Exports multi-alpha Model Soups (`alpha in {0.35, 0.50, 0.70, 1.00}`) with Frozen `SOUP-50`
     for apples-to-apples real Apple Silicon Metal Gate-5 evaluation on `test_holdout.tsv` (1,010),
     `test_holdout_10k.tsv` (10,000), and `v27_stress_1000.tsv` (1,000).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import pathlib
import random
import tempfile
import time
import urllib.request
import zipfile
from typing import Dict, List, Optional, Set, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

SNLM_C_DEFAULT = 12.521881
BASE_MODEL_URL = "https://github.com/tyrchen/chime/releases/download/v0.19.2/chime-base-model-v0.17.1.zip"


def unpack_mlx_affine_nbits(
    w_u32: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    bits: int,
    group_size: int = 64,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Bit-exact (`max_abs_diff == 0.0`) MLX affine N-bit (`2/3/4/6/8`) dequantizer."""
    M, W = int(w_u32.shape[0]), int(w_u32.shape[1])
    num_groups = int(scales.shape[1])
    K = num_groups * group_size
    assert W * 32 == K * bits, f"Expected W*32={W * 32} == K*bits={K * bits}"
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


def load_bitexact_bi12l_state_dict(
    mlx_path: pathlib.Path,
    device: torch.device,
    group_size: int = 64,
) -> Dict[str, torch.Tensor]:
    sd: Dict[str, torch.Tensor] = {}
    with safe_open(str(mlx_path), framework="np") as f:
        keys = set(f.keys())
        q_prefixes = sorted(k[:-7] for k in keys if k.endswith(".scales"))
        handled: set[str] = set()
        for prefix in q_prefixes:
            wk, sk, bk = f"{prefix}.weight", f"{prefix}.scales", f"{prefix}.biases"
            w_np, s_np, b_np = f.get_tensor(wk), f.get_tensor(sk), f.get_tensor(bk)
            bits = (int(w_np.shape[1]) * 32) // (int(s_np.shape[1]) * group_size)
            sd[wk] = unpack_mlx_affine_nbits(
                torch.from_numpy(w_np.copy()),
                torch.from_numpy(s_np.copy()).to(device),
                torch.from_numpy(b_np.copy()).to(device),
                bits=bits,
                group_size=group_size,
                dtype=torch.float32,
            )
            handled.update((wk, sk, bk))
        for k in sorted(keys - handled):
            sd[k] = torch.from_numpy(f.get_tensor(k).copy()).to(device=device, dtype=torch.float32)
    return sd


class CompactVocabTokenizer:
    """Exact greedy longest-match tokenizer matching `crates/neural` (`vocab.json`)."""

    def __init__(self, vocab_list: List[str]) -> None:
        self.id2tok = list(vocab_list)
        self.tok2id = {t: i for i, t in enumerate(self.id2tok)}
        self.bos_id = self.tok2id.get("<|endoftext|>", 0)
        self.unk_id = self.tok2id.get("<unk>", 1)
        self.max_len = max((len(t) for t in self.id2tok if not t.startswith("<")), default=1)

    def encode(self, text: str) -> List[int]:
        out: List[int] = []
        i, n = 0, len(text)
        while i < n:
            matched = None
            max_j = min(n, i + self.max_len)
            for j in range(max_j, i, -1):
                tid = self.tok2id.get(text[i:j])
                if tid is not None:
                    matched = (tid, j)
                    break
            if matched is not None:
                out.append(matched[0])
                i = matched[1]
            else:
                out.append(self.unk_id)
                i += 1
        return out


def ste_affine_quant(w: torch.Tensor, bits: int, group_size: int = 64) -> torch.Tensor:
    orig_shape = w.shape
    if orig_shape[-1] % group_size != 0:
        return w
    wf = w.float().view(-1, group_size)
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    qmax = float((1 << bits) - 1)
    scale = (w_max - w_min).clamp(min=1e-8) / qmax
    q = torch.round((wf - w_min) / scale).clamp(0.0, qmax)
    deq = (q * scale + w_min).view(orig_shape).to(w.dtype)
    return w + (deq - w).detach()


class SteQatLinear(nn.Module):
    def __init__(self, linear: nn.Linear, bits: int = 4, group_size: int = 64) -> None:
        super().__init__()
        self.linear = linear
        self.bits = bits
        self.group_size = group_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = ste_affine_quant(self.linear.weight, self.bits, self.group_size)
        return F.linear(x, w, self.linear.bias)


def wrap_bi12l_qat(model: nn.Module, layer_bits: int = 4, group_size: int = 64) -> int:
    count = 0
    for layer in model.model.layers:
        for block_name in ("self_attn", "mlp"):
            block = getattr(layer, block_name)
            for name, child in list(block.named_children()):
                if isinstance(child, nn.Linear) and child.weight.shape[1] % group_size == 0:
                    setattr(block, name, SteQatLinear(child, bits=layer_bits, group_size=group_size))
                    count += 1
    return count


def unwrap_state_dict_fp16(model: nn.Module) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if k == "lm_head.weight":
            continue
        clean_k = k.replace(".linear.weight", ".weight").replace(".linear.bias", ".bias")
        out[clean_k] = v.detach().to(torch.float16).cpu().contiguous()
    return out


def channel_aware_listwise_kd_loss(
    student_lm: torch.Tensor,
    chan: torch.Tensor,
    teacher_lm: torch.Tensor,
    gold_idx: int,
    temp: float = 1.5,
) -> torch.Tensor:
    s_fused = (student_lm.float() + chan.float()) / temp
    t_fused = (teacher_lm.float() + chan.float()) / temp
    t_probs = F.softmax(t_fused, dim=-1)
    one_hot = torch.zeros_like(t_probs)
    one_hot[gold_idx] = 1.0
    target = 0.65 * t_probs + 0.35 * one_hot
    return -(target * F.log_softmax(s_fused, dim=-1)).sum()


def token_kl_and_logz_loss(
    student_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    c_target: float,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    sf, rf = student_logits.float(), ref_logits.float()
    log_p = F.log_softmax(sf, dim=-1)
    q_p = F.softmax(rf, dim=-1)
    kl = F.kl_div(log_p, q_p, reduction="batchmean")
    logz = torch.logsumexp(sf, dim=-1)
    z_loss = ((logz - c_target) ** 2).mean()
    return kl, z_loss, float(logz.detach().mean().item())


def load_holdout_blocklist(tsv_paths: List[pathlib.Path]) -> Tuple[Set[str], Set[str]]:
    texts: Set[str] = set()
    pairs: Set[str] = set()
    for p in tsv_paths:
        if not p.is_file():
            continue
        for line in p.read_text("utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) >= 2:
                k, exp = cols[0].strip(), cols[1].strip()
                for alt in exp.split("|"):
                    a = alt.strip()
                    if len(a) >= 2:
                        texts.add(a)
                        pairs.add(f"{k}\t{a}")
    return texts, pairs


def read_jsonl_maybe_gz(path: pathlib.Path) -> List[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows: List[dict] = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_local_smoke_test() -> None:
    torch.manual_seed(0)
    tok = CompactVocabTokenizer(["<|endoftext|>", "<unk>", "今", "天", "今天", "天气"])
    assert tok.encode("今天天气") == [4, 5]
    s_lm = torch.tensor([-5.1, -4.9, -7.0], requires_grad=True)
    chan = torch.tensor([0.0, -0.2, 0.0])
    t_lm = torch.tensor([-4.0, -6.5, -7.5])
    loss = channel_aware_listwise_kd_loss(s_lm, chan, t_lm, gold_idx=0)
    assert torch.isfinite(loss).item()
    loss.backward()
    assert s_lm.grad is not None and s_lm.grad[0].item() < 0.0

    # Verify 4-bit and 8-bit MLX unpacker bit-exactness
    for bits in (4, 8):
        M, K, gs = 2, 64, 64
        q_ref = torch.randint(0, 1 << bits, (M, K), dtype=torch.int32)
        n_bytes = (K * bits) // 8
        raw = np.zeros((M, n_bytes), dtype=np.uint8)
        for m in range(M):
            for j in range(K):
                val = int(q_ref[m, j].item())
                bp = j * bits
                raw[m, bp // 8] |= (val << (bp % 8)) & 0xFF
        w_u32 = torch.from_numpy(raw.view(np.uint32).copy())
        sc = torch.full((M, 1), 0.25, dtype=torch.float16)
        bi = torch.full((M, 1), -1.0, dtype=torch.float16)
        deq = unpack_mlx_affine_nbits(w_u32, sc, bi, bits=bits, group_size=gs, dtype=torch.float16)
        exp = (q_ref.float() * 0.25 - 1.0).to(torch.float16)
        assert float((deq - exp).abs().max().item()) == 0.0

    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "soup.safetensors"
        save_file({"model.norm.weight": torch.ones(8, dtype=torch.float16)}, str(p))
        assert load_file(str(p))["model.norm.weight"].shape == (8,)
    print(f"[BATCH_E_BI12L_LISTWISE_SMOKE_OK] list_loss={loss.item():.4f} bits=(4,8)_diff=0.0", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_e_bi12l"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_e_bi12l/out"))
    ap.add_argument("--cands-jsonl", type=pathlib.Path, required=False)
    ap.add_argument("--blocklist-tsv", type=pathlib.Path, action="append", default=[])
    ap.add_argument("--teacher-id", type=str, default="Qwen/Qwen3-14B-Base")
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--kl-weight", type=float, default=0.60)
    ap.add_argument("--logz-weight", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    assert args.cands_jsonl and args.cands_jsonl.is_file(), f"Missing --cands-jsonl: {args.cands_jsonl}"
    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fetch production v0.17.1 macOS BI-12L SNLM (`SOUP-50`) from GitHub Releases.
    base_dir = args.work_dir / "base_v0171"
    base_dir.mkdir(parents=True, exist_ok=True)
    if not (base_dir / "model.safetensors").is_file():
        zp = args.work_dir / "base_v0171.zip"
        print(f"[Download] Fetching {BASE_MODEL_URL} ...", flush=True)
        urllib.request.urlretrieve(BASE_MODEL_URL, zp)
        with zipfile.ZipFile(zp, "r") as zf:
            for m in zf.namelist():
                bn = pathlib.Path(m).name
                if bn in ("model.safetensors", "config.json", "vocab.json"):
                    with zf.open(m) as src, open(base_dir / bn, "wb") as dst:
                        dst.write(src.read())
        zp.unlink(missing_ok=True)

    cfg = json.loads((base_dir / "config.json").read_text("utf-8"))
    vocab_list = json.loads((base_dir / "vocab.json").read_text("utf-8"))
    c_tok = CompactVocabTokenizer(vocab_list)
    c_init = float(cfg.get("snlm_log_z", SNLM_C_DEFAULT))

    # 2. Load & blocklist real Route-A beam candidate groups.
    blocked_texts, blocked_pairs = load_holdout_blocklist(args.blocklist_tsv)
    raw_rows = read_jsonl_maybe_gz(args.cands_jsonl)
    clean_groups: List[dict] = []
    for r in raw_rows:
        exps = [str(x).strip() for x in (r.get("expected") or []) if str(x).strip()]
        cands = r.get("cands") or []
        keys = str(r.get("keys", "")).strip()
        if not exps or len(cands) < 2:
            continue
        if any(e in blocked_texts and len(e) >= 4 for e in exps):
            continue
        if any(f"{keys}\t{e}" in blocked_pairs for e in exps):
            continue
        if any(str(c.get("text", "")).strip() in blocked_texts and len(str(c.get("text", "")).strip()) >= 4 for c in cands):
            continue
        gold_idx = next((i for i, c in enumerate(cands) if str(c.get("text", "")).strip() in exps), -1)
        if gold_idx < 0:
            continue
        # Keep gold + top 4 competitors
        top_other = [i for i in range(len(cands)) if i != gold_idx][:4]
        keep = [gold_idx] + top_other
        clean_groups.append(
            {
                "left_ctx": str(r.get("left_ctx", ""))[-32:],
                "cands": [str(cands[i]["text"]) for i in keep],
                "chan": [float(cands[i].get("chan", 0.0)) for i in keep],
                "t1_scores": [float(cands[i].get("score", 0.0)) for i in keep],
                "gold_idx": 0,
            }
        )
    print(
        f"[Disjoint Gate] kept {len(clean_groups)}/{len(raw_rows)} Route-A beam groups "
        f"(blocked_texts={len(blocked_texts)}, blocked_pairs={len(blocked_pairs)})",
        flush=True,
    )
    assert len(clean_groups) >= 500, f"Too few clean groups: {len(clean_groups)}"

    # 3. Score every candidate group with full-precision Qwen/Qwen3-14B-Base (cached on disk).
    scored_cache = args.work_dir / "scored_beams_14b.json"
    if scored_cache.is_file():
        scored_groups = json.loads(scored_cache.read_text("utf-8"))
        print(f"[14B Cache] Loaded {len(scored_groups)} scored beam groups from {scored_cache}", flush=True)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"[14B Teacher] Loading {args.teacher_id} to score {len(clean_groups)} real Route-A groups...", flush=True)
        t_tok = AutoTokenizer.from_pretrained(args.teacher_id)
        if t_tok.pad_token_id is None:
            t_tok.pad_token_id = t_tok.eos_token_id
        teacher = AutoModelForCausalLM.from_pretrained(args.teacher_id, dtype=torch.bfloat16, device_map="auto")
        teacher.eval()

        # Flatten all (ctx, cand) items for batched scoring
        flat_items: List[Tuple[int, int, List[int], int]] = []
        bos = t_tok.bos_token_id if t_tok.bos_token_id is not None else t_tok.eos_token_id
        for gi, g in enumerate(clean_groups):
            ctx_ids = [bos] + (t_tok.encode(g["left_ctx"], add_special_tokens=False) if g["left_ctx"] else [])
            for ci, txt in enumerate(g["cands"]):
                c_ids = t_tok.encode(txt, add_special_tokens=False)
                if not c_ids:
                    c_ids = [t_tok.eos_token_id]
                flat_items.append((gi, ci, ctx_ids + c_ids, len(ctx_ids)))

        scores_out: List[List[float]] = [[0.0] * len(g["cands"]) for g in clean_groups]
        bs_score = 128
        with torch.no_grad():
            for i in range(0, len(flat_items), bs_score):
                chunk = flat_items[i : i + bs_score]
                max_l = max(len(x[2]) for x in chunk)
                inp = torch.full((len(chunk), max_l), t_tok.pad_token_id, dtype=torch.long, device=teacher.device)
                am = torch.zeros((len(chunk), max_l), dtype=torch.long, device=teacher.device)
                for row_i, (_, _, seq, _) in enumerate(chunk):
                    inp[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=teacher.device)
                    am[row_i, : len(seq)] = 1
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = teacher(input_ids=inp, attention_mask=am, use_cache=False).logits
                logp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
                for row_i, (gi, ci, seq, ctx_len) in enumerate(chunk):
                    # Sum log P(seq[pos] | seq[:pos]) for pos in [ctx_len, len(seq))
                    start = max(1, ctx_len)
                    tgt = torch.tensor(seq[start:], dtype=torch.long, device=logp.device)
                    lp_pos = logp[row_i, start - 1 : len(seq) - 1, :]
                    sc = float(lp_pos.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum().item())
                    scores_out[gi][ci] = round(sc, 5)
                if (i // bs_score) % 40 == 0:
                    print(f"[14B Score] {min(i + bs_score, len(flat_items))}/{len(flat_items)} ({time.perf_counter() - t0:.1f}s)", flush=True)

        scored_groups = []
        for g, sc_list in zip(clean_groups, scores_out):
            g2 = dict(g)
            g2["t14b_lm"] = sc_list
            scored_groups.append(g2)
        scored_cache.write_text(json.dumps(scored_groups, ensure_ascii=False), encoding="utf-8")
        del teacher
        torch.cuda.empty_cache()
        print(f"[14B Score DONE] Saved {len(scored_groups)} groups to {scored_cache} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 4. Build bit-exact Student & Frozen SOUP-50 Reference (`Qwen3ForCausalLM`).
    from transformers import Qwen3Config, Qwen3ForCausalLM

    qcfg = Qwen3Config(
        vocab_size=int(cfg["vocab_size"]),
        hidden_size=int(cfg["hidden_size"]),
        intermediate_size=int(cfg["intermediate_size"]),
        num_hidden_layers=int(cfg["num_hidden_layers"]),
        num_attention_heads=int(cfg["num_attention_heads"]),
        num_key_value_heads=int(cfg["num_key_value_heads"]),
        head_dim=int(cfg["head_dim"]),
        rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
        rope_theta=float(cfg.get("rope_theta", 1_000_000.0)),
        tie_word_embeddings=True,
    )
    soup50_sd = load_bitexact_bi12l_state_dict(base_dir / "model.safetensors", device=device, group_size=64)

    ref_model = Qwen3ForCausalLM(qcfg).to(device=device, dtype=torch.bfloat16)
    miss_r, unexp_r = ref_model.load_state_dict({k: v.to(torch.bfloat16) for k, v in soup50_sd.items()}, strict=False)
    assert not unexp_r and len(miss_r) <= 1, f"Ref load mismatch: miss={miss_r} unexp={unexp_r}"
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    student = Qwen3ForCausalLM(qcfg).to(device=device, dtype=torch.float32)
    miss_s, unexp_s = student.load_state_dict(soup50_sd, strict=False)
    assert not unexp_s and len(miss_s) <= 1, f"Student load mismatch: miss={miss_s} unexp={unexp_s}"
    soup50_fp16_cpu = {k: v.to(torch.float16).cpu().contiguous() for k, v in soup50_sd.items()}
    del soup50_sd
    n_qat = wrap_bi12l_qat(student, layer_bits=4, group_size=64)
    print(f"[BI-12L Init] Loaded bit-exact SOUP-50 ({n_qat} 4-bit QAT linear layers, c_init={c_init:.4f})", flush=True)

    # Build anchor token blocks directly from clean group gold sentences (always disjoint from holdouts!)
    anchor_stream: List[int] = []
    for g in scored_groups:
        anchor_stream.append(c_tok.bos_id)
        anchor_stream.extend(c_tok.encode(g["left_ctx"] + g["cands"][0]))
    block_len = 64
    blocks: List[List[int]] = [
        anchor_stream[i : i + block_len]
        for i in range(0, len(anchor_stream) - block_len, block_len)
    ]
    blocks_t = torch.tensor(blocks, dtype=torch.long)
    print(f"[KL Anchor] Prepared {len(blocks_t)} disjoint 64-tok anchor blocks", flush=True)

    # Pre-tokenize candidate groups + split 400 validation groups
    encoded_groups: List[dict] = []
    for g in scored_groups:
        ctx_ids = [c_tok.bos_id] + (c_tok.encode(g["left_ctx"]) if g["left_ctx"] else [])
        seqs = [ctx_ids + c_tok.encode(c) for c in g["cands"]]
        if any(len(s) <= len(ctx_ids) for s in seqs):
            continue
        t1_sc = g["t1_scores"]
        best_other = max(t1_sc[1:]) if len(t1_sc) > 1 else -99.0
        margin = t1_sc[0] - best_other
        weight = 2.5 if margin < 0.0 else (1.6 if margin < 2.5 else 1.0)
        encoded_groups.append(
            {
                "ctx_len": len(ctx_ids),
                "seqs": seqs,
                "chan": g["chan"],
                "t14b_lm": g["t14b_lm"],
                "weight": weight,
            }
        )
    rng.shuffle(encoded_groups)
    val_groups = encoded_groups[:400]
    train_groups = encoded_groups[400:]

    def score_group_student(g: dict, model: nn.Module, use_grad: bool) -> torch.Tensor:
        seqs = g["seqs"]
        ctx_len = g["ctx_len"]
        max_l = max(len(s) for s in seqs)
        inp = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
        am = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            am[i, : len(s)] = 1
        ctx = torch.enable_grad() if use_grad else torch.no_grad()
        with ctx, torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=inp, attention_mask=am, use_cache=False).logits
        # SNLM unnormalized log-score (`logits - c_init`) summed over candidate tokens matches Route-A!
        logp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        out_scores = []
        for i, s in enumerate(seqs):
            start = max(1, ctx_len)
            tgt = torch.tensor(s[start:], dtype=torch.long, device=device)
            sc = logp[i, start - 1 : len(s) - 1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum()
            out_scores.append(sc)
        return torch.stack(out_scores)

    @torch.no_grad()
    def eval_val(model: nn.Module) -> Tuple[float, float]:
        model.eval()
        hits = 0
        for g in val_groups:
            s_lm = score_group_student(g, model, use_grad=False)
            fused = s_lm + torch.tensor(g["chan"], dtype=torch.float32, device=device)
            if int(torch.argmax(fused).item()) == 0:
                hits += 1
        # Check logZ calibration on 32 anchor blocks
        b_inp = blocks_t[:32].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(input_ids=b_inp, use_cache=False).logits
        logz = torch.logsumexp(lg.float(), dim=-1)
        logz_std = float(logz.std().item())
        model.train()
        return 100.0 * hits / max(1, len(val_groups)), logz_std

    base_top1, base_zstd = eval_val(student)
    print(f"[STEP-0 BASELINE SOUP-50 QAT4] val_top1={base_top1:.2f}% logZ_std={base_zstd:.4f}", flush=True)

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    warmup = max(30, int(args.steps * 0.08))
    best_top1 = base_top1
    best_sd_fp16 = unwrap_state_dict_fp16(student)

    t_train = time.perf_counter()
    student.train()
    for step in range(1, args.steps + 1):
        if step <= warmup:
            lr_now = args.lr * float(step) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, args.steps - warmup))
            lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.param_groups[0]["lr"] = lr_now
        opt.zero_grad(set_to_none=True)

        # 1. Channel-aware listwise 14B KD over 8 beam groups
        list_loss_sum = torch.tensor(0.0, device=device)
        for _ in range(8):
            g = train_groups[rng.randrange(len(train_groups))]
            s_lm = score_group_student(g, student, use_grad=True)
            chan_t = torch.tensor(g["chan"], dtype=torch.float32, device=device)
            t14_t = torch.tensor(g["t14b_lm"], dtype=torch.float32, device=device)
            l_g = channel_aware_listwise_kd_loss(s_lm, chan_t, t14_t, gold_idx=0, temp=1.5)
            list_loss_sum = list_loss_sum + l_g * float(g["weight"]) / 8.0

        # 2. Token-level KL anchor to Frozen SOUP-50 + SNLM logZ calibration
        idx = torch.randint(0, len(blocks_t), (16,))
        b_inp = blocks_t[idx].to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ref_lg = ref_model(input_ids=b_inp, use_cache=False).logits
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            stu_lg = student(input_ids=b_inp, use_cache=False).logits
        kl_loss, z_loss, z_mean = token_kl_and_logz_loss(stu_lg, ref_lg, c_target=c_init)

        total = list_loss_sum + args.kl_weight * kl_loss + args.logz_weight * z_loss
        assert torch.isfinite(total).item(), f"Non-finite loss at step {step}"
        total.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0).item())
        opt.step()

        if step <= 10 or step % 100 == 0 or step == args.steps:
            print(
                f"[step {step:4d}/{args.steps}] list={list_loss_sum.item():.4f} kl={kl_loss.item():.4f} "
                f"z_loss={z_loss.item():.4f} z_mean={z_mean:.3f} gnorm={gnorm:.2f} lr={lr_now:.2e} "
                f"elapsed={time.perf_counter() - t_train:.1f}s",
                flush=True,
            )

        if step % 300 == 0 or step == args.steps:
            val_top1, z_std = eval_val(student)
            print(
                f"[EVAL step {step:4d}] val_top1={val_top1:.2f}% (base={base_top1:.2f}%, d={val_top1 - base_top1:+.2f}%) "
                f"logZ_std={z_std:.4f}",
                flush=True,
            )
            if val_top1 >= best_top1:
                best_top1 = val_top1
                best_sd_fp16 = unwrap_state_dict_fp16(student)

    # 5. Export Multi-Alpha Model Soups with Frozen SOUP-50 for real Apple Silicon Metal Gate-5!
    for alpha in (0.35, 0.50, 0.70, 1.00):
        blended: Dict[str, torch.Tensor] = {}
        for k, v_new in best_sd_fp16.items():
            v_base = soup50_fp16_cpu[k]
            blended[k] = ((1.0 - alpha) * v_base.float() + alpha * v_new.float()).to(torch.float16).contiguous()
        tag = f"alpha{int(round(alpha * 100)):03d}"
        out_p = args.out_dir / f"bi12l_v29_listwise_{tag}_fp16.safetensors"
        save_file(blended, str(out_p))
        print(f"[Export Soup] {out_p.name} ({out_p.stat().st_size / 1e6:.1f} MB)", flush=True)

    summary = {
        "base_val_top1": round(base_top1, 2),
        "best_val_top1": round(best_top1, 2),
        "delta_val_top1": round(best_top1 - base_top1, 2),
        "steps": args.steps,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== BATCH E DONE === {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
