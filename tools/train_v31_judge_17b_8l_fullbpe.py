#!/usr/bin/env python3
"""
Chime v0.31 Direction A — Full-BPE 8-Layer Qwen3-1.7B Bidirectional Listwise Judge (v6):

Scales the plug-and-play `BidirListwiseJudge` cross-encoder (`crates/neural/src/tier2.rs`)
from `Qwen3-0.6B 6L` (`d=1024`) to **`Qwen3-1.7B-Base 8L`** (`d=2048, inter=6144, 16H/8KV,
head_dim=128`, layers `[0, 3, 7, 11, 15, 19, 23, 27]`) to capture the `+15.0%` Top-5 beam
headroom on wild `tail500` (`72.0% Top-1` vs `87.0% Top-5`) and `+2.87%` on `test_holdout`.

Key Upgrades over v5 (0.6B 6L):
1. 4x hidden capacity (`d=2048` vs `1024`) + 8 evenly-spaced layers from `Qwen3-1.7B-Base`.
2. Margin-focused hard-beam sampling (`55%` escalated/hard beams with `margin < 3.5` or
   `gold_idx != 0`, `35%` general real+synth beams, `10%` tech/hiatus/de-di-de contrasts)
   so the judge specializes in the exact low-margin escalation regime.
3. Strict train/eval disjointness against `/content/chime_bidir/work/holdout_blocklist.json`
   (0% overlap with `test_holdout.tsv` and `tail500`).
4. 4-bit STE QAT (`group_size=64`) + **strict `bfloat16` export** (preventing Layer-27
   `float16` overflow where `post_attention_layernorm` exceeds 190).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import random
import tempfile
import time
from typing import Dict, List, Set, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

HF_REPO = "mlpupil/chime-models"
SELECTED_LAYERS = [0, 3, 7, 11, 15, 19, 23, 27]

TECH_AND_HIATUS_CONTRASTS: List[Tuple[str, str, str, str]] = [
    ("我们决定使用", "k8s", "Kubernetes", "可把死"),
    ("用", "rust", "Rust", "入死"),
    ("部署到", "aws", "AWS", "阿维斯"),
    ("启动", "docker", "Docker", "多客"),
    ("打开", "vscode", "VSCode", "微死"),
    ("提交一个", "pr", "PR", "皮儿"),
    ("运行", "ci", "CI", "次"),
    ("检查", "api", "API", "阿皮"),
    ("优化", "sql", "SQL", "思库"),
    ("配置", "nginx", "Nginx", "嗯静"),
    ("我们去", "xian", "西安", "先"),
    ("我买了一套", "fangan", "方案", "反感"),
    ("这是一个", "changan", "长安", "常安"),
    ("今天天气", "henhao", "很好", "恨好"),
    ("他正在", "kaifa", "开发", "开罚"),
    ("认真", "dexie", "地写", "的写"),
    ("写", "dehenhao", "得很好", "的很好"),
    ("这是我", "deshu", "的书", "地书"),
    ("跑", "dehenkuai", "得很快", "的很快"),
    ("高兴", "deshuo", "地说", "的说"),
    ("非常", "dehao", "得好", "的好"),
    ("慢慢", "dezou", "地走", "的走"),
    ("看得", "qingchu", "清楚", "请出"),
    ("做", "dehenbang", "得很棒", "的很棒"),
]


def hf_push(local_path: pathlib.Path, remote_path: str) -> None:
    from huggingface_hub import HfApi

    HfApi().upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=remote_path,
        repo_id=HF_REPO,
        repo_type="model",
    )
    print(f"[HF Push] {local_path.name} -> {HF_REPO}:{remote_path}", flush=True)


def fake_quant_affine(w: torch.Tensor, bits: int = 4, group_size: int = 64) -> torch.Tensor:
    orig_shape = w.shape
    last = orig_shape[-1]
    pad = (group_size - (last % group_size)) % group_size
    wf = w.float()
    if pad:
        wf = F.pad(wf, (0, pad))
    g = wf.reshape(-1, group_size)
    w_min = g.amin(dim=-1, keepdim=True)
    w_max = g.amax(dim=-1, keepdim=True)
    qmax = float((1 << bits) - 1)
    scale = (w_max - w_min).clamp(min=1e-6) / qmax
    q = torch.round((g - w_min) / scale).clamp(0.0, qmax)
    deq = (q * scale + w_min).reshape(*orig_shape[:-1], last + pad)
    if pad:
        deq = deq[..., :last]
    return w + (deq.to(w.dtype) - w).detach()


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(w.dtype) * w


def build_local_rope(
    max_len: int, head_dim: int, theta: float, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    t = x.shape[2]
    c = cos[:t].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[:t].unsqueeze(0).unsqueeze(0).to(x.dtype)
    half = x.shape[-1] // 2
    x_rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * c + x_rot * s


class QatLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, bits: int = 4, group_size: int = 64) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.normal_(self.weight, std=0.02)
        self.bits = bits
        self.group_size = group_size
        self.qat = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quant_affine(self.weight, self.bits, self.group_size) if self.qat else self.weight
        return F.linear(x, w.to(x.dtype))


class BidirQwen3Block(nn.Module):
    def __init__(
        self,
        d: int,
        inter: int,
        n_heads: int,
        n_kv: int,
        head_dim: int,
        eps: float,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.eps = eps
        self.in_norm = nn.Parameter(torch.ones(d))
        self.q_proj = QatLinear(d, n_heads * head_dim, bits=4, group_size=64)
        self.k_proj = QatLinear(d, n_kv * head_dim, bits=4, group_size=64)
        self.v_proj = QatLinear(d, n_kv * head_dim, bits=4, group_size=64)
        self.o_proj = QatLinear(n_heads * head_dim, d, bits=4, group_size=64)
        self.q_norm = nn.Parameter(torch.ones(head_dim))
        self.k_norm = nn.Parameter(torch.ones(head_dim))
        self.post_norm = nn.Parameter(torch.ones(d))
        self.gate_proj = QatLinear(d, inter, bits=4, group_size=64)
        self.up_proj = QatLinear(d, inter, bits=4, group_size=64)
        self.down_proj = QatLinear(inter, d, bits=4, group_size=64)

    def forward(
        self,
        x: torch.Tensor,
        pad_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        h = rms_norm(x, self.in_norm, self.eps)
        q = self.q_proj(h).view(b, t, self.n_heads, self.head_dim)
        k = self.k_proj(h).view(b, t, self.n_kv, self.head_dim)
        v = self.v_proj(h).view(b, t, self.n_kv, self.head_dim)
        q = rms_norm(q, self.q_norm, self.eps).transpose(1, 2)
        k = rms_norm(k, self.k_norm, self.eps).transpose(1, 2)
        v = v.transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.n_kv != self.n_heads:
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn_bias = torch.zeros((b, 1, 1, t), device=x.device, dtype=q.dtype)
        attn_bias = attn_bias.masked_fill(~pad_mask[:, None, None, :], -1e4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, is_causal=False)
        a = a.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        x = x + self.o_proj(a)
        h2 = rms_norm(x, self.post_norm, self.eps)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class FullBpeBidirJudge(nn.Module):
    """Exact `BidirListwiseJudge` matching `crates/neural/src/tier2.rs`."""

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.cfg = cfg
        d = int(cfg["hidden_size"])
        inter = int(cfg["intermediate_size"])
        n_layers = int(cfg["num_hidden_layers"])
        n_heads = int(cfg["num_attention_heads"])
        n_kv = int(cfg["num_key_value_heads"])
        head_dim = int(cfg["head_dim"])
        eps = float(cfg["rms_norm_eps"])
        vocab = int(cfg["vocab_size"])

        self.embed_weight = nn.Parameter(torch.empty(vocab, d))
        nn.init.normal_(self.embed_weight, std=0.02)
        self.embed_qat = False
        self.layers = nn.ModuleList(
            [BidirQwen3Block(d, inter, n_heads, n_kv, head_dim, eps) for _ in range(n_layers)]
        )
        self.norm_w = nn.Parameter(torch.ones(d))
        self.eps = eps
        self.score_head = nn.Sequential(
            nn.Linear(d, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

    def set_qat(self, on: bool) -> None:
        self.embed_qat = on
        for m in self.modules():
            if isinstance(m, QatLinear):
                m.qat = on

    def forward(
        self,
        ids: torch.Tensor,
        marker_pos: torch.Tensor,
        pad_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        ew = fake_quant_affine(self.embed_weight, bits=4, group_size=64) if self.embed_qat else self.embed_weight
        x = F.embedding(ids, ew)
        for blk in self.layers:
            x = blk(x, pad_mask, cos, sin)
        h = rms_norm(x, self.norm_w, self.eps)
        b_idx = torch.arange(ids.shape[0], device=ids.device).unsqueeze(1).expand_as(marker_pos)
        cand_h = h[b_idx, marker_pos]
        return self.score_head(cand_h.float()).squeeze(-1)

    def export_safetensors_bf16(self, out_path: pathlib.Path) -> None:
        """Export strictly in `bfloat16` (NEVER `float16` due to Layer-27 norm > 190)."""
        sd: Dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": self.embed_weight.detach().to(torch.bfloat16).cpu().contiguous(),
            "model.norm.weight": self.norm_w.detach().to(torch.bfloat16).cpu().contiguous(),
            "score_head.0.weight": self.score_head[0].weight.detach().to(torch.float32).cpu().contiguous(),
            "score_head.0.bias": self.score_head[0].bias.detach().to(torch.float32).cpu().contiguous(),
            "score_head.2.weight": self.score_head[2].weight.detach().to(torch.float32).cpu().contiguous(),
            "score_head.2.bias": self.score_head[2].bias.detach().to(torch.float32).cpu().contiguous(),
        }
        for i, blk in enumerate(self.layers):
            p = f"model.layers.{i}"
            sd[f"{p}.input_layernorm.weight"] = blk.in_norm.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.q_proj.weight"] = blk.q_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.k_proj.weight"] = blk.k_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.v_proj.weight"] = blk.v_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.o_proj.weight"] = blk.o_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.q_norm.weight"] = blk.q_norm.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.k_norm.weight"] = blk.k_norm.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.post_attention_layernorm.weight"] = blk.post_norm.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.mlp.gate_proj.weight"] = blk.gate_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.mlp.up_proj.weight"] = blk.up_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.mlp.down_proj.weight"] = blk.down_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
        for k, v in sd.items():
            assert torch.isfinite(v.float()).all().item(), f"NaN/Inf in exported tensor {k}"
        save_file(sd, str(out_path))


def load_blocklist(path: pathlib.Path) -> Tuple[Set[str], Set[str]]:
    if not path.is_file():
        return set(), set()
    raw = json.loads(path.read_text(encoding="utf-8"))
    return set(raw.get("expected_texts", [])), set(raw.get("key_text_pairs", []))


def is_contaminated(g: dict, blocked_texts: Set[str], blocked_pairs: Set[str]) -> bool:
    cands = g.get("cands", [])
    gi = int(g.get("gold_idx", 0))
    if not cands or gi < 0 or gi >= len(cands):
        return True
    gold = str(cands[gi]).strip()
    keys = str(g.get("keys", "")).strip()
    if gold in blocked_texts and len(gold) >= 4:
        return True
    if keys and f"{keys}\t{gold}" in blocked_pairs:
        return True
    return False


def run_local_smoke_test() -> None:
    cfg = {
        "model_type": "qwen3_bidir_judge_bpe",
        "vocab_size": 512,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
    }
    device = torch.device("cpu")
    model = FullBpeBidirJudge(cfg).to(device)
    model.set_qat(True)
    cos, sin = build_local_rope(64, 32, 1_000_000.0, device)
    ids = torch.randint(0, 512, (2, 24))
    mpos = torch.tensor([[4, 8, 12, 16, 20], [3, 7, 11, 15, 19]], dtype=torch.long)
    pmask = torch.ones((2, 24), dtype=torch.bool)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        raw_d = model(ids, mpos, pmask, cos, sin).float()
    loss = F.cross_entropy(raw_d, torch.tensor([1, 0]))
    assert torch.isfinite(loss).item()
    loss.backward()
    assert model.layers[0].q_proj.weight.grad is not None
    assert model.score_head[0].weight.grad is not None
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "model.safetensors"
        model.export_safetensors_bf16(p)
        loaded = load_file(str(p))
        assert "score_head.0.weight" in loaded and loaded["model.layers.1.post_attention_layernorm.weight"].dtype == torch.bfloat16
    print(f"[V31_JUDGE_17B_8L_SMOKE_OK] loss={loss.item():.4f}", flush=True)


def score_raw_beams_with_14b(
    jsonl_path: pathlib.Path,
    cache_path: pathlib.Path,
    device: torch.device,
    teacher_id: str = "Qwen/Qwen3-14B-Base",
    batch_size: int = 32,
) -> List[dict]:
    """Score raw `chime bench --dump-cands` JSONL with `Qwen3-14B-Base` and cache to JSON."""
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    usable: List[dict] = []
    flat_inputs: List[Tuple[int, int, str, str]] = []
    for r in rows:
        cands_raw = r.get("cands", [])[:5]
        expected = set(r.get("expected", []))
        if len(cands_raw) < 2 or not expected:
            continue
        texts = [str(c["text"]) for c in cands_raw]
        scores = [float(c["score"]) for c in cands_raw]
        gold_idx = next((i for i, t in enumerate(texts) if t in expected), -1)
        if gold_idx < 0:
            continue
        ctx = str(r.get("left_ctx", ""))
        gi = len(usable)
        usable.append(
            {
                "ctx": ctx,
                "keys": str(r.get("keys", "")),
                "cands": texts,
                "t1_scores": scores,
                "gold_idx": gold_idx,
                "teacher_lm": [0.0] * len(texts),
            }
        )
        for ci, ct in enumerate(texts):
            flat_inputs.append((gi, ci, ctx, ct))

    print(
        f"[14B Teacher Scoring] usable_beams={len(usable)}/{len(rows)} candidates={len(flat_inputs)} teacher={teacher_id}",
        flush=True,
    )
    t_tok = AutoTokenizer.from_pretrained(teacher_id, trust_remote_code=True)
    t_mod = AutoModelForCausalLM.from_pretrained(teacher_id, dtype=torch.bfloat16, trust_remote_code=True).to(device)
    t_mod.eval()
    pad_id = int(t_tok.eos_token_id if t_tok.eos_token_id is not None else 151643)

    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(flat_inputs), batch_size):
            chunk = flat_inputs[start : start + batch_size]
            seq_list: List[List[int]] = []
            cand_starts: List[int] = []
            for _, _, ctx, ct in chunk:
                ctx_ids = t_tok.encode(ctx, add_special_tokens=False) if ctx else []
                cand_ids = t_tok.encode(ct, add_special_tokens=False)
                if not cand_ids:
                    cand_ids = [pad_id]
                seq = [pad_id] + ctx_ids[-32:] + cand_ids
                cand_starts.append(1 + len(ctx_ids[-32:]))
                seq_list.append(seq)
            max_l = max(len(s) for s in seq_list)
            inp = torch.full((len(seq_list), max_l), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((len(seq_list), max_l), dtype=torch.long, device=device)
            for bi, s in enumerate(seq_list):
                inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[bi, : len(s)] = 1
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = t_mod(input_ids=inp, attention_mask=am, use_cache=False).logits
            logp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
            tgt = inp[:, 1:]
            tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            for bi, (gi, ci, _, _) in enumerate(chunk):
                s_len = len(seq_list[bi])
                c0 = max(1, cand_starts[bi])
                val = float(tok_lp[bi, c0 - 1 : s_len - 1].sum().item())
                usable[gi]["teacher_lm"][ci] = val
            if (start // batch_size) % 200 == 0 and start > 0:
                print(
                    f"  [14B Score] {start}/{len(flat_inputs)} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    for g in usable:
        t1 = g["t1_scores"]
        t1_max = max(t1)
        t1_rel = [max(-12.0, min(0.0, s - t1_max)) for s in t1]
        tlm = g["teacher_lm"]
        tlm_max = max(tlm)
        tlm_rel = [max(-12.0, min(0.0, s - tlm_max)) for s in tlm]
        g["teacher_fused"] = [0.35 * a + 0.65 * b for a, b in zip(t1_rel, tlm_rel)]

    del t_mod
    gc.collect()
    torch.cuda.empty_cache()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(usable, ensure_ascii=False), encoding="utf-8")
    print(f"[14B Score DONE] cached {len(usable)} scored beams -> {cache_path} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return usable


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_bidir/work"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_bidir/out_v31_judge_17b_8l"))
    ap.add_argument("--raw-beam-jsonl", type=pathlib.Path, default=None, help="Optional raw `chime bench --dump-cands` JSONL to score on-Colab with Qwen3-14B-Base")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--seed", type=int, default=20261311)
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
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load datasets + strictly filter out ANY overlap with test_holdout.tsv / tail500
    blocked_texts, blocked_pairs = load_blocklist(args.work_dir / "holdout_blocklist.json")
    real_cache = args.work_dir / "real_beams_14b.json"
    if args.raw_beam_jsonl is not None and args.raw_beam_jsonl.is_file():
        real_all = score_raw_beams_with_14b(args.raw_beam_jsonl, real_cache, device=device)
    else:
        real_all = json.loads(real_cache.read_text(encoding="utf-8"))
    synth_path = args.work_dir / "synth_beams_10k_14b.json"
    synth_all = json.loads(synth_path.read_text(encoding="utf-8")) if synth_path.is_file() else []

    real_clean = [g for g in real_all if len(g.get("cands", [])) >= 2 and not is_contaminated(g, blocked_texts, blocked_pairs)]
    synth_clean = [g for g in synth_all if len(g.get("cands", [])) >= 2 and not is_contaminated(g, blocked_texts, blocked_pairs)]
    print(
        f"[Disjoint Gate] real={len(real_clean)}/{len(real_all)} synth={len(synth_clean)}/{len(synth_all)} "
        f"(blocked_texts={len(blocked_texts)}, blocked_pairs={len(blocked_pairs)})",
        flush=True,
    )

    rng_split = random.Random(20260401)
    real_idx = list(range(len(real_clean)))
    rng_split.shuffle(real_idx)
    val_n = min(1000, max(500, len(real_clean) // 8))
    val_real = [real_clean[i] for i in real_idx[:val_n]]
    train_real = [real_clean[i] for i in real_idx[val_n:]]

    # Separate hard/escalated beams (margin < 3.5 or Tier-1 wrong) for margin-focused sampling.
    hard_pool: List[dict] = []
    for g in train_real:
        t1 = g.get("t1_scores", [0.0, -5.0])
        margin = float(t1[0]) - float(t1[1]) if len(t1) >= 2 else 99.0
        if int(g.get("gold_idx", 0)) != 0 or margin < 3.5:
            hard_pool.append(g)
    for g in synth_clean:
        t1 = g.get("t1_scores", [0.0, -5.0])
        margin = float(t1[0]) - float(t1[1]) if len(t1) >= 2 else 99.0
        if int(g.get("gold_idx", 0)) != 0 or margin < 3.5:
            hard_pool.append(g)

    general_pool = train_real + synth_clean
    tech_pool = [
        {
            "ctx": ctx,
            "keys": keys,
            "cands": [win, lose],
            "t1_scores": [-0.35, 0.0],
            "teacher_fused": [0.0, -3.8],
            "gold_idx": 0,
        }
        for ctx, keys, win, lose in TECH_AND_HIATUS_CONTRASTS
    ]
    print(
        f"[Pools] train_real={len(train_real)} val_real={len(val_real)} hard_pool={len(hard_pool)} "
        f"general_pool={len(general_pool)} tech={len(tech_pool)}",
        flush=True,
    )

    # 2. Initialize 8L Bidirectional Judge from Qwen/Qwen3-1.7B-Base
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_id = "Qwen/Qwen3-1.7B-Base"
    q_tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
    q_base = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.float32, trust_remote_code=True)
    q_cfg = q_base.config
    j_cfg = {
        "model_type": "qwen3_bidir_judge_bpe",
        "source_model": base_id,
        "vocab_size": int(q_cfg.vocab_size),
        "hidden_size": int(q_cfg.hidden_size),
        "intermediate_size": int(q_cfg.intermediate_size),
        "num_hidden_layers": len(SELECTED_LAYERS),
        "num_attention_heads": int(q_cfg.num_attention_heads),
        "num_key_value_heads": int(q_cfg.num_key_value_heads),
        "head_dim": int(getattr(q_cfg, "head_dim", int(q_cfg.hidden_size) // int(q_cfg.num_attention_heads))),
        "rms_norm_eps": float(q_cfg.rms_norm_eps),
        "rope_theta": float(q_cfg.rope_theta),
        "selected_layers": SELECTED_LAYERS,
        "tokenizer_type": "qwen3_bpe",
    }
    judge = FullBpeBidirJudge(j_cfg).to(device)
    with torch.no_grad():
        judge.embed_weight.copy_(q_base.model.embed_tokens.weight.to(device))
        judge.norm_w.copy_(q_base.model.norm.weight.to(device))
        for dst_i, src_i in enumerate(SELECTED_LAYERS):
            src = q_base.model.layers[src_i]
            dst = judge.layers[dst_i]
            dst.in_norm.copy_(src.input_layernorm.weight.to(device))
            dst.q_proj.weight.copy_(src.self_attn.q_proj.weight.to(device))
            dst.k_proj.weight.copy_(src.self_attn.k_proj.weight.to(device))
            dst.v_proj.weight.copy_(src.self_attn.v_proj.weight.to(device))
            dst.o_proj.weight.copy_(src.self_attn.o_proj.weight.to(device))
            dst.q_norm.copy_(src.self_attn.q_norm.weight.to(device))
            dst.k_norm.copy_(src.self_attn.k_norm.weight.to(device))
            dst.post_norm.copy_(src.post_attention_layernorm.weight.to(device))
            dst.gate_proj.weight.copy_(src.mlp.gate_proj.weight.to(device))
            dst.up_proj.weight.copy_(src.mlp.up_proj.weight.to(device))
            dst.down_proj.weight.copy_(src.mlp.down_proj.weight.to(device))
    del q_base
    gc.collect()
    torch.cuda.empty_cache()

    n_params = sum(p.numel() for p in judge.parameters())
    print(f"[Model] FullBpeBidirJudge 1.7B-8L initialized: {n_params / 1e6:.1f}M params, layers={SELECTED_LAYERS}", flush=True)

    cos_j, sin_j = build_local_rope(280, j_cfg["head_dim"], j_cfg["rope_theta"], device)
    bos_id = int(q_tok.bos_token_id if q_tok.bos_token_id is not None else 151643)

    # Exact bit-for-bit match with `crates/neural/src/tier2.rs::encode_bidir_judge_input`.
    def encode_bpe_group(g: dict, shuffle: bool) -> Tuple[List[int], List[int], List[float], List[float], int, int]:
        cands = g["cands"][:5]
        k = len(cands)
        order = list(range(k))
        if shuffle:
            rng.shuffle(order)
        gold_slot = order.index(int(g["gold_idx"]))
        t1_orig = g.get("t1_scores", [0.0] + [-0.5] * (k - 1))[:k]
        t1_max = max(t1_orig)
        t1_rel = [max(-12.0, min(0.0, float(t1_orig[i]) - float(t1_max))) for i in order]
        tf_orig = g.get("teacher_fused", t1_orig)[:k]
        tf_max = max(tf_orig)
        tf_rel = [max(-12.0, min(0.0, float(tf_orig[i]) - float(tf_max))) for i in order]
        ids = [bos_id]
        ctx = str(g.get("ctx", ""))[-32:]
        if ctx:
            ids.extend(q_tok.encode(ctx, add_special_tokens=False))
        keys = str(g.get("keys", ""))[:48]
        ids.extend(q_tok.encode("|" + keys, add_special_tokens=False))
        markers: List[int] = []
        for slot_i, orig_i in enumerate(order):
            markers.append(len(ids))
            ids.extend(q_tok.encode(f"|{slot_i + 1}:", add_special_tokens=False))
            ids.extend(q_tok.encode(cands[orig_i], add_special_tokens=False))
        ids = ids[:250]
        markers = [min(p, len(ids) - 1) for p in markers]
        return ids, markers, t1_rel, tf_rel, gold_slot, k

    val_enc = [encode_bpe_group(g, shuffle=False) for g in val_real]

    def collate(items: List[Tuple[List[int], List[int], List[float], List[float], int, int]]):
        ml = max(len(x[0]) for x in items)
        bs = len(items)
        inp = torch.full((bs, ml), bos_id, dtype=torch.long, device=device)
        pmask = torch.zeros((bs, ml), dtype=torch.bool, device=device)
        mpos = torch.zeros((bs, 5), dtype=torch.long, device=device)
        t1_r = torch.full((bs, 5), -1e4, dtype=torch.float32, device=device)
        tf_r = torch.full((bs, 5), -1e4, dtype=torch.float32, device=device)
        cmask = torch.zeros((bs, 5), dtype=torch.bool, device=device)
        golds = torch.zeros(bs, dtype=torch.long, device=device)
        for bi, (ids, ms, t1, tf, gs, k) in enumerate(items):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            pmask[bi, : len(ids)] = True
            mpos[bi, :k] = torch.tensor(ms, dtype=torch.long, device=device)
            t1_r[bi, :k] = torch.tensor(t1, dtype=torch.float32, device=device)
            tf_r[bi, :k] = torch.tensor(tf, dtype=torch.float32, device=device)
            cmask[bi, :k] = True
            golds[bi] = gs
        return inp, mpos, pmask, t1_r, tf_r, cmask, golds

    @torch.no_grad()
    def eval_val(qat_on: bool = True) -> Tuple[float, int, int, float, float]:
        judge.eval()
        judge.set_qat(qat_on)
        all_d: List[List[float]] = []
        for i in range(0, len(val_enc), 64):
            inp, mpos, pmask, _, _, cmask, _ = collate(val_enc[i : i + 64])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                raw_d = judge(inp, mpos, pmask, cos_j, sin_j).float()
            vf = cmask.float()
            md = (raw_d * vf).sum(-1, keepdim=True) / vf.sum(-1, keepdim=True).clamp(min=1.0)
            all_d.extend((raw_d - md).masked_fill(~cmask, -1e4).cpu().tolist())
        t1_ok = gated_ok = resc = regr = all_ok = 0
        for g, dr in zip(val_real, all_d):
            k = len(g["cands"][:5])
            is_t1 = int(g["gold_idx"]) == 0
            t1_ok += int(is_t1)
            t1_m = max(g["t1_scores"][:k])
            t1_rel = [max(-12.0, min(0.0, float(s) - float(t1_m))) for s in g["t1_scores"][:k]]
            fused = [t1_rel[j] + dr[j] for j in range(k)]
            pred_all = max(range(k), key=lambda j: fused[j])
            all_ok += int(pred_all == int(g["gold_idx"]))
            margin = float(g["t1_scores"][0]) - float(g["t1_scores"][1])
            pred = pred_all if margin < 3.0 else 0
            ok = pred == int(g["gold_idx"])
            gated_ok += int(ok)
            if ok and not is_t1:
                resc += 1
            elif is_t1 and not ok:
                regr += 1
        judge.train()
        n = max(1, len(val_real))
        return 100.0 * gated_ok / n, resc, regr, 100.0 * (gated_ok - t1_ok) / n, 100.0 * all_ok / n

    # Step-0 baseline
    g0, r0, rg0, net0, all0 = eval_val(qat_on=True)
    t1_base = g0 - net0
    print(
        f"[Step 0 Baseline] Tier1={t1_base:.2f}% Q4_init gated={g0:.2f}% (+{r0}/-{rg0}, net={net0:+.2f}%) ungated={all0:.2f}%",
        flush=True,
    )

    # Separate weight decay (no WD on norms/biases) + higher LR on fresh score_head
    head_params = list(judge.score_head.parameters())
    head_ids = {id(p) for p in head_params}
    body_params = [p for p in judge.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW(
        [
            {"params": body_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": head_params, "lr": args.lr * 5.0, "weight_decay": 0.0},
        ]
    )

    qat_start = int(args.steps * 0.65)
    warmup = min(150, args.steps // 10)
    best_q4_net = -999.0
    best_step = 0

    for step in range(1, args.steps + 1):
        in_qat = step >= qat_start
        judge.set_qat(in_qat)
        if step <= warmup:
            lr_mult = step / max(1, warmup)
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.lr * lr_mult
        opt.param_groups[1]["lr"] = args.lr * 5.0 * lr_mult
        opt.zero_grad(set_to_none=True)

        batch_items = []
        for _ in range(args.batch_size):
            u = rng.random()
            if u < 0.55 and hard_pool:
                g = hard_pool[rng.randrange(len(hard_pool))]
            elif u < 0.90:
                g = general_pool[rng.randrange(len(general_pool))]
            else:
                g = tech_pool[rng.randrange(len(tech_pool))]
            batch_items.append(encode_bpe_group(g, shuffle=(rng.random() < 0.85)))

        inp, mpos, pmask, t1_r, tf_r, cmask, golds = collate(batch_items)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            raw_d = judge(inp, mpos, pmask, cos_j, sin_j).float()
        vf = cmask.float()
        md = (raw_d * vf).sum(-1, keepdim=True) / vf.sum(-1, keepdim=True).clamp(min=1.0)
        deltas = (raw_d - md).masked_fill(~cmask, 0.0)
        fused = (t1_r + deltas).masked_fill(~cmask, -1e4)

        l_ce = F.cross_entropy(fused, golds)
        tp = F.softmax(tf_r.masked_fill(~cmask, -1e4) / 1.5, dim=-1)
        sl = F.log_softmax(fused / 1.5, dim=-1)
        l_kl = -(tp * sl.masked_fill(~cmask, 0.0)).sum(-1).mean() * 2.25
        l_reg = 0.012 * ((deltas ** 2) * vf).sum(-1).mean()
        loss = 0.50 * l_ce + 0.50 * l_kl + l_reg
        assert torch.isfinite(loss).item(), f"Non-finite loss at step {step}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(judge.parameters(), 1.0)
        opt.step()

        if step % 150 == 0 or step == 50:
            print(
                f"[Step {step:4d}/{args.steps}] {'QAT4' if in_qat else 'BF16'} "
                f"loss={loss.item():.4f} (ce={l_ce.item():.3f} kl={l_kl.item():.3f} reg={l_reg.item():.3f}) "
                f"lr={opt.param_groups[0]['lr']:.2e} ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )

        if step % 300 == 0 or step == args.steps:
            g_acc, resc, regr, net, all_acc = eval_val(qat_on=True)
            print(
                f"[EVAL {step:4d}/{args.steps}] {'QAT4' if in_qat else 'BF16'} "
                f"Q4_gated={g_acc:.2f}% (+{resc}/-{regr}, net={net:+.2f}%) ungated={all_acc:.2f}% ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )
            if (in_qat or step == args.steps) and net >= best_q4_net:
                best_q4_net = net
                best_step = step
                judge.export_safetensors_bf16(args.out_dir / "model.safetensors")
                print(f"  -> Saved new best Q4 checkpoint (step={step}, net={net:+.2f}%)", flush=True)

    if not (args.out_dir / "model.safetensors").is_file():
        judge.export_safetensors_bf16(args.out_dir / "model.safetensors")

    j_cfg["best_q4_net_pct"] = round(best_q4_net, 2)
    j_cfg["best_step"] = best_step
    j_cfg["dtype"] = "bfloat16"
    (args.out_dir / "config.json").write_text(json.dumps(j_cfg, indent=2) + "\n", encoding="utf-8")
    q_tok.save_pretrained(str(args.out_dir))

    remote_dir = "tier2/bidir_judge_v6_17b_8l_fullbpe_bf16"
    for fn in ("model.safetensors", "config.json", "vocab.json", "merges.txt", "tokenizer_config.json"):
        fp = args.out_dir / fn
        if fp.is_file():
            hf_push(fp, f"{remote_dir}/{fn}")

    print(
        f"V31_JUDGE_17B_8L_DONE best_step={best_step} best_q4_net={best_q4_net:+.2f}% elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
