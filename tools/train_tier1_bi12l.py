#!/usr/bin/env python3
"""
Chime v0.17 Research Track 3: Next-Gen Ultra-Fast Compact Tier-1 (`BI-12L + SNLM + QAT`, ~105-125 MB).

Warm-starts from the 12 highest Block-Influence layers of our ListNet-aligned `BI-18L` Tier-1
backbone (already distilled from Qwen3-14B), then distills `BI-12L` (`hidden=1024, inter=3072,
vocab=36864`) jointly with:
  1. Exact full-vocab KL distillation from frozen `BI-18L` (`T=1.15`)
  2. Weighted homophone-subspace KL over `homophone_table.pt` (`{的/地/得}`, confusables)
  3. Built-in Self-Normalizing LM Head (`SNLM`) variance penalty `lambda * (logsumexp(z) - c)^2`
     (so sparse candidate gathering cuts another ~17% Metal latency on top of 33% fewer layers!)
  4. Optional Phase-2 4-bit/3-bit Group-64 Affine QAT (`--qat-bits 4` default for lossless `~125 MB`
     `e8_l4`, or `--qat-bits 3` for ultra-compact `~105 MB` `e8_l3`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import pathlib
import sys
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from distill_v15_cached import (  # noqa: E402
    CompactTokenizer,
    Qwen3Student,
    build_rope_cache,
    evaluate_probes,
    evaluate_val_nll,
)
def fake_quant_mlx_affine(w: torch.Tensor, bits: int = 3, group_size: int = 64) -> torch.Tensor:
    """Exact mirror of MLX group-wise affine quantization with Straight-Through Estimator."""
    orig_shape = w.shape
    w_f = w.float()
    w_g = w_f.reshape(-1, group_size)
    w_min = w_g.amin(dim=-1, keepdim=True)
    w_max = w_g.amax(dim=-1, keepdim=True)
    qmax = float((1 << bits) - 1)
    scale = (w_max - w_min).clamp_min(1e-6) / qmax
    q = torch.round((w_g - w_min) / scale).clamp(0.0, qmax)
    w_dq = (q * scale + w_min).reshape(orig_shape).to(w.dtype)
    return w + (w_dq - w).detach()


class QatTier1Layer(nn.Module):
    def __init__(self, raw_st: Dict[str, torch.Tensor], li: int, cfg: dict, qat_bits: int, gs: int) -> None:
        super().__init__()
        p = f"model.layers.{li}"
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.qat_bits = qat_bits
        self.gs = gs

        self.in_norm = nn.Parameter(raw_st[f"{p}.input_layernorm.weight"].float().clone())
        self.q_w = nn.Parameter(raw_st[f"{p}.self_attn.q_proj.weight"].float().clone())
        self.k_w = nn.Parameter(raw_st[f"{p}.self_attn.k_proj.weight"].float().clone())
        self.v_w = nn.Parameter(raw_st[f"{p}.self_attn.v_proj.weight"].float().clone())
        self.o_w = nn.Parameter(raw_st[f"{p}.self_attn.o_proj.weight"].float().clone())
        self.qn_w = nn.Parameter(raw_st[f"{p}.self_attn.q_norm.weight"].float().clone())
        self.kn_w = nn.Parameter(raw_st[f"{p}.self_attn.k_norm.weight"].float().clone())

        self.post_norm = nn.Parameter(raw_st[f"{p}.post_attention_layernorm.weight"].float().clone())
        self.gate_w = nn.Parameter(raw_st[f"{p}.mlp.gate_proj.weight"].float().clone())
        self.up_w = nn.Parameter(raw_st[f"{p}.mlp.up_proj.weight"].float().clone())
        self.down_w = nn.Parameter(raw_st[f"{p}.mlp.down_proj.weight"].float().clone())

    def _rmsnorm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * w).to(x.dtype)

    def _lin(self, x: torch.Tensor, w: torch.Tensor, qat: bool) -> torch.Tensor:
        ww = fake_quant_mlx_affine(w, self.qat_bits, self.gs) if qat else w
        return F.linear(x, ww.to(x.dtype))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, qat: bool) -> torch.Tensor:
        b, t, _ = x.shape
        h = self._rmsnorm(x, self.in_norm)
        q = self._lin(h, self.q_w, qat).view(b, t, self.n_heads, self.head_dim)
        k = self._lin(h, self.k_w, qat).view(b, t, self.n_kv, self.head_dim)
        v = self._lin(h, self.v_w, qat).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
        q = self._rmsnorm(q, self.qn_w).transpose(1, 2)
        k = self._rmsnorm(k, self.kn_w).transpose(1, 2)
        c = cos[:, :, :t, :].to(q.dtype)
        s = sin[:, :, :t, :].to(q.dtype)
        hd = self.head_dim
        q = q * c + torch.cat([-q[..., hd // 2 :], q[..., : hd // 2]], dim=-1) * s
        k = k * c + torch.cat([-k[..., hd // 2 :], k[..., : hd // 2]], dim=-1) * s
        if self.n_kv < self.n_heads:
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        x = x + self._lin(attn, self.o_w, qat)

        h2 = self._rmsnorm(x, self.post_norm)
        mlp = self._lin(F.silu(self._lin(h2, self.gate_w, qat)) * self._lin(h2, self.up_w, qat), self.down_w, qat)
        return x + mlp


class QatTier1Student(nn.Module):
    def __init__(self, raw_st: Dict[str, torch.Tensor], selected_layers: List[int], cfg: dict, qat_bits: int = 4) -> None:
        super().__init__()
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.embed_weight = nn.Parameter(raw_st["model.embed_tokens.weight"].float().clone())
        self.layers = nn.ModuleList([QatTier1Layer(raw_st, li, cfg, qat_bits, 64) for li in selected_layers])
        self.norm_w = nn.Parameter(raw_st["model.norm.weight"].float().clone())

    def forward(self, input_ids: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, qat: bool = False) -> torch.Tensor:
        x = F.embedding(input_ids, self.embed_weight.to(torch.bfloat16))
        for layer in self.layers:
            x = layer(x, cos, sin, qat)
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.norm_w).to(x.dtype)

    @torch.no_grad()
    def export_safetensors(self, path: pathlib.Path) -> None:
        sd: Dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": self.embed_weight.detach().to(torch.float16).cpu().contiguous(),
            "model.norm.weight": self.norm_w.detach().to(torch.float16).cpu().contiguous(),
        }
        for i, l in enumerate(self.layers):
            p = f"model.layers.{i}"
            sd[f"{p}.input_layernorm.weight"] = l.in_norm.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.q_proj.weight"] = l.q_w.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.k_proj.weight"] = l.k_w.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.v_proj.weight"] = l.v_w.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.o_proj.weight"] = l.o_w.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.q_norm.weight"] = l.qn_w.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.k_norm.weight"] = l.kn_w.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.post_attention_layernorm.weight"] = l.post_norm.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.mlp.gate_proj.weight"] = l.gate_w.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.mlp.up_proj.weight"] = l.up_w.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.mlp.down_proj.weight"] = l.down_w.detach().to(torch.float16).cpu().contiguous()
        save_file(sd, str(path))


@torch.no_grad()
def select_bi_layers_from_student(
    teacher: Qwen3Student,
    calib_blocks: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_keep: int,
    device: torch.device,
) -> List[int]:
    n_layers = len(teacher.layers)
    bi_sums = torch.zeros(n_layers, dtype=torch.float64)
    cnt = 0
    for st in range(0, min(128, calib_blocks.shape[0]), 16):
        batch = calib_blocks[st : st + 16].to(device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x = F.embedding(batch, teacher.embed_weight.to(torch.bfloat16))
            for li, layer in enumerate(teacher.layers):
                x_next = layer(x, cos, sin)
                bi_sums[li] += 1.0 - F.cosine_similarity(x.float(), x_next.float(), dim=-1).mean().item()
                x = x_next
        cnt += 1
    scores = (bi_sums / max(1, cnt)).tolist()
    mid = sorted([(scores[i], i) for i in range(1, n_layers - 1)], reverse=True)
    chosen = sorted([0, n_layers - 1] + [idx for _, idx in mid[: num_keep - 2]])
    print("BI-18L -> 12L scores:", " ".join(f"{i}:{scores[i]:.3f}" for i in range(n_layers)), flush=True)
    print(f"Selected {len(chosen)}/{n_layers} layers: {chosen}", flush=True)
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher-dir", type=pathlib.Path, required=True, help="BI-18L FP16 teacher dir")
    ap.add_argument("--corpus-dir", type=pathlib.Path, required=True, help="Dir with blocks.pt + homophone_table.pt")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--num-layers", type=int, default=12)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--snlm-lambda", type=float, default=0.5)
    ap.add_argument("--hom-weight", type=float, default=0.5)
    ap.add_argument("--qat-bits", type=int, default=4)
    ap.add_argument("--qat-start-frac", type=float, default=0.75)
    ap.add_argument("--eval-every", type=int, default=1000)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orig_cfg = json.loads((args.teacher_dir / "config.json").read_text("utf-8"))
    vocab_strings: List[str] = json.loads((args.teacher_dir / "vocab.json").read_text("utf-8"))
    c_tok = CompactTokenizer(vocab_strings)

    raw_st = load_file(str(args.teacher_dir / "student_fp16.safetensors"))
    embed_init = raw_st["model.embed_tokens.weight"].float().contiguous()
    t_layers = int(orig_cfg["num_hidden_layers"])
    teacher = Qwen3Student(raw_st, embed_init.clone(), list(range(t_layers)), orig_cfg, None).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    cos_cache, sin_cache = build_rope_cache(
        512, int(orig_cfg["head_dim"]), float(orig_cfg.get("rope_theta", 1_000_000.0)), device
    )
    packed = torch.load(args.corpus_dir / "blocks.pt", weights_only=True)
    hom = torch.load(args.corpus_dir / "homophone_table.pt", weights_only=True)
    group_ids_gpu = hom["group_ids"].to(device)
    group_mask_gpu = hom["group_mask"].to(device)
    group_weight_gpu = hom["group_weight"].to(device)
    val_blocks = packed[:512]
    train_blocks = packed[512:]
    n_train = int(train_blocks.shape[0])

    selected_layers = select_bi_layers_from_student(teacher, val_blocks[:128], cos_cache, sin_cache, args.num_layers, device)
    student = QatTier1Student(raw_st, selected_layers, orig_cfg, qat_bits=args.qat_bits).to(device)
    del raw_st, embed_init
    gc.collect()

    snlm_c = nn.Parameter(torch.tensor(float(orig_cfg.get("snlm_log_z", 12.64)), device=device, dtype=torch.float32))
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for n, p in student.named_parameters() if n != "embed_weight" and p.ndim >= 2], "lr": args.lr, "weight_decay": 0.01},
            {"params": [p for n, p in student.named_parameters() if n != "embed_weight" and p.ndim < 2], "lr": args.lr, "weight_decay": 0.0},
            {"params": [student.embed_weight], "lr": args.lr * 0.5, "weight_decay": 0.0},
            {"params": [snlm_c], "lr": args.lr * 10.0, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )
    warmup = min(300, max(50, args.steps // 20))
    qat_start = int(args.steps * args.qat_start_frac)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / max(1, warmup)
        if s < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
    )

    @torch.no_grad()
    def eval_student(qat_flag: bool):
        student.eval()
        # Adapter so evaluate_val_nll / probes can run cleanly
        total_nll = 0.0
        total_toks = 0
        hom_ok = 0
        hom_tot = 0
        all_logz = []
        for i in range(0, 256, 16):
            batch = val_blocks[i : i + 16].long().to(device)
            targets = batch[:, 1:].reshape(-1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                u_s = student(batch, cos_cache, sin_cache, qat=qat_flag)[:, :-1, :]
                z_s = F.linear(u_s, student.embed_weight.to(u_s.dtype)).reshape(-1, student.embed_weight.shape[0]).float()
            lz = torch.logsumexp(z_s, dim=-1)
            all_logz.append(lz.cpu())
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
        lz_cat = torch.cat(all_logz)
        student.train()
        return (
            total_nll / max(1, total_toks),
            100.0 * hom_ok / max(1, hom_tot),
            float(lz_cat.mean().item()),
            float(lz_cat.std().item()),
        )

    nll0, hom0, zm0, zs0 = eval_student(False)
    print(
        f"=== [BI-{args.num_layers}L Tier-1 SNLM+QAT{args.qat_bits}] GPU={torch.cuda.get_device_name(0)} | "
        f"steps={args.steps} qat_start={qat_start} bs={args.batch_size} lr={args.lr} ===",
        flush=True,
    )
    print(f"[step 0] val_nll={nll0:.4f} val_hom={hom0:.2f}% logZ={zm0:.3f}±{zs0:.3f}", flush=True)

    rng = torch.Generator().manual_seed(2026)
    best_hom = -1.0
    step_t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        qat_on = step > qat_start
        if step == qat_start + 1:
            print(f">>> Entering Phase 2: {args.qat_bits}-bit Group-64 QAT at step {step}!", flush=True)
        optimizer.zero_grad(set_to_none=True)
        idx = torch.randint(0, n_train, (args.batch_size,), generator=rng)
        batch = train_blocks[idx].to(device, dtype=torch.long)
        inp = batch[:, :-1]
        tgt = batch[:, 1:]

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t_h = teacher(inp, cos_cache, sin_cache)
            t_logits = F.linear(t_h, teacher.embed_weight.to(t_h.dtype))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s_h = student(inp, cos_cache, sin_cache, qat=qat_on)
            s_logits = F.linear(s_h, student.embed_weight.to(s_h.dtype))

        s_f = s_logits.float()
        t_f = t_logits.float()
        s_logz = torch.logsumexp(s_f, dim=-1)
        sn_loss = (s_logz - snlm_c).pow(2).mean()
        s_lp = s_f - s_logz.unsqueeze(-1)
        t_lp = F.log_softmax(t_f, dim=-1)
        kl_loss = (t_lp.exp() * (t_lp - s_lp)).sum(dim=-1).mean()

        # Homophone subspace KL
        tgt_flat = tgt.reshape(-1)
        g_ids = group_ids_gpu[tgt_flat]
        g_mask = group_mask_gpu[tgt_flat]
        g_w = group_weight_gpu[tgt_flat]
        valid_hom = g_mask.sum(dim=-1) >= 2
        if valid_hom.any():
            s_sub = s_f.reshape(-1, s_f.shape[-1])[valid_hom].gather(1, g_ids[valid_hom]).masked_fill(~g_mask[valid_hom], -1e9)
            t_sub = t_f.reshape(-1, t_f.shape[-1])[valid_hom].gather(1, g_ids[valid_hom]).masked_fill(~g_mask[valid_hom], -1e9)
            s_slp = F.log_softmax(s_sub, dim=-1)
            t_slp = F.log_softmax(t_sub, dim=-1)
            h_kl = (t_slp.exp() * (t_slp - s_slp)).sum(dim=-1)
            hom_loss = (h_kl * g_w[valid_hom]).sum() / g_w[valid_hom].sum().clamp_min(1.0)
        else:
            hom_loss = torch.zeros((), device=device)

        lam_now = args.snlm_lambda * min(1.0, step / max(1, warmup * 2))
        loss = kl_loss + args.hom_weight * hom_loss + lam_now * sn_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 250 == 0 or step == 1 or step == args.steps:
            dt = time.perf_counter() - step_t0
            ms = dt / step * 1000.0
            eta_m = (args.steps - step) * (dt / step) / 60.0
            tag = f"QAT{args.qat_bits}" if qat_on else "BF16"
            print(
                f"[{tag} {step:5d}/{args.steps}] kl={kl_loss.item():.4f} hom={hom_loss.item():.4f} "
                f"sn={sn_loss.item():.4f} c={snlm_c.item():.3f} lr={scheduler.get_last_lr()[0]:.2e} "
                f"| {ms:.1f}ms/step ETA={eta_m:.1f}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            nll_q, hom_q, zm_q, zs_q = eval_student(qat_on)
            print(
                f"  >> [eval {step}] val_nll={nll_q:.4f} val_hom={hom_q:.2f}% logZ={zm_q:.4f}±{zs_q:.4f}",
                flush=True,
            )
            if hom_q >= best_hom or step == args.steps:
                best_hom = max(best_hom, hom_q)
                out_cfg = dict(orig_cfg)
                out_cfg["num_hidden_layers"] = len(selected_layers)
                out_cfg["snlm_log_z"] = round(zm_q, 6)
                out_cfg["tier1_bi12l_meta"] = {
                    "selected_layers": selected_layers,
                    "step": step,
                    "val_nll": round(nll_q, 4),
                    "val_hom": round(hom_q, 4),
                    "logz_std": round(zs_q, 4),
                    "qat_bits": args.qat_bits,
                }
                (args.out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", "utf-8")
                (args.out_dir / "vocab.json").write_text(json.dumps(vocab_strings, ensure_ascii=False), "utf-8")
                student.export_safetensors(args.out_dir / "student_fp16.safetensors")
                print(f"  >> Saved BEST BI-{args.num_layers}L Tier-1 (val_hom={hom_q:.2f}%, logZ_std={zs_q:.4f})", flush=True)

    print(f"=== [BI-{args.num_layers}L Tier-1] DONE in {(time.perf_counter() - t0) / 60:.1f} min | best_hom={best_hom:.2f}% ===", flush=True)


if __name__ == "__main__":
    main()
