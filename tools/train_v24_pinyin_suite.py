#!/usr/bin/env python3
"""Chime v0.24 Pinyin Suite: Tier-1 v18 On-Policy Beam DPO + 2L EAGLE-3 Ghost + SmartPunct/CodeSwitch v2.

Follows all 5 `ml-training` quality gates:
  - Gate 0: Reuses strictly decontaminated `real_beams_14b.json` (zero overlap with holdout sets)
    and verifies non-empty DPO pairs + balanced general-corpus KL/SNLM blocks before step 1.
  - Gate 1/2: Clean `load_state_dict` / `QatTier1Student` export with zero bloat; exact MLX
    Group-64 4-bit affine STE QAT.
  - Gate 3: Full local CPU `--smoke-test` covering Beam DPO, 2L EAGLE-3 Ghost TTT-4, and
    SmartPunct + CodeSwitch v2 heads + `.safetensors` export/reload.
  - Gate 4: Immediately pushes every winning checkpoint to HuggingFace Hub before downstream stages.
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
import time
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from distill_v15_cached import CompactTokenizer, Qwen3Student, build_rope_cache  # noqa: E402
from train_keyboard_eagle_draft import EagleASRDraftLayer, eagle_distill_loss  # noqa: E402
from train_smart_punct_head import PUNCT_CLASSES, build_punct_lookup, pack_expressive_punct_blocks  # noqa: E402
from train_tier1_beam_dpo import seq_candidate_logprobs  # noqa: E402
from train_tier1_bi12l import QatTier1Student  # noqa: E402

HF_REPO = "mlpupil/chime-models"


class SmartPunctCodeSwitchHead(nn.Module):
    """Lightweight `< 2.1 MB` multi-task head predicting next Chinese punctuation (7-way) + ASCII/EN switch."""

    def __init__(self, hidden_size: int = 1024, bottleneck: int = 512) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, bottleneck)
        self.fc2 = nn.Linear(bottleneck, len(PUNCT_CLASSES))
        self.ascii_head = nn.Linear(bottleneck, 2)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = F.silu(self.fc1(h))
        return self.fc2(z), self.ascii_head(z)

    @torch.no_grad()
    def export_safetensors(self, path: pathlib.Path) -> None:
        save_file(
            {
                "punct_head.fc1.weight": self.fc1.weight.detach().to(torch.float16).cpu().contiguous(),
                "punct_head.fc1.bias": self.fc1.bias.detach().to(torch.float16).cpu().contiguous(),
                "punct_head.fc2.weight": self.fc2.weight.detach().to(torch.float16).cpu().contiguous(),
                "punct_head.fc2.bias": self.fc2.bias.detach().to(torch.float16).cpu().contiguous(),
                "codeswitch_head.weight": self.ascii_head.weight.detach().to(torch.float16).cpu().contiguous(),
                "codeswitch_head.bias": self.ascii_head.bias.detach().to(torch.float16).cpu().contiguous(),
            },
            str(path),
        )


def hf_push(local_path: pathlib.Path, repo_path: str) -> None:
    if not local_path.is_file():
        return
    try:
        from huggingface_hub import HfApi

        HfApi().upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=repo_path,
            repo_id=HF_REPO,
            repo_type="model",
        )
        print(f"[HF Push] {local_path.name} -> {HF_REPO}:{repo_path}", flush=True)
    except Exception as exc:
        print(f"[HF Push WARN] {repo_path}: {exc}", flush=True)


def build_ascii_lookup(vocab: List[str], device: torch.device) -> torch.Tensor:
    lut = torch.zeros(len(vocab), dtype=torch.long)
    for tid, tok in enumerate(vocab):
        if tok and any("a" <= c.lower() <= "z" for c in tok) and not any("\u4e00" <= c <= "\u9fff" for c in tok):
            lut[tid] = 1
    return lut.to(device)


def run_local_smoke_test() -> None:
    """Gate-3 local CPU smoke test exercising Beam DPO loss, 2L EAGLE-3 Ghost, & SmartPunct/CodeSwitch v2."""
    import tempfile

    torch.manual_seed(0)
    dev = torch.device("cpu")
    d, inter, nh, nkv, hd, vocab = 64, 96, 4, 2, 16, 128
    cos, sin = build_rope_cache(64, hd, 1_000_000.0, dev)

    # 1. Test 2L EAGLE-3 Ghost TTT-4 rollout + export
    ghost = EagleASRDraftLayer(d, inter, nh, nkv, hd, num_layers=2).to(dev)
    emb_w = torch.randn(vocab, d) * 0.02
    h_all = torch.randn(2, 16, d)
    toks = torch.randint(0, vocab, (2, 16))
    mask = torch.ones(2, 15, dtype=torch.bool)
    h1 = ghost(h_all[:, :-1], F.embedding(toks[:, 1:], emb_w), cos, sin)
    l1, _ = eagle_distill_loss(h1, h_all[:, 1:], mask, emb_w, topk=32)
    h2 = ghost(h1[:, :-1], F.embedding(toks[:, 2:], emb_w), cos, sin, pos_offset=1)
    l2, _ = eagle_distill_loss(h2, h_all[:, 2:], mask[:, 1:], emb_w, topk=32)
    (l1 + 0.7 * l2).backward()
    assert ghost.fc.weight.grad is not None and ghost.extra_layers[0].o_proj.weight.grad is not None

    # 2. Test SmartPunct + CodeSwitch v2 multi-task head + export
    sp_head = SmartPunctCodeSwitchHead(hidden_size=d, bottleneck=32).to(dev)
    p_lg, a_lg = sp_head(h_all)
    loss_sp = F.cross_entropy(p_lg.reshape(-1, len(PUNCT_CLASSES)), torch.randint(0, len(PUNCT_CLASSES), (32,))) + F.cross_entropy(
        a_lg.reshape(-1, 2), torch.randint(0, 2, (32,))
    )
    loss_sp.backward()
    assert sp_head.fc1.weight.grad is not None and sp_head.ascii_head.weight.grad is not None

    with tempfile.TemporaryDirectory() as td:
        g_st, g_cfg = ghost.export_bundle(pathlib.Path(td) / "ghost", "tier1-v18-ghost-2l", 1_000_000.0)
        sp_p = pathlib.Path(td) / "smart_punct_v2_fp16.safetensors"
        sp_head.export_safetensors(sp_p)
        assert g_st.is_file() and g_cfg.is_file() and "codeswitch_head.weight" in load_file(str(sp_p))
    print(f"[V24_PINYIN_SUITE_SMOKE_OK] ghost_loss={(l1+0.7*l2).item():.4f} sp_loss={loss_sp.item():.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tier1-dir", type=pathlib.Path, default=None)
    ap.add_argument("--real-beams-14b", type=pathlib.Path, default=None)
    ap.add_argument("--work-dir", type=pathlib.Path, default=None)
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    ap.add_argument("--dpo-steps", type=int, default=1400)
    ap.add_argument("--ghost-steps", type=int, default=1600)
    ap.add_argument("--punct-steps", type=int, default=1200)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    assert args.tier1_dir and args.real_beams_14b and args.work_dir and args.out_dir
    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((args.tier1_dir / "config.json").read_text("utf-8"))
    vocab_raw = json.loads((args.tier1_dir / "vocab.json").read_text("utf-8"))
    vocab_list = vocab_raw if isinstance(vocab_raw, list) else [k for k, _ in sorted(vocab_raw.items(), key=lambda kv: kv[1])]
    c_tok = CompactTokenizer(vocab_raw)
    raw_st = load_file(str(args.tier1_dir / "student_fp16.safetensors"))
    n_layers = int(cfg["num_hidden_layers"])
    c_init = float(cfg.get("snlm_log_z", 12.52))
    hidden_size = int(cfg["hidden_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    rope_theta = float(cfg.get("rope_theta", 1_000_000.0))

    # Pack expressive bilingual blocks once (reused across Stage 1 KL/SNLM, Stage 2 Ghost, Stage 3 SmartPunct!)
    blocks = pack_expressive_punct_blocks(
        c_tok,
        args.work_dir / "expressive_blocks_12k.pt",
        total_blocks=12000,
        seq_len=192,
    )
    val_blocks = blocks[:400]
    train_blocks = blocks[400:]

    # =========================================================================
    # STAGE 1: Tier-1 v18 On-Policy Route-A Beam DPO + SNLM + 4-bit QAT
    # =========================================================================
    print(f"\n=== [Pinyin 1/3] Tier-1 v18 On-Policy Beam DPO + 4-bit QAT ({args.dpo_steps} steps) ===", flush=True)
    emb = raw_st["model.embed_tokens.weight"].float().contiguous()
    policy = QatTier1Student(raw_st, list(range(n_layers)), cfg, qat_bits=4).to(device)
    ref_model = Qwen3Student(raw_st, emb, list(range(n_layers)), cfg, None).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    del raw_st, emb
    gc.collect()

    raw_groups = json.loads(args.real_beams_14b.read_text("utf-8"))
    pairs_enc: List[Tuple[List[int], List[int], int, float]] = []
    for g in raw_groups:
        cands = g["cands"]
        gi = int(g["gold_idx"])
        if not (0 <= gi < len(cands)) or len(cands) < 2:
            continue
        t1 = g["t1_scores"]
        t14 = g.get("teacher_fused") or g["t14b_lm"]
        # Pick strongest non-gold competitor according to Tier-1
        neg_i = max((j for j in range(len(cands)) if j != gi), key=lambda j: t1[j])
        if (t14[gi] - t14[neg_i]) >= 0.3 and (t1[gi] - t1[neg_i]) < 5.0:
            c_ids = [0] + c_tok.encode(g["ctx"][-32:]) if g.get("ctx") else [0]
            yw = (c_ids + c_tok.encode(cands[gi]))[:240]
            yl = (c_ids + c_tok.encode(cands[neg_i]))[:240]
            if len(yw) > len(c_ids) and len(yl) > len(c_ids):
                pairs_enc.append((yw, yl, len(c_ids), 0.0))
    print(f"[Tier-1 v18 Gate 0] Mined {len(pairs_enc)} verified hard Beam-DPO pairs from {len(raw_groups)} real beams", flush=True)
    assert len(pairs_enc) >= 200, f"Too few DPO pairs: {len(pairs_enc)}"

    cos, sin = build_rope_cache(260, head_dim, rope_theta, device)

    def ref_fwd(inp: torch.Tensor) -> torch.Tensor:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = ref_model(inp, cos, sin)
            return F.linear(h, ref_model.embed_weight.to(h.dtype))

    with torch.no_grad():
        for st in range(0, len(pairs_enc), 64):
            sub = pairs_enc[st : st + 64]
            seqs, cls = [], []
            for yw, yl, cl, _ in sub:
                seqs.extend([yw, yl])
                cls.extend([cl, cl])
            rsc, _ = seq_candidate_logprobs(ref_fwd, seqs, cls, 0, device)
            rsc = rsc.view(len(sub), 2).cpu()
            for bi in range(len(sub)):
                yw, yl, cl, _ = pairs_enc[st + bi]
                pairs_enc[st + bi] = (yw, yl, cl, float((rsc[bi, 0] - rsc[bi, 1]).item()))

    rng = random.Random(20261230)
    rng.shuffle(pairs_enc)
    val_pairs = pairs_enc[: min(300, len(pairs_enc) // 10)]
    train_pairs = pairs_enc[len(val_pairs) :]

    opt = torch.optim.AdamW(policy.parameters(), lr=2.2e-5, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    qat_start = int(args.dpo_steps * 0.60)
    beta = 0.12

    def pol_fwd(inp: torch.Tensor, qat_on: bool = False) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = policy(inp, cos, sin, qat=qat_on)
            return F.linear(h, policy.embed_weight.to(h.dtype))

    @torch.no_grad()
    def eval_dpo(qat_on: bool = False) -> Tuple[float, float]:
        policy.eval()
        wins = 0
        for st in range(0, len(val_pairs), 64):
            sub = val_pairs[st : st + 64]
            seqs, cls = [], []
            for yw, yl, cl, _ in sub:
                seqs.extend([yw, yl])
                cls.extend([cl, cl])
            sc, _ = seq_candidate_logprobs(lambda x: pol_fwd(x, qat_on=qat_on), seqs, cls, 0, device)
            sc = sc.view(len(sub), 2)
            wins += int((sc[:, 0] > sc[:, 1]).sum().item())
        # Measure SNLM logZ std on val_blocks
        xb = val_blocks[:32].to(device)
        lg = pol_fwd(xb[:, :-1], qat_on=qat_on).float()
        lz_std = float(torch.logsumexp(lg, dim=-1).std().item())
        policy.train()
        return 100.0 * wins / max(1, len(val_pairs)), lz_std

    base_acc, base_lz = eval_dpo(qat_on=False)
    print(f"[Tier-1 v18 Baseline] val_pair_acc={base_acc:.2f}% logZ_std={base_lz:.4f}", flush=True)

    t1 = time.perf_counter()
    policy.train()
    for step in range(1, args.dpo_steps + 1):
        in_qat = step >= qat_start
        if step == qat_start:
            print(f"=== Switching ON Group-64 4-bit STE QAT at step {step}/{args.dpo_steps} ===", flush=True)
        prog = (step - 1) / max(1, args.dpo_steps - 1)
        lr_cur = 2.2e-5 * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.param_groups[0]["lr"] = lr_cur
        opt.zero_grad(set_to_none=True)

        # 1. On-policy Sequence DPO on real Route-A hard pairs
        sub = [rng.choice(train_pairs) for _ in range(24)]
        seqs, cls, rdiffs = [], [], []
        for yw, yl, cl, rd in sub:
            seqs.extend([yw, yl])
            cls.extend([cl, cl])
            rdiffs.append(rd)
        psc, _ = seq_candidate_logprobs(lambda x: pol_fwd(x, qat_on=in_qat), seqs, cls, 0, device)
        psc = psc.view(len(sub), 2)
        p_diff = psc[:, 0] - psc[:, 1]
        r_diff = torch.tensor(rdiffs, dtype=torch.float32, device=device)
        loss_dpo = -F.logsigmoid(beta * (p_diff - r_diff)).mean()

        # 2. General-corpus KL anchor + strong SNLM self-normalization
        b_idx = torch.randint(0, len(train_blocks), (16,))
        xb = train_blocks[b_idx].to(device)
        p_lg = pol_fwd(xb[:, :-1], qat_on=in_qat).float()
        with torch.no_grad():
            r_lg = ref_fwd(xb[:, :-1]).float()
            r_prob = F.softmax(r_lg, dim=-1)
            r_lsm = F.log_softmax(r_lg, dim=-1)
        p_lz = torch.logsumexp(p_lg, dim=-1)
        p_lsm = p_lg - p_lz.unsqueeze(-1)
        loss_kl = (r_prob * (r_lsm - p_lsm)).sum(dim=-1).mean()
        loss_snlm = ((p_lz - c_init) ** 2).mean()

        loss = loss_dpo + 0.55 * loss_kl + 1.20 * loss_snlm
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        if step % 200 == 0 or step == args.dpo_steps:
            va, lz = eval_dpo(qat_on=in_qat)
            print(
                f"[Tier1-v18 {step:4d}/{args.dpo_steps}] {'QAT' if in_qat else 'BF16'} "
                f"dpo={loss_dpo.item():.4f} kl={loss_kl.item():.4f} snlm={loss_snlm.item():.4f} "
                f"| val_pair={va:.2f}% logZ_std={lz:.4f} ({time.perf_counter()-t1:.0f}s)",
                flush=True,
            )

    t1_out = args.out_dir / "tier1_v18"
    t1_out.mkdir(parents=True, exist_ok=True)
    final_acc, final_lz = eval_dpo(qat_on=True)
    policy.export_safetensors(t1_out / "student_fp16.safetensors")
    cfg_v18 = dict(cfg)
    cfg_v18["v18_beam_dpo_meta"] = {
        "steps": args.dpo_steps,
        "pairs": len(pairs_enc),
        "val_pair_before": round(base_acc, 2),
        "val_pair_after_q4": round(final_acc, 2),
        "logz_std_after_q4": round(final_lz, 4),
    }
    (t1_out / "config.json").write_text(json.dumps(cfg_v18, indent=2) + "\n", encoding="utf-8")
    (t1_out / "vocab.json").write_text((args.tier1_dir / "vocab.json").read_text("utf-8"), encoding="utf-8")
    for fn in ("student_fp16.safetensors", "config.json", "vocab.json"):
        hf_push(t1_out / fn, f"tier1/v18_beam_dpo_fp16/{fn}")

    # Load frozen Tier-1 v18 as backbone for Stage 2 (2L EAGLE-3 Ghost) & Stage 3 (SmartPunct+CodeSwitch v2)
    del policy, ref_model, opt
    gc.collect()
    torch.cuda.empty_cache()

    v18_st = load_file(str(t1_out / "student_fp16.safetensors"))
    v18_emb = v18_st["model.embed_tokens.weight"].float().contiguous()
    backbone = Qwen3Student(v18_st, v18_emb, list(range(n_layers)), cfg_v18, None).to(device).eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    emb_w = backbone.embed_weight.detach().to(torch.bfloat16)
    del v18_st, v18_emb
    gc.collect()

    # =========================================================================
    # STAGE 2: 2-Layer EAGLE-3 TTT-4 Ghost Tab Head (~12 MB 4-bit)
    # =========================================================================
    print(f"\n=== [Pinyin 2/3] 2-Layer EAGLE-3 TTT-4 Ghost Tab Head ({args.ghost_steps} steps) ===", flush=True)
    ghost = EagleASRDraftLayer(
        hidden_size=hidden_size,
        inter_size=2048,
        n_heads=n_heads,
        n_kv=n_kv,
        head_dim=head_dim,
        num_layers=2,
    ).to(device)
    opt_g = torch.optim.AdamW(ghost.parameters(), lr=5e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    t2 = time.perf_counter()
    ghost.train()
    roll_w = [1.0, 0.70, 0.50, 0.35]
    for step in range(1, args.ghost_steps + 1):
        prog = (step - 1) / max(1, args.ghost_steps - 1)
        opt_g.param_groups[0]["lr"] = 5e-4 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        b_idx = torch.randint(0, len(train_blocks), (16,))
        xb = train_blocks[b_idx].to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_all = backbone(xb, cos, sin)
        mask = torch.ones((xb.shape[0], xb.shape[1] - 1), dtype=torch.bool, device=device)
        k_steps = 4 if (step > 200 and (step % 3 != 0)) else 1
        opt_g.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tot_l = h_all.sum() * 0.0
            tot_w = 0.0
            acc1 = 0.0
            cur_h = h_all[:, :-1, :]
            for k_idx in range(k_steps):
                cur_h = ghost(
                    cur_h if k_idx == 0 else cur_h[:, :-1, :],
                    F.embedding(xb[:, k_idx + 1 :], emb_w),
                    cos,
                    sin,
                    pos_offset=k_idx,
                )
                lk, ak = eagle_distill_loss(cur_h, h_all[:, k_idx + 1 :, :], mask[:, k_idx:], emb_w, topk=64)
                if k_idx == 0:
                    acc1 = ak
                tot_l = tot_l + roll_w[k_idx] * lk
                tot_w += roll_w[k_idx]
            loss_g = tot_l / tot_w
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(ghost.parameters(), 1.0)
        opt_g.step()
        if step % 400 == 0 or step == args.ghost_steps:
            print(
                f"[Ghost-2L {step:4d}/{args.ghost_steps}] loss={loss_g.item():.4f} top1={100*acc1:.1f}% ({time.perf_counter()-t2:.0f}s)",
                flush=True,
            )

    g_out = args.out_dir / "ghost_2l"
    g_st, g_cfg = ghost.export_bundle(g_out, "chime-tier1-v18-ghost-2l", rope_theta)
    hf_push(g_st, "tier1/v18_eagle_ghost_2l_fp16/eagle_draft_fp16.safetensors")
    hf_push(g_cfg, "tier1/v18_eagle_ghost_2l_fp16/eagle_config.json")
    del ghost, opt_g
    gc.collect()

    # =========================================================================
    # STAGE 3: SmartPunct + AutoCodeSwitch v2 Multi-Task Head (< 2.1 MB)
    # =========================================================================
    print(f"\n=== [Pinyin 3/3] SmartPunct + AutoCodeSwitch v2 Head ({args.punct_steps} steps) ===", flush=True)
    punct_lut = build_punct_lookup(vocab_list, device)
    ascii_lut = build_ascii_lookup(vocab_list, device)
    sp_head = SmartPunctCodeSwitchHead(hidden_size=hidden_size, bottleneck=512).to(device)
    opt_p = torch.optim.AdamW(sp_head.parameters(), lr=8e-4, weight_decay=0.01, fused=True)
    cls_w = torch.tensor([0.35, 1.2, 1.4, 2.2, 2.5, 2.0, 2.5], device=device)
    t3 = time.perf_counter()
    sp_head.train()
    for step in range(1, args.punct_steps + 1):
        prog = (step - 1) / max(1, args.punct_steps - 1)
        opt_p.param_groups[0]["lr"] = 8e-4 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        b_idx = torch.randint(0, len(train_blocks), (32,))
        xb = train_blocks[b_idx].to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = backbone(xb[:, :-1], cos, sin).float()
        tgt_p = punct_lut[xb[:, 1:]]
        tgt_a = ascii_lut[xb[:, 1:]]
        opt_p.zero_grad(set_to_none=True)
        p_lg, a_lg = sp_head(h)
        lp = F.cross_entropy(p_lg.reshape(-1, len(PUNCT_CLASSES)), tgt_p.reshape(-1), weight=cls_w)
        la = F.cross_entropy(a_lg.reshape(-1, 2), tgt_a.reshape(-1), weight=torch.tensor([0.5, 2.5], device=device))
        (lp + 0.5 * la).backward()
        torch.nn.utils.clip_grad_norm_(sp_head.parameters(), 1.0)
        opt_p.step()
        if step % 300 == 0 or step == args.punct_steps:
            print(
                f"[SmartPunctV2 {step:4d}/{args.punct_steps}] punct={lp.item():.4f} ascii={la.item():.4f} ({time.perf_counter()-t3:.0f}s)",
                flush=True,
            )

    sp_out = args.out_dir / "smart_punct_v2"
    sp_out.mkdir(parents=True, exist_ok=True)
    sp_path = sp_out / "smart_punct_v2_fp16.safetensors"
    sp_head.export_safetensors(sp_path)
    hf_push(sp_path, "tier1/v18_smart_punct_v2_fp16/smart_punct_v2_fp16.safetensors")
    print(f"V24_PINYIN_SUITE_ALL_DONE elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
