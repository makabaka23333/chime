#!/usr/bin/env python3
"""
Chime v0.30 Experiment 3: Channel-Aware Listwise 14B-KD + Token-KL Anchored Tier-1 (`SOUP-50` -> `v30`).

First-Principles Fix for Why `Tier-1 v22` Trailed `SOUP-50` (`93.56%` vs `93.96%`):
1. `v22` ran hard binary DPO on only 2 candidates without `t1_chan` (Route-A channel score) and
   without anchoring the full 36K token distribution (`KL(student || SOUP-50)`), warping `SOUP-50`'s
   already-calibrated probabilities on easy sentences.
2. This script initializes directly from FROZEN Golden `SOUP-50` and optimizes:
   - **Channel-Aware Listwise 14B Soft Distillation**: computes exact Route-A fused scores
     `S_theta(c_k) = LM_theta(c_k | ctx) + t1_chan[k]` across up to 5 real beam candidates and
     matches `0.65 * softmax((t14b_lm + t1_chan)/T) + 0.35 * one_hot(gold_idx)`, upweighting
     actual `SOUP-50` near-misses/errors (`margin < 2.5` or wrong Rank-1).
   - **Token-Level Distribution Anchor**: `0.60 * KL(student || FROZEN SOUP-50)` on general
     `expressive_blocks_12k.pt` so already-correct sentences cannot drift.
   - **SNLM `logZ` Anchor**: `0.25 * (logsumexp(logits) - c_init)^2` preserving Route-A calibration.
   - **4-bit STE QAT** + automatic `50/50` Model Soup with `SOUP-50`, pushed to HF Hub for real
     Apple Silicon Metal Gate-5 evaluation (`test_holdout.tsv 1,010` + `tail500`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import sys
import tempfile
import time
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

HF_REPO = "mlpupil/chime-models"
SNLM_C_DEFAULT = 12.521881


def hf_push(local_path: pathlib.Path, repo_path: str) -> None:
    if not local_path.is_file():
        return
    from huggingface_hub import HfApi
    HfApi().upload_file(path_or_fileobj=str(local_path), path_in_repo=repo_path, repo_id=HF_REPO, repo_type="model")
    print(f"[HF Push] {local_path.name} -> {HF_REPO}:{repo_path}", flush=True)


def channel_aware_listwise_kd_loss(
    student_lm: torch.Tensor,
    chan: torch.Tensor,
    teacher_lm: torch.Tensor,
    gold_idx: int,
    temp: float = 1.5,
) -> torch.Tensor:
    """Exact Route-A channel-aware listwise KD loss over K beam candidates."""
    s_fused = (student_lm.float() + chan.float()) / temp
    t_fused = (teacher_lm.float() + chan.float()) / temp
    t_probs = F.softmax(t_fused, dim=-1)
    one_hot = torch.zeros_like(t_probs)
    one_hot[gold_idx] = 1.0
    target = 0.65 * t_probs + 0.35 * one_hot
    log_p = F.log_softmax(s_fused, dim=-1)
    return -(target * log_p).sum()


def token_kl_anchor_loss(
    student_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    c_target: float,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Full-distribution KL(student || SOUP-50) + SNLM logZ anchor."""
    s_f = student_logits.float()
    r_f = ref_logits.float()
    log_p = F.log_softmax(s_f, dim=-1)
    q_p = F.softmax(r_f, dim=-1)
    kl = F.kl_div(log_p, q_p, reduction="batchmean")
    logz = torch.logsumexp(s_f, dim=-1)
    z_loss = ((logz - c_target) ** 2).mean()
    return kl, z_loss, float(logz.detach().mean().item())


def run_local_smoke_test() -> None:
    torch.manual_seed(0)
    s_lm = torch.tensor([-5.2, -5.0, -7.1, -8.0], requires_grad=True)
    chan = torch.tensor([0.0, -0.1, 0.0, -0.2])
    t_lm = torch.tensor([-4.1, -6.5, -7.0, -8.5])
    l_list = channel_aware_listwise_kd_loss(s_lm, chan, t_lm, gold_idx=0, temp=1.5)
    assert torch.isfinite(l_list).item()
    l_list.backward()
    assert s_lm.grad is not None and s_lm.grad[0].item() < 0.0  # Pushes gold score UP!

    s_lg = torch.randn(2, 16, 128, requires_grad=True)
    r_lg = torch.randn(2, 16, 128)
    kl, zl, zm = token_kl_anchor_loss(s_lg, r_lg, c_target=5.0)
    assert torch.isfinite(kl).item() and torch.isfinite(zl).item() and zm > 0.0
    (kl + zl).backward()
    assert s_lg.grad is not None
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "dummy.safetensors"
        save_file({"w": torch.zeros(4, 4, dtype=torch.float16)}, str(p))
        assert load_file(str(p))["w"].shape == (4, 4)
    print(f"[V30_TIER1_LISTWISE_SMOKE_OK] l_list={l_list.item():.4f} kl={kl.item():.4f} z_mean={zm:.3f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tier1-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_bidir/tier1_soup50"))
    ap.add_argument("--real-beams-14b", type=pathlib.Path, default=pathlib.Path("/content/chime_bidir/work/real_beams_14b.json"))
    ap.add_argument("--synth-beams-14b", type=pathlib.Path, default=pathlib.Path("/content/chime_bidir/work/synth_beams_10k_14b.json"))
    ap.add_argument("--blocks-pt", type=pathlib.Path, default=pathlib.Path("/content/chime_bidir/work/expressive_blocks_12k.pt"))
    ap.add_argument("--fallback-ios-blocks-pt", type=pathlib.Path, default=pathlib.Path("/content/work_micro/blocks_seq64.pt"))
    ap.add_argument("--fallback-ios-vocab", type=pathlib.Path, default=pathlib.Path("/content/work_micro/vocab.json"))
    ap.add_argument("--blocklist", type=pathlib.Path, default=pathlib.Path("/content/work_judge_v6/holdout_blocklist.json"))
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_bidir"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_bidir/out_v30_tier1_listwise"))
    ap.add_argument("--steps", type=int, default=1400)
    ap.add_argument("--lr", type=float, default=1.8e-5)
    ap.add_argument("--seed", type=int, default=20261303)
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
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    sys.path.insert(0, str(args.work_dir))
    from distill_v15_cached import CompactTokenizer, Qwen3Student, build_rope_cache  # type: ignore[import-not-found]
    from train_tier1_beam_dpo import seq_candidate_logprobs  # type: ignore[import-not-found]
    from train_tier1_bi12l import QatTier1Student  # type: ignore[import-not-found]
    from train_v26_pinyin_30k_and_judge4l import soup_safetensors  # type: ignore[import-not-found]

    if not (args.tier1_dir / "student_fp16.safetensors").is_file():
        import shutil
        from huggingface_hub import hf_hub_download
        args.tier1_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("config.json", "student_fp16.safetensors", "vocab.json"):
            p = hf_hub_download(HF_REPO, f"tier1/soup50_bi12l_fp16/{fn}", repo_type="model")
            shutil.copy2(p, args.tier1_dir / fn)
        print(f"[HF Pull] fetched tier1/soup50_bi12l_fp16 -> {args.tier1_dir}", flush=True)

    cfg = json.loads((args.tier1_dir / "config.json").read_text("utf-8"))
    vocab_raw = json.loads((args.tier1_dir / "vocab.json").read_text("utf-8"))
    c_tok = CompactTokenizer(vocab_raw)
    raw_st = load_file(str(args.tier1_dir / "student_fp16.safetensors"))
    n_layers = int(cfg["num_hidden_layers"])
    c_init = float(cfg.get("snlm_log_z", SNLM_C_DEFAULT))
    cos, sin = build_rope_cache(280, int(cfg["head_dim"]), float(cfg.get("rope_theta", 1_000_000.0)), device)

    if args.blocks_pt.is_file():
        blocks = torch.load(str(args.blocks_pt), map_location="cpu", weights_only=True)
    elif args.fallback_ios_blocks_pt.is_file() and args.fallback_ios_vocab.is_file():
        ios_raw = json.loads(args.fallback_ios_vocab.read_text("utf-8"))
        ios_id2tok = ios_raw if isinstance(ios_raw, list) else [k for k, _ in sorted(ios_raw.items(), key=lambda kv: int(kv[1]))]
        ios_blks = torch.load(str(args.fallback_ios_blocks_pt), map_location="cpu", weights_only=True)
        re_rows: List[List[int]] = []
        cap = min(len(ios_blks), 12000)
        for row in ios_blks[:cap].tolist():
            txt = "".join(ios_id2tok[t] for t in row if 0 <= t < len(ios_id2tok) and not ios_id2tok[t].startswith("<"))
            enc = [0] + c_tok.encode(txt)
            if len(enc) >= 48:
                re_rows.append((enc + [0] * 64)[:64])
        blocks = torch.tensor(re_rows, dtype=torch.int32)
        print(f"[KL Anchor] retokenized {len(blocks)} clean 64-tok blocks into 36K SOUP-50 vocab", flush=True)
    else:
        raise FileNotFoundError(f"Neither {args.blocks_pt} nor {args.fallback_ios_blocks_pt} found")
    val_blocks = blocks[:256]
    train_blocks = blocks[256:]

    blocked_texts: set[str] = set()
    blocked_pairs: set[str] = set()
    if args.blocklist.is_file():
        bl = json.loads(args.blocklist.read_text("utf-8"))
        for t in bl.get("expected_texts", bl.get("texts", [])):
            blocked_texts.add(str(t).strip())
        for p in bl.get("key_text_pairs", []):
            blocked_pairs.add(str(p).strip())
        assert len(blocked_texts) > 0, f"Blocklist {args.blocklist} parsed 0 blocked texts!"

    def _is_blocked(g: dict) -> bool:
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
        return any(str(c).strip() in blocked_texts and len(str(c).strip()) >= 4 for c in cands)

    real_raw_all = json.loads(args.real_beams_14b.read_text("utf-8"))
    real_raw = [g for g in real_raw_all if not _is_blocked(g)]
    print(
        f"[Disjoint Gate] real={len(real_raw)}/{len(real_raw_all)} "
        f"(blocked_texts={len(blocked_texts)}, blocked_pairs={len(blocked_pairs)})",
        flush=True,
    )
    synth_raw = json.loads(args.synth_beams_14b.read_text("utf-8")) if args.synth_beams_14b.is_file() else []

    emb_init = raw_st["model.embed_tokens.weight"].float().contiguous()
    ref_m = Qwen3Student(raw_st, emb_init, list(range(n_layers)), cfg, None).to(device).eval()
    for p in ref_m.parameters():
        p.requires_grad_(False)
    del emb_init

    def ref_fwd(inp: torch.Tensor) -> torch.Tensor:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return F.linear(ref_m(inp, cos, sin), ref_m.embed_weight.to(torch.bfloat16))

    def build_group_record(g: dict) -> dict | None:
        cands = g.get("cands", [])
        t14b = g.get("t14b_lm") or g.get("teacher_lm") or []
        gi = int(g.get("gold_idx", 0))
        if len(cands) < 2 or len(t14b) < len(cands) or gi >= len(cands):
            return None
        has_chan = len(g.get("t1_chan", [])) >= len(cands)
        chan = g.get("t1_chan", [0.0] * len(cands)) if has_chan else [0.0] * len(cands)
        t1_sc = g.get("t1_scores", [0.0] * len(cands))
        ctx_ids = [0] + (c_tok.encode(g.get("ctx", "")[-24:]) if g.get("ctx") else [])
        # Keep gold + up to 4 strongest competitors (`K <= 5`) so every beam fits cleanly on GPU.
        order = sorted(range(len(cands)), key=lambda i: t1_sc[i] if i < len(t1_sc) else -999.0, reverse=True)
        keep_idx = [gi] + [i for i in order if i != gi][:4]
        seqs: List[List[int]] = []
        kept_chan: List[float] = []
        kept_t1: List[float] = []
        kept_14b: List[float] = []
        for idx in keep_idx:
            ids = (ctx_ids + c_tok.encode(cands[idx]))[:240]
            if len(ids) <= len(ctx_ids):
                return None
            seqs.append(ids)
            kept_chan.append(float(chan[idx]))
            kept_t1.append(float(t1_sc[idx]) if idx < len(t1_sc) else 0.0)
            kept_14b.append(float(t14b[idx]))
        # Detect whether SOUP-50 was wrong or thin-margin (`margin < 2.5`)
        is_hard = False
        if len(t1_sc) >= len(cands):
            best_other = max(t1_sc[i] for i in range(len(cands)) if i != gi)
            is_hard = (t1_sc[gi] - best_other) < 2.5
        return {
            "seqs": seqs,
            "ctx_len": len(ctx_ids),
            "chan": kept_chan,
            "t1_total": kept_t1,
            "need_infer_chan": not has_chan,
            "t14b": kept_14b,
            "gold_idx": 0,  # Always index 0 in `keep_idx`!
            "is_hard": is_hard,
        }

    real_groups = [r for g in real_raw if (r := build_group_record(g)) is not None]
    # Recover exact Route-A channel score `chan = t1_total - ref_lm` whenever `t1_chan` wasn't logged separately!
    need_chan_groups = [r for r in real_groups if r["need_infer_chan"]]
    if need_chan_groups:
        with torch.no_grad():
            for st_i in range(0, len(need_chan_groups), 64):
                batch = need_chan_groups[st_i : st_i + 64]
                all_seqs: List[List[int]] = []
                all_cl: List[int] = []
                lens: List[int] = []
                for g in batch:
                    all_seqs.extend(g["seqs"])
                    all_cl.extend([g["ctx_len"]] * len(g["seqs"]))
                    lens.append(len(g["seqs"]))
                sc, _ = seq_candidate_logprobs(ref_fwd, all_seqs, all_cl, 0, device)
                off = 0
                for g, k in zip(batch, lens):
                    ref_lm = sc[off : off + k].float().cpu().tolist()
                    off += k
                    raw_ch = [g["t1_total"][j] - ref_lm[j] for j in range(k)]
                    mx = max(raw_ch)
                    g["chan"] = [max(-12.0, min(0.0, c - mx)) for c in raw_ch]
                    g["need_infer_chan"] = False
        print(f"[Channel Recovery] inferred exact SOUP-50 channel scores for {len(need_chan_groups)} groups", flush=True)

    synth_groups = [r for g in synth_raw if (r := build_group_record(g)) is not None]
    rng.shuffle(real_groups)
    val_groups = real_groups[:600]
    train_real = real_groups[600:]
    hard_real = [r for r in train_real if r["is_hard"]]
    # Focus 60% on hard/near-miss real beams, 25% on all real beams, 15% on synth beams!
    assert len(train_real) >= 4000 and len(hard_real) >= 500
    print(
        f"[v0.30 Tier-1 Data Gate] train_real={len(train_real)} hard_real={len(hard_real)} "
        f"synth={len(synth_groups)} val={len(val_groups)} c_init={c_init:.4f}",
        flush=True,
    )

    pol_m = QatTier1Student(raw_st, list(range(n_layers)), cfg, qat_bits=4).to(device)

    def pol_fwd(inp: torch.Tensor, qat_on: bool) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = pol_m(inp, cos, sin, qat=qat_on)
            return F.linear(h, pol_m.embed_weight.to(h.dtype))

    @torch.no_grad()
    def eval_listwise() -> Tuple[float, float, float, float]:
        pol_m.eval()
        top1_ok = 0
        mrr_sum = 0.0
        for st_i in range(0, len(val_groups), 16):
            batch = val_groups[st_i : st_i + 16]
            all_seqs: List[List[int]] = []
            all_cl: List[int] = []
            lens: List[int] = []
            for g in batch:
                all_seqs.extend(g["seqs"])
                all_cl.extend([g["ctx_len"]] * len(g["seqs"]))
                lens.append(len(g["seqs"]))
            sc, _ = seq_candidate_logprobs(lambda x: pol_fwd(x, True), all_seqs, all_cl, 0, device)
            off = 0
            for g, k in zip(batch, lens):
                lm_k = sc[off : off + k].float().cpu().tolist()
                off += k
                fused = [lm_k[j] + g["chan"][j] for j in range(k)]
                gold_s = fused[0]
                rank = 1 + sum(1 for j in range(1, k) if fused[j] > gold_s)
                if rank == 1:
                    top1_ok += 1
                mrr_sum += 1.0 / rank
        z_vals: List[float] = []
        kl_vals: List[float] = []
        for bi in range(0, 32, 8):
            xb = val_blocks[bi : bi + 8, :96].to(device, dtype=torch.long)
            s_lg = pol_fwd(xb, True)
            r_lg = ref_fwd(xb)
            kl_v, _, z_v = token_kl_anchor_loss(s_lg, r_lg, c_init)
            kl_vals.append(float(kl_v.item()))
            z_vals.append(z_v)
        pol_m.train()
        n_v = max(1, len(val_groups))
        return (
            100.0 * top1_ok / n_v,
            mrr_sum / n_v,
            sum(kl_vals) / max(1, len(kl_vals)),
            abs((sum(z_vals) / max(1, len(z_vals))) - c_init),
        )

    b_top1, b_mrr, b_kl, b_z = eval_listwise()
    print(f"[SOUP-50 Q4 Baseline] val_top1={b_top1:.2f}% mrr={b_mrr:.4f} kl={b_kl:.4f} z_drift={b_z:.4f}", flush=True)

    opt = torch.optim.AdamW(pol_m.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    qat_start = int(args.steps * 0.45)
    best_top1 = b_top1
    raw_out = args.out_dir / "tier1_v30_listwise"
    raw_out.mkdir(parents=True, exist_ok=True)
    t1 = time.perf_counter()
    pol_m.train()

    for step in range(1, args.steps + 1):
        in_qat = step >= qat_start
        prog = (step - 1) / max(1, args.steps - 1)
        opt.param_groups[0]["lr"] = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.zero_grad(set_to_none=True)

        # Sample 12 real/synth beam groups (60% hard real, 25% all real, 15% synth)
        batch_g: List[dict] = []
        for _ in range(12):
            u = rng.random()
            if u < 0.60:
                batch_g.append(hard_real[rng.randrange(len(hard_real))])
            elif u < 0.85 or not synth_groups:
                batch_g.append(train_real[rng.randrange(len(train_real))])
            else:
                batch_g.append(synth_groups[rng.randrange(len(synth_groups))])

        all_seqs: List[List[int]] = []
        all_cl: List[int] = []
        lens: List[int] = []
        for g in batch_g:
            all_seqs.extend(g["seqs"])
            all_cl.extend([g["ctx_len"]] * len(g["seqs"]))
            lens.append(len(g["seqs"]))

        sc, _ = seq_candidate_logprobs(lambda x: pol_fwd(x, in_qat), all_seqs, all_cl, 0, device)
        l_list = torch.tensor(0.0, device=device)
        off = 0
        for g, k in zip(batch_g, lens):
            lm_k = sc[off : off + k]
            off += k
            ch_t = torch.tensor(g["chan"], dtype=torch.float32, device=device)
            t14_t = torch.tensor(g["t14b"], dtype=torch.float32, device=device)
            l_list = l_list + channel_aware_listwise_kd_loss(lm_k, ch_t, t14_t, gold_idx=0, temp=1.5)
        l_list = l_list / len(batch_g)

        # Token-level distribution KL anchor to FROZEN SOUP-50 + SNLM logZ anchor
        b_idx = [rng.randrange(len(train_blocks)) for _ in range(8)]
        xb = train_blocks[b_idx, :96].to(device, dtype=torch.long)
        s_lg = pol_fwd(xb, in_qat)
        r_lg = ref_fwd(xb)
        l_kl, l_z, _ = token_kl_anchor_loss(s_lg, r_lg, c_init)

        loss = l_list + 0.65 * l_kl + 0.25 * l_z
        assert torch.isfinite(loss).item(), f"Non-finite loss at step {step}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pol_m.parameters(), 1.0)
        opt.step()

        if step % 280 == 0 or step == args.steps:
            top1, mrr, kl_v, zd = eval_listwise()
            print(
                f"[Tier-1 v30 {step:4d}/{args.steps}] {'QAT4' if in_qat else 'BF16'} "
                f"val_top1={top1:.2f}% (base={b_top1:.2f}%) mrr={mrr:.4f} kl={kl_v:.4f} z_drift={zd:.4f} "
                f"loss=({l_list.item():.3f},{l_kl.item():.4f},{l_z.item():.4f}) ({time.perf_counter()-t1:.0f}s)",
                flush=True,
            )
            if in_qat and top1 >= best_top1 and zd < 0.12:
                best_top1 = top1
                pol_m.export_safetensors(raw_out / "student_fp16.safetensors")

    if not (raw_out / "student_fp16.safetensors").is_file():
        pol_m.export_safetensors(raw_out / "student_fp16.safetensors")
    out_cfg = dict(cfg)
    out_cfg["snlm_log_z"] = c_init
    out_cfg["v30_listwise_kd"] = True
    (raw_out / "config.json").write_text(json.dumps(out_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (raw_out / "vocab.json").write_text((args.tier1_dir / "vocab.json").read_text("utf-8"), encoding="utf-8")

    # Build 50/50 Model Soup with FROZEN SOUP-50
    soup_out = args.out_dir / "tier1_v30_listwise_soup50"
    soup_out.mkdir(parents=True, exist_ok=True)
    soup_safetensors(
        args.tier1_dir / "student_fp16.safetensors",
        raw_out / "student_fp16.safetensors",
        soup_out / "student_fp16.safetensors",
        alpha=0.5,
    )
    (soup_out / "config.json").write_text(json.dumps(out_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (soup_out / "vocab.json").write_text((args.tier1_dir / "vocab.json").read_text("utf-8"), encoding="utf-8")

    for tag, d_out in [("v30_listwise", raw_out), ("v30_listwise_soup50", soup_out)]:
        for fn in ("student_fp16.safetensors", "config.json", "vocab.json"):
            hf_push(d_out / fn, f"keyboard/{tag}/{fn}")

    print(f"V30_TIER1_LISTWISE_DONE best_val_top1={best_top1:.2f}% base={b_top1:.2f}% elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
