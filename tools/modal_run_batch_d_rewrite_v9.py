#!/usr/bin/env python3
"""
Modal A100-80GB Runner for Batch D:
Bit-Exact MLX-4bit `Rewrite LoRA v9` ("Rule-Killer + Multi-Turn Selected-Text Rewrite + 98%+ E2E").

Stages (all cached & committed on persistent `chime-train-vol:/des372_work`):
  1. Synthesize `v34_selection_intent_14b.jsonl` (if not already cached on volume)
  2. Synthesize `v35_cancel_and_full_itn_14b.jsonl` (if not already cached on volume)
  3. Synthesize `v36_rulekiller_and_multiturn_14b.jsonl` (spoken alnum/versions/files, EN typos,
     bilingual fillers/restarts + semantic hard negatives, parallel ZH/Mixed repairs, and 2-turn
     selected-text follow-up rewrites)
  4. Train Bit-Exact `mlx-community/Qwen3-1.7B-4bit` (`max_abs_diff == 0.0`) unified Rank-16 LoRA v9
     over `v13` + `rewrite_pairs_14b` + `v31..v36` (1,600 steps), evaluating on all 4 frozen blind
     suites (`100-case self-repair`, `30-case ITN+multisent`, `60-case selection intent`, `40-case
     CANCEL+typo+ITN`) and committing artifacts to `/vol/des372_work/rewrite_v9/out/`.

Usage:
    modal run tools/modal_run_batch_d_rewrite_v9.py
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import time

import modal

APP_NAME = "chime-batch-d-rewrite-v9-a100"
VOL_NAME = "chime-train-vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.7.0",
        "transformers>=4.56.0",
        "huggingface_hub>=0.29.0",
        "safetensors>=0.5.0",
        "numpy>=2.0.0",
        "accelerate>=1.5.0",
    )
    .add_local_file("tools/synth_v34_selection_intent_14b.py", remote_path="/root/batch_d/synth_v34_selection_intent_14b.py")
    .add_local_file("tools/synth_v35_cancel_and_full_itn_14b.py", remote_path="/root/batch_d/synth_v35_cancel_and_full_itn_14b.py")
    .add_local_file("tools/synth_v36_rulekiller_and_multiturn_14b.py", remote_path="/root/batch_d/synth_v36_rulekiller_and_multiturn_14b.py")
    .add_local_file("tools/colab_train_rewrite_lora.py", remote_path="/root/batch_d/colab_train_rewrite_lora.py")
    .add_local_file("benchmarks/voice_self_repair_eval_100.jsonl", remote_path="/root/batch_d/benchmarks/voice_self_repair_eval_100.jsonl")
    .add_local_file("benchmarks/voice_cross_sentence_eval_20.jsonl", remote_path="/root/batch_d/benchmarks/voice_cross_sentence_eval_20.jsonl")
    .add_local_file("benchmarks/voice_itn_and_multisent_eval_30.jsonl", remote_path="/root/batch_d/benchmarks/voice_itn_and_multisent_eval_30.jsonl")
    .add_local_file("benchmarks/selection_intent_eval_60.jsonl", remote_path="/root/batch_d/benchmarks/selection_intent_eval_60.jsonl")
    .add_local_file("benchmarks/voice_cancel_and_full_itn_eval_40.jsonl", remote_path="/root/batch_d/benchmarks/voice_cancel_and_full_itn_eval_40.jsonl")
)


def _run(name: str, cmd: list[str], env: dict[str, str]) -> None:
    print(f"\n{'=' * 72}\n[BATCH-D] {name}\n  cmd: {' '.join(cmd)}\n{'=' * 72}", flush=True)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, cwd="/root/batch_d", check=False)
    vol.commit()
    if p.returncode != 0:
        raise RuntimeError(f"{name} failed with exit code {p.returncode}")
    print(f"[BATCH-D] {name} done in {time.perf_counter() - t0:.1f}s", flush=True)


@app.function(
    image=image,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("chime-hf-token")],
    gpu="A100-80GB",
    cpu=8,
    memory=65536,
    timeout=7200,
)
def run_batch_d(steps: int = 1600) -> dict:
    t0 = time.perf_counter()
    work = pathlib.Path("/vol/des372_work")
    hf_cache = pathlib.Path("/vol/hf_cache")
    rw_dir = work / "rewrite_v9"
    rw_dir.mkdir(parents=True, exist_ok=True)
    hf_cache.mkdir(parents=True, exist_ok=True)

    # Reuse existing 14B rewrite pairs from rewrite_v2/v5 without regenerating.
    src_pairs = work / "rewrite_v2" / "rewrite_pairs_14b.jsonl"
    dst_pairs = rw_dir / "rewrite_pairs_14b.jsonl"
    if src_pairs.is_file() and not dst_pairs.is_file():
        shutil.copy2(src_pairs, dst_pairs)

    env = os.environ.copy()
    env["HF_HOME"] = str(hf_cache)
    env["HF_HUB_CACHE"] = str(hf_cache / "hub")
    env["HF_HUB_DISABLE_XET"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    v34 = work / "v34_selection_intent_14b.jsonl"
    if not v34.is_file():
        _run(
            "Synth v34 Selection Intent",
            [
                sys.executable, "-u", "/root/batch_d/synth_v34_selection_intent_14b.py",
                "--work-dir", str(work),
                "--out-jsonl", str(v34),
                "--eval-blocklist", "/root/batch_d/benchmarks/selection_intent_eval_60.jsonl",
                "--skip-hf-push",
            ],
            env,
        )

    v35 = work / "v35_cancel_and_full_itn_14b.jsonl"
    if not v35.is_file():
        _run(
            "Synth v35 Cancel + Full ITN",
            [
                sys.executable, "-u", "/root/batch_d/synth_v35_cancel_and_full_itn_14b.py",
                "--work-dir", str(work),
                "--out-jsonl", str(v35),
                "--eval-blocklist", "/root/batch_d/benchmarks/voice_cancel_and_full_itn_eval_40.jsonl",
                "--eval-blocklist", "/root/batch_d/benchmarks/voice_self_repair_eval_100.jsonl",
                "--eval-blocklist", "/root/batch_d/benchmarks/voice_itn_and_multisent_eval_30.jsonl",
            ],
            env,
        )

    v36 = work / "v36_rulekiller_and_multiturn_14b.jsonl"
    if not v36.is_file():
        _run(
            "Synth v36 Rule-Killer + Multi-Turn Rewrite",
            [
                sys.executable, "-u", "/root/batch_d/synth_v36_rulekiller_and_multiturn_14b.py",
                "--repo-root", "/root/batch_d",
                "--out", str(v36),
            ],
            env,
        )

    cmd = [
        sys.executable, "-u", "/root/batch_d/colab_train_rewrite_lora.py",
        "--work-dir", str(rw_dir),
        "--mlx-4bit-base-id", "mlx-community/Qwen3-1.7B-4bit",
        "--steps", str(steps),
        "--batch-size", "8",
        "--grad-accum", "2",
        "--lr", "2e-4",
        "--rank", "16",
        "--alpha", "32.0",
        "--first-token-weight", "1.5",
        "--self-repair-gate",
        "--voice-repair-jsonl", str(work / "v31_self_repair_14b.jsonl"),
        "--extra-repair-jsonl", str(work / "v32_action_and_cross_14b.jsonl"),
        "--extra-repair-jsonl", str(work / "v33_itn_and_multisent_14b.jsonl"),
        "--extra-repair-jsonl", str(v35),
        "--extra-repair-jsonl", str(v36),
        "--selection-intent-jsonl", str(v34),
        "--v13-clean-dir", str(work / "hf_v13_extracted"),
        "--eval-repair-suite", "/root/batch_d/benchmarks/voice_self_repair_eval_100.jsonl",
        "--eval-itn-suite", "/root/batch_d/benchmarks/voice_itn_and_multisent_eval_30.jsonl",
        "--eval-intent-suite", "/root/batch_d/benchmarks/selection_intent_eval_60.jsonl",
        "--eval-cancel-itn-suite", "/root/batch_d/benchmarks/voice_cancel_and_full_itn_eval_40.jsonl",
        "--skip-hf-push",
    ]
    _run("Train Bit-Exact MLX-4bit Rewrite LoRA v9", cmd, env)
    elapsed = round(time.perf_counter() - t0, 1)
    return {"status": "ok", "elapsed_s": elapsed, "out_dir": str(rw_dir / "out")}


@app.local_entrypoint()
def main(steps: int = 1600) -> None:
    res = run_batch_d.remote(steps=steps)
    print("[MODAL ENTRYPOINT DONE]", res, flush=True)
