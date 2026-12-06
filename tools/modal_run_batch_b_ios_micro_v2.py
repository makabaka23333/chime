#!/usr/bin/env python3
"""
Modal A100-80GB Runner for Batch B:
iOS `8L CoreML Micro-SNLM v2` (`Qwen/Qwen3-14B-Base` Online Logit KD + `{的,地,得}`/Top-25 3.0x
Homophone Subspace Boost + 4-bit STE QAT).

Saves outputs persistently to `chime-train-vol:/ios_micro_v2_8l/out_8l_v2` and auto-terminates
immediately on completion (zero idle GPU billing).

Usage:
    modal run tools/modal_run_batch_b_ios_micro_v2.py
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import time

import modal

APP_NAME = "chime-batch-b-ios-micro-v2-a100"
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
        "datasets>=3.0.0",
        "pypinyin>=0.53.0",
    )
    .add_local_file("tools/colab_train_ios_micro_14b.py", remote_path="/root/batch_b/colab_train_ios_micro_14b.py")
    .add_local_file("tools/train_ios_micro_snlm.py", remote_path="/root/batch_b/train_ios_micro_snlm.py")
    .add_local_file("/tmp/chime_ios_v2_pkg/base_vocab_36k.json", remote_path="/root/batch_b/base_vocab_36k.json")
)


@app.function(
    image=image,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("chime-hf-token")],
    gpu="A100-80GB",
    cpu=8,
    memory=65536,
    timeout=7200,
)
def run_batch_b(steps: int = 6000, batch_size: int = 128) -> dict:
    t0 = time.perf_counter()
    work = pathlib.Path("/vol/ios_micro_v2_8l")
    out_dir = work / "out_8l_v2"
    hf_cache = pathlib.Path("/vol/hf_cache")
    work.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_cache.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["HF_HOME"] = str(hf_cache)
    env["HF_HUB_CACHE"] = str(hf_cache / "hub")
    env["HF_DATASETS_CACHE"] = str(hf_cache / "datasets")
    env["HF_HUB_DISABLE_XET"] = "1"
    env["DISABLE_KERNELS"] = "1"
    env["USE_KERNELS"] = "0"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    cmd = [
        sys.executable,
        "-u",
        "/root/batch_b/colab_train_ios_micro_14b.py",
        "--work-dir", str(work),
        "--out-dir", str(out_dir),
        "--teacher-base", "Qwen/Qwen3-14B-Base",
        "--num-layers", "8",
        "--corpus-chars", "60000000",
        "--seq-len", "64",
        "--steps", str(steps),
        "--batch-size", str(batch_size),
        "--grad-accum", "1",
        "--lr", "6e-4",
        "--hom-weight", "0.85",
        "--snlm-lambda", "0.50",
        "--qat-start-frac", "0.55",
        "--eval-every", "500",
        "--bilingual-focus",
        "--local-base-vocab", "/root/batch_b/base_vocab_36k.json",
        "--local-focus-dir", "/vol/des372_work",
        "--skip-hf-push",
    ]
    print(f"[BATCH-B MODAL A100-80GB] Launching: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, cwd="/root/batch_b", check=False)
    vol.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"Batch B failed with exit code {proc.returncode}")
    elapsed = round(time.perf_counter() - t0, 1)
    print(f"[BATCH-B MODAL DONE] elapsed={elapsed}s out={out_dir}", flush=True)
    return {"status": "ok", "elapsed_s": elapsed, "out_dir": str(out_dir)}


@app.local_entrypoint()
def main(steps: int = 6000, batch_size: int = 128) -> None:
    res = run_batch_b.remote(steps=steps, batch_size=batch_size)
    print("[MODAL ENTRYPOINT DONE]", res, flush=True)
