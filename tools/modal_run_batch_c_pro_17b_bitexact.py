#!/usr/bin/env python3
"""
Modal L40S Runner for Batch C:
Bit-Exact `a4e6d3-g64` `Qwen3-ASR Pro 1.7B` Joint Audio+Decoder LoRA (Rank-24) with Full-Precision
BF16 `Qwen/Qwen3-ASR-1.7B` Teacher Distillation.

Downloads production `chime-voice-pro-1.7b-a4e8d4-g64.zip` directly from GitHub Releases into
persistent `chime-train-vol:/pro_17b_bitexact/`, trains and exports `joint`, `enc`, and `dec` FP16
adapters, commits volume, and auto-terminates immediately (zero idle billing).

Usage:
    modal run tools/modal_run_batch_c_pro_17b_bitexact.py
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import time
import urllib.request
import zipfile

import modal

APP_NAME = "chime-batch-c-pro-17b-bitexact-l40s"
VOL_NAME = "chime-train-vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libsndfile1", "ffmpeg")
    .pip_install(
        "torch==2.7.0",
        "qwen-asr",
        "huggingface_hub>=0.29.0",
        "safetensors>=0.5.0",
        "numpy>=2.0.0",
        "accelerate>=1.5.0",
        "datasets>=3.0.0,<4.0.0",
        "soundfile>=0.12.1",
    )
    .add_local_file(
        "tools/colab_train_pro_17b_bitexact_lora.py",
        remote_path="/root/batch_c/colab_train_pro_17b_bitexact_lora.py",
    )
)


@app.function(
    image=image,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("chime-hf-token")],
    gpu="L40S",
    cpu=8,
    memory=49152,
    timeout=5400,
)
def run_batch_c(steps: int = 1500, batch_size: int = 4, grad_accum: int = 2) -> dict:
    t0 = time.perf_counter()
    work = pathlib.Path("/vol/pro_17b_bitexact")
    base_dir = work / "base"
    out_dir = work / "out_r24"
    hf_cache = pathlib.Path("/vol/hf_cache")
    base_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_cache.mkdir(parents=True, exist_ok=True)

    if not (base_dir / "model.safetensors").is_file() or not (base_dir / "vocab.json").is_file():
        url = "https://github.com/tyrchen/chime/releases/download/v0.23.0/chime-voice-pro-1.7b-a4e8d4-g64.zip"
        zip_path = work / "pro_17b.zip"
        print(f"[Download] Fetching {url} ...", flush=True)
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                name = pathlib.Path(member).name
                if name in ("model.safetensors", "vocab.json", "voice_config.json", "merges.txt"):
                    with zf.open(member) as src, open(base_dir / name, "wb") as dst:
                        while True:
                            chunk = src.read(4 * 1024 * 1024)
                            if not chunk:
                                break
                            dst.write(chunk)
        zip_path.unlink(missing_ok=True)
        vol.commit()
        print("[Download] Extracted & committed production a4e6d3-g64 base files.", flush=True)

    env = os.environ.copy()
    env["HF_HOME"] = str(hf_cache)
    env["HF_HUB_CACHE"] = str(hf_cache / "hub")
    env["HF_DATASETS_CACHE"] = str(hf_cache / "datasets")
    env["HF_HUB_DISABLE_XET"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    cmd = [
        sys.executable,
        "-u",
        "/root/batch_c/colab_train_pro_17b_bitexact_lora.py",
        "--student-dir", str(base_dir),
        "--out-dir", str(out_dir),
        "--progress-file", str(work / "progress.json"),
        "--steps", str(steps),
        "--batch-size", str(batch_size),
        "--grad-accum", str(grad_accum),
        "--rank", "24",
        "--alpha", "24.0",
        "--lr", "1.0e-4",
        "--bf16-kl-weight", "0.40",
        "--s22-kl-weight", "0.15",
        "--eval-every", "250",
        "--enc-top-layers", "8",
    ]
    print(f"[BATCH-C MODAL L40S] Launching: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, cwd="/root/batch_c", check=False)
    vol.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"Batch C failed with exit code {proc.returncode}")
    elapsed = round(time.perf_counter() - t0, 1)
    print(f"[BATCH-C MODAL DONE] elapsed={elapsed}s out={out_dir}", flush=True)
    return {"status": "ok", "elapsed_s": elapsed, "out_dir": str(out_dir)}


@app.local_entrypoint()
def main(steps: int = 1500, batch_size: int = 4, grad_accum: int = 2) -> None:
    res = run_batch_c.remote(steps=steps, batch_size=batch_size, grad_accum=grad_accum)
    print("[MODAL ENTRYPOINT DONE]", res, flush=True)
