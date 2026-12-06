#!/usr/bin/env python3
"""
DES-372 End-to-End 3-Stage Multilingual Voice Self-Repair Pipeline on Modal 1x H100 (80 GB).

Runs all 3 stages cleanly in one container (~15-18 min, ~$1.20) with persistent `chime-train-vol`
caching & checkpoint commits after every stage, plus immediate Hugging Face Hub pushes:
  - Stage 1 (~6-8 min): `synth_v31_self_repair_14b.py` — Qwen/Qwen3-14B BF16 batched synthesis of
    ~7,000 multilingual (EN, ZH, CN-EN) spoken self-repair + Hard Negative pairs, strictly filtered
    against `benchmarks/voice_self_repair_eval_100.jsonl` -> HF Hub `voice/datasets/v31_self_repair_14b.jsonl`.
  - Stage 2A (~1.5 min): `train_v31_edit_tagger_v8_router.py` — Frozen 84-tensor production v3
    backbone + 5-tensor 4-probe attention-pooling `SemanticRepairRouter` (~2.1 MB BF16, 0% chance
    of v3 regression) -> HF Hub `voice/edit_tagger_v8_router_bpe6l_q4_bf16/`.
  - Stage 2B (~6-8 min): `colab_train_rewrite_lora.py` — Warm-started from Wave 6 Rewrite LoRA
    (112/112 modules), jointly trained on Wave 6 rewrite anchors + Stage 1 voice self-repairs,
    evaluated on BOTH Wave 6 heldout probes AND the 100-case blind self-repair eval suite ->
    HF Hub `rewrite/qwen3_17b_rewrite_r16_v2/`.

Usage:
    modal run tools/modal_run_des372_self_repair.py
    modal run tools/modal_run_des372_self_repair.py --stages 2a,2b
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import time

import modal

APP_NAME = "chime-des372-self-repair-h100"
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
    .add_local_file("tools/synth_v31_self_repair_14b.py", remote_path="/root/des372/synth_v31_self_repair_14b.py")
    .add_local_file("tools/synth_v32_action_and_cross_14b.py", remote_path="/root/des372/synth_v32_action_and_cross_14b.py")
    .add_local_file("tools/synth_v33_itn_and_multisent_14b.py", remote_path="/root/des372/synth_v33_itn_and_multisent_14b.py")
    .add_local_file("tools/train_v29_bidir_edit_tagger.py", remote_path="/root/des372/train_v29_bidir_edit_tagger.py")
    .add_local_file("tools/train_v31_edit_tagger_v8_router.py", remote_path="/root/des372/train_v31_edit_tagger_v8_router.py")
    .add_local_file("tools/colab_train_rewrite_lora.py", remote_path="/root/des372/colab_train_rewrite_lora.py")
    .add_local_file("benchmarks/voice_self_repair_eval_100.jsonl", remote_path="/root/des372/voice_self_repair_eval_100.jsonl")
    .add_local_file("benchmarks/voice_cross_sentence_eval_20.jsonl", remote_path="/root/des372/voice_cross_sentence_eval_20.jsonl")
    .add_local_file("benchmarks/voice_itn_and_multisent_eval_30.jsonl", remote_path="/root/des372/voice_itn_and_multisent_eval_30.jsonl")
)


def _run_step(name: str, cmd: list[str], env: dict[str, str]) -> None:
    print(f"\n{'=' * 72}\n[DES-372] Starting {name}\n  cmd: {' '.join(cmd)}\n{'=' * 72}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, cwd="/root/des372", check=False)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Stage {name} failed with exit code {proc.returncode} after {elapsed:.1f}s")
    print(f"[DES-372] Completed {name} in {elapsed:.1f}s", flush=True)


@app.function(
    image=image,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("chime-hf-token")],
    gpu="H100",
    cpu=8,
    memory=65536,
    timeout=3600,
)
def run_pipeline(stages: str = "1,2a,2b", synth_rounds: int = 65, rewrite_steps: int = 900) -> dict:
    t_all = time.perf_counter()
    selected = {s.strip().lower() for s in stages.split(",") if s.strip()}

    work_dir = pathlib.Path("/vol/des372_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    hf_cache = pathlib.Path("/vol/hf_cache")
    hf_cache.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["HF_HOME"] = str(hf_cache)
    env["HF_HUB_CACHE"] = str(hf_cache / "hub")
    env["HF_HUB_DISABLE_XET"] = "1"
    env["DISABLE_KERNELS"] = "1"
    env["USE_KERNELS"] = "0"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONPATH"] = "/root/des372"

    assert env.get("HF_TOKEN"), "Missing HF_TOKEN from Modal secret chime-hf-token"
    subprocess.run(["nvidia-smi"], check=False)

    eval_suite = "/root/des372/voice_self_repair_eval_100.jsonl"
    synth_jsonl = str(work_dir / "v31_self_repair_14b.jsonl")

    if "1" in selected:
        if pathlib.Path(synth_jsonl).is_file() and pathlib.Path(synth_jsonl).stat().st_size > 200_000:
            print(f"[DES-372] Reusing cached Stage 1 corpus: {synth_jsonl}", flush=True)
        else:
            _run_step(
                "Stage 1: Qwen3-14B Multilingual Self-Repair Corpus Synthesis",
                [
                    sys.executable,
                    "-u",
                    "/root/des372/synth_v31_self_repair_14b.py",
                    "--work-dir",
                    str(work_dir),
                    "--out-jsonl",
                    synth_jsonl,
                    "--eval-blocklist",
                    eval_suite,
                    "--rounds",
                    str(synth_rounds),
                    "--batch-size",
                    "32",
                ],
                env,
            )
            vol.commit()

    if "1mix" in selected:
        _run_step(
            "Stage 1-Mix: Append CN-EN Code-Switched Self-Repair Rows (Qwen3-14B)",
            [
                sys.executable,
                "-u",
                "/root/des372/synth_v31_self_repair_14b.py",
                "--work-dir",
                str(work_dir),
                "--out-jsonl",
                synth_jsonl,
                "--eval-blocklist",
                eval_suite,
                "--only-lang",
                "mixed",
                "--append",
                "--rounds",
                "80",
                "--batch-size",
                "32",
            ],
            env,
        )
        vol.commit()

    if "2a" in selected:
        _run_step(
            "Stage 2A: Frozen-v3 BidirEditTagger v8b Transformer Semantic Repair Router",
            [
                sys.executable,
                "-u",
                "/root/des372/train_v31_edit_tagger_v8_router.py",
                "--work-dir",
                str(work_dir),
                "--out-dir",
                str(work_dir / "out_edit_tagger_v8"),
                "--repair-jsonl",
                synth_jsonl,
                "--eval-suite",
                eval_suite,
                "--steps",
                "2400",
                "--batch-size",
                "64",
                "--lr",
                "6e-4",
                "--hf-subdir",
                "voice/edit_tagger_v8_router_bpe6l_q4_bf16",
            ],
            env,
        )
        vol.commit()

    if "2b" in selected:
        _run_step(
            "Stage 2B: Unified Qwen3-1.7B Rewrite + Voice-Repair Rank-16 LoRA",
            [
                sys.executable,
                "-u",
                "/root/des372/colab_train_rewrite_lora.py",
                "--work-dir",
                str(work_dir / "rewrite_v2"),
                "--target-pairs",
                "450",
                "--steps",
                str(rewrite_steps),
                "--batch-size",
                "8",
                "--grad-accum",
                "2",
                "--lr",
                "1e-4",
                "--warm-start-hf-lora",
                "rewrite/qwen3_17b_rewrite_r16_v1/rewrite_lora.safetensors",
                "--voice-repair-jsonl",
                synth_jsonl,
                "--eval-repair-suite",
                eval_suite,
                "--hf-subdir",
                "rewrite/qwen3_17b_rewrite_r16_v2",
            ],
            env,
        )
        vol.commit()

    if "2b_gate" in selected:
        import shutil

        rw_v3 = work_dir / "rewrite_v3"
        rw_v3.mkdir(parents=True, exist_ok=True)
        cached_pairs = work_dir / "rewrite_v2" / "rewrite_pairs_14b.jsonl"
        dst_pairs = rw_v3 / "rewrite_pairs_14b.jsonl"
        if cached_pairs.is_file() and not dst_pairs.is_file():
            shutil.copy2(cached_pairs, dst_pairs)
            print(f"[DES-372] Reused cached Wave-6 rewrite pairs -> {dst_pairs}", flush=True)
        _run_step(
            "Stage 2B-Gate: Unified Qwen3-1.7B Rewrite + 1-Token KEEP/EDIT Self-Repair Gate LoRA v3",
            [
                sys.executable,
                "-u",
                "/root/des372/colab_train_rewrite_lora.py",
                "--work-dir",
                str(rw_v3),
                "--target-pairs",
                "450",
                "--steps",
                str(rewrite_steps),
                "--batch-size",
                "8",
                "--grad-accum",
                "2",
                "--lr",
                "1e-4",
                "--warm-start-hf-lora",
                "rewrite/qwen3_17b_rewrite_r16_v1/rewrite_lora.safetensors",
                "--voice-repair-jsonl",
                synth_jsonl,
                "--v13-clean-dir",
                str(work_dir / "hf_v13_extracted"),
                "--self-repair-gate",
                "--eval-repair-suite",
                eval_suite,
                "--hf-subdir",
                "rewrite/qwen3_17b_rewrite_r16_v3",
            ],
            env,
        )
        vol.commit()

    if "1v32" in selected:
        v32_jsonl = str(work_dir / "v32_action_and_cross_14b.jsonl")
        _run_step(
            "Stage 1-v32: Synthesize Action-Reversal & Cross-Sentence Self-Repair Corpus (Qwen3-14B)",
            [
                sys.executable,
                "-u",
                "/root/des372/synth_v32_action_and_cross_14b.py",
                "--work-dir",
                str(work_dir),
                "--out-jsonl",
                v32_jsonl,
                "--eval-blocklist",
                eval_suite,
                "--rounds",
                "42",
                "--batch-size",
                "32",
            ],
            env,
        )
        vol.commit()

    if "2b_v4" in selected:
        import shutil

        rw_v4 = work_dir / "rewrite_v4"
        rw_v4.mkdir(parents=True, exist_ok=True)
        cached_pairs = work_dir / "rewrite_v2" / "rewrite_pairs_14b.jsonl"
        dst_pairs = rw_v4 / "rewrite_pairs_14b.jsonl"
        if cached_pairs.is_file() and not dst_pairs.is_file():
            shutil.copy2(cached_pairs, dst_pairs)
            print(f"[DES-372] Reused cached Wave-6 rewrite pairs -> {dst_pairs}", flush=True)
        v32_jsonl = str(work_dir / "v32_action_and_cross_14b.jsonl")
        _run_step(
            "Stage 2B-v4: Unified Rewrite + Intra/Cross-Sentence 1-Token Gate LoRA v4 (bs=16, ft_w=4.0)",
            [
                sys.executable,
                "-u",
                "/root/des372/colab_train_rewrite_lora.py",
                "--work-dir",
                str(rw_v4),
                "--target-pairs",
                "450",
                "--steps",
                str(rewrite_steps),
                "--batch-size",
                "16",
                "--grad-accum",
                "1",
                "--lr",
                "1e-4",
                "--first-token-weight",
                "4.0",
                "--warm-start-hf-lora",
                "rewrite/qwen3_17b_rewrite_r16_v1/rewrite_lora.safetensors",
                "--voice-repair-jsonl",
                synth_jsonl,
                "--extra-repair-jsonl",
                v32_jsonl,
                "--v13-clean-dir",
                str(work_dir / "hf_v13_extracted"),
                "--self-repair-gate",
                "--eval-repair-suite",
                eval_suite,
                "--hf-subdir",
                "rewrite/qwen3_17b_rewrite_r16_v4",
            ],
            env,
        )
        vol.commit()

    if "1v33" in selected:
        v33_jsonl = str(work_dir / "v33_itn_and_multisent_14b.jsonl")
        _run_step(
            "Stage 1-v33: Synthesize General ASR ITN & Multi-Sentence Self-Repair Corpus (Qwen3-14B)",
            [
                sys.executable,
                "-u",
                "/root/des372/synth_v33_itn_and_multisent_14b.py",
                "--work-dir",
                str(work_dir),
                "--out-jsonl",
                v33_jsonl,
                "--eval-blocklist",
                eval_suite,
                "--eval-blocklist",
                "/root/des372/voice_cross_sentence_eval_20.jsonl",
                "--eval-blocklist",
                "/root/des372/voice_itn_and_multisent_eval_30.jsonl",
                "--rounds",
                "55",
                "--batch-size",
                "32",
            ],
            env,
        )
        vol.commit()

    if "2b_v5" in selected:
        import shutil

        rw_v5 = work_dir / "rewrite_v5"
        rw_v5.mkdir(parents=True, exist_ok=True)
        cached_pairs = work_dir / "rewrite_v2" / "rewrite_pairs_14b.jsonl"
        dst_pairs = rw_v5 / "rewrite_pairs_14b.jsonl"
        if cached_pairs.is_file() and not dst_pairs.is_file():
            shutil.copy2(cached_pairs, dst_pairs)
            print(f"[DES-372] Reused cached Wave-6 rewrite pairs -> {dst_pairs}", flush=True)
        v32_jsonl = str(work_dir / "v32_action_and_cross_14b.jsonl")
        v33_jsonl = str(work_dir / "v33_itn_and_multisent_14b.jsonl")
        _run_step(
            "Stage 2B-v5: Unified Rewrite + ITN + Multi-Sentence + Cross-Sentence 1-Token Gate LoRA v5",
            [
                sys.executable,
                "-u",
                "/root/des372/colab_train_rewrite_lora.py",
                "--work-dir",
                str(rw_v5),
                "--target-pairs",
                "450",
                "--steps",
                str(rewrite_steps),
                "--batch-size",
                "16",
                "--grad-accum",
                "1",
                "--lr",
                "1e-4",
                "--first-token-weight",
                "4.0",
                "--warm-start-hf-lora",
                "rewrite/qwen3_17b_rewrite_r16_v1/rewrite_lora.safetensors",
                "--voice-repair-jsonl",
                synth_jsonl,
                "--extra-repair-jsonl",
                v32_jsonl,
                "--extra-repair-jsonl",
                v33_jsonl,
                "--v13-clean-dir",
                str(work_dir / "hf_v13_extracted"),
                "--self-repair-gate",
                "--eval-repair-suite",
                eval_suite,
                "--eval-itn-suite",
                "/root/des372/voice_itn_and_multisent_eval_30.jsonl",
                "--hf-subdir",
                "rewrite/qwen3_17b_rewrite_r16_v5",
            ],
            env,
        )
        vol.commit()

    total_s = round(time.perf_counter() - t_all, 1)
    print(f"\n[DES-372 ALL STAGES DONE] stages={sorted(selected)} total_elapsed={total_s}s", flush=True)
    return {"stages": sorted(selected), "total_elapsed_s": total_s}


@app.local_entrypoint()
def main(stages: str = "1,2a,2b", synth_rounds: int = 65, rewrite_steps: int = 900) -> None:
    res = run_pipeline.remote(stages=stages, synth_rounds=synth_rounds, rewrite_steps=rewrite_steps)
    print("MODAL_DES372_RESULT:", res)
