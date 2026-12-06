#!/usr/bin/env python3
"""Chime 5-Layer End-to-End Release Regression Gate Orchestrator (`make gate-fast` / `make release-gate`).

Layers:
  L0: Static & Cross-Platform Contracts (`make lint`, Rust unit tests, iOS feature checks, `make swift-test`)
  L1: Real-Bundle Keyboard E2E (single-char exhaustiveness, ue<->ve, Shuangpin, legacy migration,
      human-cadence CPU/latency hard gate, and Blind Holdout-1010 Top-1 >= 92.0%)
  L2: Frozen Golden Voice Suite (anti-echo, streaming `live_preview=true`, 0.6B + Pro 1.7B,
      zero consecutive punctuation, zero comma spam, latency redlines)
  L3: Cold-Install, Hot-Update Delta Preservation, Codesign & macOS 14.0 AIR Sandbox Gate
  L4: Optional Post-Publish Online PM-13 Manifest Verification (`--verify-online`)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple


def run_step(title: str, cmd: List[str], cwd: Path) -> Tuple[int, str]:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}", flush=True)
    t0 = time.monotonic()
    res = subprocess.run(cmd, cwd=cwd)
    dt = time.monotonic() - t0
    if res.returncode != 0:
        print(f"[FAIL] {title} exited {res.returncode} ({dt:.1f}s)", file=sys.stderr, flush=True)
    else:
        print(f"[PASS] {title} ({dt:.1f}s)", flush=True)
    return res.returncode, ""


def run_l1_cpu_gate(repo_root: Path, max_total_cpu_pct: float) -> int:
    title = f"[L1-CPU] Human-Cadence Typing CPU & Latency Gate (max total CPU <= {max_total_cpu_pct:.1f}%)"
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}", flush=True)

    env = dict(**os.environ, MLX_RS_METAL_PATH="/tmp/chime-mlx-metallib")
    # Compile release test binary first so compilation CPU is NOT counted in runtime CPU!
    build = subprocess.run(
        [
            "cargo",
            "test",
            "-p",
            "chime-core",
            "--release",
            "--test",
            "e2e_release_gate",
            "--no-run",
            "--message-format=json",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
    )
    if build.returncode != 0:
        print(build.stderr, file=sys.stderr)
        return build.returncode

    exe_path = None
    for line in build.stdout.splitlines():
        if '"executable"' in line:
            try:
                obj = json.loads(line)
                if obj.get("executable"):
                    exe_path = obj["executable"]
            except json.JSONDecodeError:
                pass
    if not exe_path:
        print("ERROR: failed to resolve e2e_release_gate binary path", file=sys.stderr)
        return 1

    ru_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.monotonic()
    run = subprocess.run(
        [exe_path, "e2e_keyboard_cpu_and_latency_gate", "--ignored", "--nocapture"],
        cwd=repo_root,
        env=env,
    )
    wall_s = max(time.monotonic() - t0, 0.001)
    ru_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    user_s = ru_after.ru_utime - ru_before.ru_utime
    sys_s = ru_after.ru_stime - ru_before.ru_stime
    total_cpu_s = user_s + sys_s
    total_cpu_pct = (total_cpu_s / wall_s) * 100.0
    print(
        f"  [CPU TELEMETRY] wall={wall_s:.2f}s user={user_s:.2f}s sys={sys_s:.2f}s "
        f"total_cpu={total_cpu_s:.2f}s ({total_cpu_pct:.1f}% CPU, limit={max_total_cpu_pct:.1f}%)",
        flush=True,
    )
    if run.returncode != 0:
        print("[FAIL] L1 typing accuracy/latency assertions failed", file=sys.stderr)
        return run.returncode
    if total_cpu_pct > max_total_cpu_pct:
        print(
            f"[FAIL] Typing CPU regression: {total_cpu_pct:.1f}% > {max_total_cpu_pct:.1f}% "
            f"(pre-v0.26.2 baseline was ~24.7% on M4/M5 and ~40% on M2 Air)",
            file=sys.stderr,
        )
        return 1
    print(f"[PASS] {title}", flush=True)
    return 0


def run_l1_holdout_accuracy_gate(repo_root: Path, min_top1_pct: float) -> int:
    title = f"[L1-ACC] Keyboard Blind Holdout-1010 Route-A Accuracy Gate (Top-1 >= {min_top1_pct:.2f}%)"
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}", flush=True)
    t0 = time.monotonic()
    env = dict(**os.environ, MLX_RS_METAL_PATH="/tmp/chime-mlx-metallib")
    res = subprocess.run(
        [
            "cargo",
            "run",
            "--release",
            "-p",
            "chime-cli",
            "--",
            "bench",
            "--route-a",
            "--beam-width",
            "8",
            "benchmarks/test_holdout.tsv",
            "--dict",
            "dist/core.imedict",
            "--neural",
            "dist/base_neural",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
    )
    dt = time.monotonic() - t0
    print(res.stdout, flush=True)
    if res.returncode != 0:
        print(res.stderr, file=sys.stderr)
        return res.returncode

    m = re.search(r"TOTAL\s*/\s*OVERALL\s+\d+\s+([0-9.]+)%", res.stdout)
    if not m:
        m = re.search(r"Top-1:\s*\d+/\d+\s*\(([0-9.]+)%\)", res.stdout)
    if not m:
        print("ERROR: could not parse Top-1 percentage from `make bench-test` output", file=sys.stderr)
        return 1
    top1 = float(m.group(1))
    print(f"  [HOLDOUT TELEMETRY] Top-1={top1:.2f}% (min={min_top1_pct:.2f}%, {dt:.1f}s)", flush=True)
    if top1 < min_top1_pct:
        print(f"[FAIL] Holdout Top-1 regression: {top1:.2f}% < {min_top1_pct:.2f}%", file=sys.stderr)
        return 1
    print(f"[PASS] {title}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Chime 5-Layer End-to-End Release Regression Gate")
    ap.add_argument("--mode", choices=["fast", "full"], default="fast", help="fast (inner loop) or full (pre-release)")
    ap.add_argument("--max-cpu-pct", type=float, default=10.0, help="Max total CPU%% during L1 typing gate")
    ap.add_argument("--min-holdout-top1", type=float, default=91.0, help="Min Holdout-1010 Top-1%% in full mode")
    ap.add_argument("--verify-online", action="store_true", help="Also run L4 HTTP 200 online manifest gate")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    t_start = time.monotonic()

    # L0: Static, Cross-Platform & Swift/FFI Contracts
    rc, _ = run_step("[L0-1] Rust Clippy Pedantic Lint (`make lint`)", ["make", "lint"], repo_root)
    if rc != 0:
        return rc
    rc, _ = run_step("[L0-2] Rust Workspace Unit Tests (`cargo test --workspace --lib`)", ["cargo", "test", "--workspace", "--lib"], repo_root)
    if rc != 0:
        return rc
    if args.mode == "full":
        rc, _ = run_step(
            "[L0-3] iOS Feature Profile Matrix (Keyboard-only + Voice-MLX)",
            [
                "sh",
                "-c",
                "cargo check -p chime-ffi --no-default-features && cargo check -p chime-ffi --no-default-features --features voice-mlx",
            ],
            repo_root,
        )
        if rc != 0:
            return rc
    rc, _ = run_step("[L0-4] macOS Swift XCTests & C-ABI Contracts (`make swift-test`)", ["make", "swift-test"], repo_root)
    if rc != 0:
        return rc

    # L1: Real-Bundle Keyboard E2E Contracts (+ CPU/Latency & Holdout-1010 in full mode)
    rc, _ = run_step(
        "[L1-1] Real-Bundle Keyboard Functional E2E (single-char exhaustiveness, ue<->ve, Shuangpin, migration)",
        [
            "cargo",
            "test",
            "-p",
            "chime-core",
            "--release",
            "--test",
            "e2e_release_gate",
            "e2e_keyboard_functional_contracts",
            "--",
            "--ignored",
            "--nocapture",
        ],
        repo_root,
    )
    if rc != 0:
        return rc

    if args.mode == "full":
        rc = run_l1_cpu_gate(repo_root, args.max_cpu_pct)
        if rc != 0:
            return rc
        rc = run_l1_holdout_accuracy_gate(repo_root, args.min_holdout_top1)
        if rc != 0:
            return rc

    # L2: Frozen Golden Voice Suite (streaming + anti-echo + punct lattice + all packs in full mode)
    voice_cmd = ["python3", "tools/local_regression_gate.py"]
    if args.mode == "full":
        voice_cmd.extend(["--require-golden", "--all-packs"])
    rc, _ = run_step("[L2] Frozen Golden Voice Suite (Anti-Echo + Streaming + Punct Lattice)", voice_cmd, repo_root)
    if rc != 0:
        return rc

    # L3: Cold-Install, Hot-Update Delta Preservation, Codesign & macOS 14.0 AIR Sandbox
    rc, _ = run_step(
        "[L3] Upgrade, Hot-Delta Preservation, Codesign & macOS 14.0 AIR Sandbox",
        ["python3", "tools/e2e_upgrade_sandbox.py"],
        repo_root,
    )
    if rc != 0:
        return rc

    # L4: Optional Online Manifest Gate
    if args.verify_online:
        rc, _ = run_step(
            "[L4] PM-13 Online Release Manifest HTTP 200 Verification",
            ["python3", "tools/verify_release_manifest.py"],
            repo_root,
        )
        if rc != 0:
            return rc

    total_s = time.monotonic() - t_start
    print(
        f"\n{'#' * 72}\n[RELEASE GATE PASSED] mode={args.mode} total_time={total_s:.1f}s\n{'#' * 72}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
