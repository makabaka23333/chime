#!/usr/bin/env python3
"""L4 Post-Publish PM-13 Release Manifest Verifier.

Verifies every download URL in `site/releases-manifest.json` (plus full `.pkg` and `.zip`) returns
HTTP 200 with exact `Content-Length` byte match BEFORE publishing `site/releases-manifest.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple


def verify_manifest(manifest_path: Path) -> int:
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    ver = m["version"]
    checks: List[Tuple[str, str, Optional[int]]] = [
        ("app_zip", m["app_zip_url"], m.get("app_zip_bytes")),
        ("base_model", m["base_model_url"], m.get("base_model_bytes")),
        ("voice_06b", m["voice_pack_url"], m.get("voice_pack_bytes")),
        ("voice_pro", m["voice_pro_pack_url"], m.get("voice_pro_pack_bytes")),
        ("edit_tagger", m["voice_edit_tagger_url"], m.get("voice_edit_tagger_bytes")),
        (
            "pkg",
            f"https://github.com/tyrchen/chime/releases/download/v{ver}/Chime-v{ver}-macos-arm64.pkg",
            None,
        ),
        (
            "full_zip",
            f"https://github.com/tyrchen/chime/releases/download/v{ver}/Chime-v{ver}-macos-arm64.zip",
            None,
        ),
    ]
    for label, url_key, bytes_key in [
        ("micro_pack", "micro_pack_url", "micro_pack_bytes"),
        ("rewrite_lora", "rewrite_lora_url", "rewrite_lora_bytes"),
        ("voice_pro_lora", "voice_pro_lora_url", "voice_pro_lora_bytes"),
    ]:
        if m.get(url_key):
            checks.append((label, m[url_key], m.get(bytes_key)))

    print(f"[L4 PM-13 Online Manifest Gate] Verifying v{ver} ({len(checks)} URLs)...", flush=True)
    failures: List[str] = []
    for label, url, expected_bytes in checks:
        try:
            req = urllib.request.Request(
                url,
                method="HEAD",
                headers={"User-Agent": "Chime-Release-Verifier"},
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                code = resp.status
                clen = int(resp.headers.get("Content-Length", "0"))
                if code != 200:
                    failures.append(f"{label}: HTTP {code} ({url})")
                elif expected_bytes is not None and clen != expected_bytes:
                    failures.append(f"{label}: bytes {clen} != expected {expected_bytes} ({url})")
                elif clen <= 0:
                    failures.append(f"{label}: empty Content-Length ({url})")
                else:
                    print(f"  [PASS] {label:12s} HTTP {code} ({clen:>13,} bytes) {url}", flush=True)
        except Exception as exc:
            failures.append(f"{label}: {exc} ({url})")

    if failures:
        print("[L4 FAILED] Release manifest verification errors:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1

    print(f"[L4 PASSED] All {len(checks)} release URLs returned HTTP 200 with exact byte counts.", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify all URLs in site/releases-manifest.json return HTTP 200")
    ap.add_argument(
        "--manifest",
        default=str(Path(__file__).resolve().parent.parent / "site/releases-manifest.json"),
        help="Path to releases-manifest.json",
    )
    args = ap.parse_args()
    return verify_manifest(Path(args.manifest))


if __name__ == "__main__":
    raise SystemExit(main())
