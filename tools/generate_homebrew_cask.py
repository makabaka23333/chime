#!/usr/bin/env python3
"""Generate the Apple Silicon Homebrew Cask formula from `site/releases-manifest.json`."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "site/releases-manifest.json"
OUT_CASK = ROOT / "packaging/homebrew/Casks/chime.rb"


def main() -> None:
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    version = m["version"]
    pkg_sha256 = m["pkg_sha256"]
    cask = f'''cask "chime" do
  arch arm: "arm64"

  version "{version}"
  sha256 "{pkg_sha256}"

  url "https://github.com/tyrchen/chime/releases/download/v#{{version}}/Chime-v#{{version}}-macos-#{{arch}}.pkg",
      verified: "github.com/tyrchen/chime/"
  name "Chime"
  desc "100% offline Apple Silicon neural Chinese Pinyin IME"
  homepage "https://tyrchen.github.io/chime/"

  livecheck do
    url :url
    strategy :github_latest
  end

  depends_on macos: ">= :sonoma"
  depends_on arch: :arm64

  pkg "Chime-v#{{version}}-macos-#{{arch}}.pkg"

  uninstall pkgutil: "app.tyrchen.inputmethod.Chime.pkg",
            quit:    "app.tyrchen.inputmethod.Chime"

  zap trash: [
    "~/Library/Application Support/Chime",
    "~/Library/Input Methods/Chime.app",
    "~/Library/Preferences/app.tyrchen.inputmethod.Chime.plist",
  ]
end
'''
    OUT_CASK.parent.mkdir(parents=True, exist_ok=True)
    OUT_CASK.write_text(cask, encoding="utf-8")


if __name__ == "__main__":
    main()
