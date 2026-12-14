#!/usr/bin/env python3
"""Writes the Homebrew formula, the Scoop manifest and the winget manifests of a release.

    scripts/package-manifests.py <version> <folder with the .sha256 files> <output folder>

Without the Windows checksum (that build is experimental and may fail) only the formula is written.
"""

import json
import sys
from pathlib import Path

REPO = "https://github.com/telvax/telvax"
DESCRIPTION = "A statically typed, compiled language for data, ML pipelines and AI serving"
WINDOWS = "telvax-x86_64-pc-windows-msvc.zip"
WINGET_ID = "Telvax.Telvax"


def checksum(source, asset):
    file = source / f"{asset}.sha256"
    return file.read_text().split()[0].lower() if file.is_file() else None


def formula(version, source):
    def block(target):
        asset = f"telvax-{target}.tar.gz"
        digest = checksum(source, asset)
        if not digest:
            raise SystemExit(f"no checksum of {asset}")
        return (
            f'      url "{REPO}/releases/download/v{version}/{asset}"\n'
            f'      sha256 "{digest}"\n'
        )

    return f'''class Telvax < Formula
  desc "{DESCRIPTION}"
  homepage "{REPO}"
  version "{version}"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
{block("aarch64-apple-darwin")}    end
    on_intel do
{block("x86_64-apple-darwin")}    end
  end

  on_linux do
    on_arm do
{block("aarch64-unknown-linux-gnu")}    end
    on_intel do
{block("x86_64-unknown-linux-gnu")}    end
  end

  def install
    bin.install "telvax", "tvpm"
  end

  test do
    assert_equal "telvax #{{version}}", shell_output("#{{bin}}/telvax --version").strip
  end
end
'''


def scoop(version, digest):
    manifest = {
        "version": version,
        "description": DESCRIPTION,
        "homepage": REPO,
        "license": "MIT|Apache-2.0",
        "architecture": {"64bit": {"url": f"{REPO}/releases/download/v{version}/{WINDOWS}", "hash": digest}},
        "bin": ["telvax.exe", "tvpm.exe"],
    }
    return json.dumps(manifest, indent=2) + "\n"


def winget(version, digest):
    head = f"PackageIdentifier: {WINGET_ID}\nPackageVersion: {version}\n"
    tail = "ManifestVersion: 1.6.0\n"
    return {
        f"{WINGET_ID}.yaml": head + "DefaultLocale: en-US\nManifestType: version\n" + tail,
        f"{WINGET_ID}.locale.en-US.yaml": head
        + "PackageLocale: en-US\nPublisher: Telvax\nPackageName: Telvax\n"
        + f"License: MIT OR Apache-2.0\nShortDescription: {DESCRIPTION}\nPackageUrl: {REPO}\n"
        + "ManifestType: defaultLocale\n"
        + tail,
        f"{WINGET_ID}.installer.yaml": head
        + "InstallerType: zip\nNestedInstallerType: portable\nNestedInstallerFiles:\n"
        + "- RelativeFilePath: telvax.exe\n  PortableCommandAlias: telvax\n"
        + "- RelativeFilePath: tvpm.exe\n  PortableCommandAlias: tvpm\n"
        + "Installers:\n- Architecture: x64\n"
        + f"  InstallerUrl: {REPO}/releases/download/v{version}/{WINDOWS}\n"
        + f"  InstallerSha256: {digest.upper()}\n"
        + "ManifestType: installer\n"
        + tail,
    }


def main(argv):
    if len(argv) != 3:
        raise SystemExit(__doc__)
    version, source, out = argv[0], Path(argv[1]), Path(argv[2])
    files = {"homebrew/Formula/telvax.rb": formula(version, source)}
    digest = checksum(source, WINDOWS)
    if digest:
        files["scoop/bucket/telvax.json"] = scoop(version, digest)
        for name, text in winget(version, digest).items():
            files[f"winget/{name}"] = text
    for name, text in files.items():
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(path)


if __name__ == "__main__":
    main(sys.argv[1:])
