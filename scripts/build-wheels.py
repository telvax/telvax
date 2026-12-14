#!/usr/bin/env python3
"""Makes the PyPI wheels of `telvax-cli` from the release archives, without building anything.

    scripts/build-wheels.py <version> <folder with telvax-<target>.tar.gz/.zip> <output folder>

A wheel holds `telvax` and `tvpm` as scripts, so `pip`, `pipx` and `uv tool` put them on PATH. Its
platform tag is read from the programs themselves: the newest glibc or the oldest macOS they ask for.
"""

import base64
import hashlib
import io
import re
import struct
import sys
import tarfile
import zipfile
from pathlib import Path

NAME = "telvax-cli"
DIST = "telvax_cli"
ARCH = {"x86_64": "x86_64", "aarch64": "aarch64"}


def pep440(version):
    """1.1.0-rc.1 is 1.1.0rc1 to Python."""
    match = re.fullmatch(r"(\d+\.\d+\.\d+)(?:-(alpha|beta|rc)\.(\d+))?", version)
    if not match:
        raise SystemExit(f"not a version PyPI can take: {version}")
    base, kind, number = match.groups()
    return base + ({"alpha": "a", "beta": "b", "rc": "rc"}[kind] + number if kind else "")


def glibc(binary):
    found = [(int(a), int(b)) for a, b in re.findall(rb"GLIBC_(\d+)\.(\d+)", binary)]
    if not found:
        raise SystemExit("no glibc version in a Linux program")
    return max(found)


def macos(binary):
    """The minimum macOS of a 64-bit Mach-O, from its load commands."""
    magic, _, _, _, count = struct.unpack_from("<5I", binary)
    if magic != 0xFEEDFACF:
        raise SystemExit("not a 64-bit Mach-O program")
    at = 32
    for _ in range(count):
        command, size = struct.unpack_from("<2I", binary, at)
        # LC_BUILD_VERSION and LC_VERSION_MIN_MACOSX: the version is 0xMMMMmmpp.
        if command in (0x32, 0x24):
            packed = struct.unpack_from("<I", binary, at + (12 if command == 0x32 else 8))[0]
            return packed >> 16, (packed >> 8) & 0xFF
        at += size
    raise SystemExit("no minimum macOS version in the program")


def platform_tag(target, binaries):
    arch = target.split("-")[0]
    if target.endswith("-unknown-linux-gnu"):
        major, minor = max(glibc(b) for b in binaries)
        return f"manylinux_{major}_{minor}_{ARCH[arch]}"
    if target.endswith("-apple-darwin"):
        major, minor = max(macos(b) for b in binaries)
        # From macOS 11 on, the tags name only the major version.
        if major >= 11:
            minor = 0
        return f"macosx_{major}_{minor}_{'arm64' if arch == 'aarch64' else arch}"
    if target == "x86_64-pc-windows-msvc":
        return "win_amd64"
    raise SystemExit(f"unknown target {target}")


def programs(archive):
    """The (name, bytes) of the programs in a release archive."""
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            return [(n, z.read(n)) for n in ("telvax.exe", "tvpm.exe")]
    with tarfile.open(archive) as t:
        return [(n, t.extractfile(n).read()) for n in ("telvax", "tvpm")]


def wheel(version, target, files, out):
    tag = f"py3-none-{platform_tag(target, [data for _, data in files])}"
    info = f"{DIST}-{version}.dist-info"
    readme = (Path(__file__).resolve().parent.parent / "packaging" / "pypi.md").read_text()
    metadata = (
        "Metadata-Version: 2.1\n"
        f"Name: {NAME}\n"
        f"Version: {version}\n"
        "Summary: The Telvax language: the `telvax` command and the `tvpm` package manager\n"
        "Home-page: https://github.com/telvax/telvax\n"
        "License: MIT OR Apache-2.0\n"
        "Description-Content-Type: text/markdown\n"
        f"\n{readme}"
    )
    entries = [(f"{DIST}-{version}.data/scripts/{n}", data, 0o755) for n, data in files]
    entries.append((f"{info}/METADATA", metadata.encode(), 0o644))
    wheel_file = f"Wheel-Version: 1.0\nGenerator: build-wheels\nRoot-Is-Purelib: false\nTag: {tag}\n"
    entries.append((f"{info}/WHEEL", wheel_file.encode(), 0o644))
    record = io.StringIO()
    for path, data, _ in entries:
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        record.write(f"{path},sha256={digest},{len(data)}\n")
    record.write(f"{info}/RECORD,,\n")
    entries.append((f"{info}/RECORD", record.getvalue().encode(), 0o644))
    result = out / f"{DIST}-{version}-{tag}.whl"
    with zipfile.ZipFile(result, "w", zipfile.ZIP_DEFLATED) as z:
        for path, data, mode in entries:
            item = zipfile.ZipInfo(path, date_time=(2020, 1, 1, 0, 0, 0))
            item.external_attr = (0o100000 | mode) << 16
            item.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(item, data)
    return result


def main(argv):
    if len(argv) != 3:
        raise SystemExit(__doc__)
    version, source, out = pep440(argv[0]), Path(argv[1]), Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    archives = [*source.glob("telvax-*.tar.gz"), *source.glob("telvax-*.zip")]
    # Only the full build: `telvax-lite-...` and `telvax-onnx-...` are not on PyPI.
    wanted = re.compile(r"telvax-((?:x86_64|aarch64)-[a-z0-9-]+?)\.(?:tar\.gz|zip)")
    made = 0
    for archive in sorted(archives):
        match = wanted.fullmatch(archive.name)
        if match:
            print(wheel(version, match[1], programs(archive), out))
            made += 1
    if not made:
        raise SystemExit(f"no release archive in {source}")


if __name__ == "__main__":
    main(sys.argv[1:])
