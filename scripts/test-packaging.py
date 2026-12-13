#!/usr/bin/env python3
"""Tests of build-wheels.py and package-manifests.py with a fake release: python3 scripts/test-packaging.py"""

import io
import struct
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LINUX = b"\x7fELF GLIBC_2.17 GLIBC_2.35 GLIBC_2.4"
# A Mach-O header with one LC_BUILD_VERSION that asks for macOS 11.0.
MAC = struct.pack("<8I", 0xFEEDFACF, 0, 0, 2, 1, 24, 0, 0) + struct.pack("<6I", 0x32, 24, 1, 0x000B0000, 0, 0)
TARGETS = {
    "x86_64-unknown-linux-gnu": (LINUX, "manylinux_2_35_x86_64"),
    "aarch64-unknown-linux-gnu": (LINUX, "manylinux_2_35_aarch64"),
    "x86_64-apple-darwin": (MAC, "macosx_11_0_x86_64"),
    "aarch64-apple-darwin": (MAC, "macosx_11_0_arm64"),
}


def run(script, *args):
    subprocess.run([sys.executable, HERE / script, *args], check=True, stdout=subprocess.DEVNULL)


with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    for target, (program, _) in TARGETS.items():
        archive = root / f"telvax-{target}.tar.gz"
        with tarfile.open(archive, "w:gz") as t:
            for name in ("telvax", "tvpm"):
                item = tarfile.TarInfo(name)
                item.size = len(program)
                t.addfile(item, io.BytesIO(program))
        Path(f"{archive}.sha256").write_text(f"{'a' * 64}  {archive.name}\n")
    # The other builds of a release are not put on PyPI.
    (root / "telvax-lite-x86_64-unknown-linux-gnu.tar.gz").write_bytes(b"")

    run("build-wheels.py", "1.2.0-rc.1", root, root / "wheels")
    wheels = sorted(p.name for p in (root / "wheels").iterdir())
    assert wheels == sorted(f"telvax_cli-1.2.0rc1-py3-none-{tag}.whl" for _, tag in TARGETS.values()), wheels
    with zipfile.ZipFile(root / "wheels" / wheels[0]) as z:
        assert "telvax_cli-1.2.0rc1.data/scripts/telvax" in z.namelist()

    # Without the Windows build there is only the formula.
    run("package-manifests.py", "1.2.0", root, root / "no-windows")
    assert not (root / "no-windows" / "scoop").exists()
    (root / "telvax-x86_64-pc-windows-msvc.zip.sha256").write_text(f"{'b' * 64}  x.zip\n")
    run("package-manifests.py", "1.2.0", root, root / "manifests")
    formula = (root / "manifests/homebrew/Formula/telvax.rb").read_text()
    assert "v1.2.0/telvax-aarch64-apple-darwin.tar.gz" in formula and "a" * 64 in formula
    assert "b" * 64 in (root / "manifests/scoop/bucket/telvax.json").read_text()
    assert "B" * 64 in (root / "manifests/winget/Telvax.Telvax.installer.yaml").read_text()

# The Python bindings wheel uses the release tag, not the 0.0.4 development placeholder.
import importlib.util

spec = importlib.util.spec_from_file_location("set_python_version", HERE / "set-python-version.py")
setter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setter)

assert setter.pypi_version("v1.2.0") == "1.2.0"
assert setter.pypi_version("v1.2.0-rc.1") == "1.2.0rc1"

with tempfile.TemporaryDirectory() as folder:
    py = Path(folder) / "python"
    py.mkdir()
    (py / "pyproject.toml").write_text('[project]\nname = "telvax"\nversion = "0.0.4"\n')
    (py / "Cargo.toml").write_text('[package]\nname = "telvax_py"\nversion = "0.0.4"\n')
    setter.ROOT = Path(folder)
    old_argv = sys.argv
    sys.argv = ["set-python-version.py", "v1.2.0-rc.1"]
    try:
        setter.main()
    finally:
        sys.argv = old_argv
    assert 'version = "1.2.0rc1"' in (py / "pyproject.toml").read_text()
    assert 'version = "1.2.0rc1"' in (py / "Cargo.toml").read_text()

readme = (HERE.parent / "python" / "README.md").read_text()
assert 'pip install "telvax[kernel]"' in readme
release = (HERE.parent / ".github" / "workflows" / "release.yml").read_text()
assert "pypi-python" in release and "PYPI_PUBLISH_BINDINGS" in release

print("packaging: ok")
