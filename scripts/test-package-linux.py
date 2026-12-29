#!/usr/bin/env python3
"""Tests scripts/package-linux.py against a synthetic local release: python3 scripts/test-package-linux.py"""

import gzip
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGETS = ("x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu")
PROGRAMS = ("telvax", "tvpm", "telvaxup")
VERSION = "1.2.0-rc.2"


def run(cmd, *, text=True, **kwargs):
    return subprocess.run(cmd, capture_output=True, text=text, **kwargs)


def check(cmd, **kwargs):
    result = run(cmd, **kwargs)
    if result.returncode != 0:
        raise AssertionError(f"{cmd} failed: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout


def make_assets(folder):
    for target in TARGETS:
        archive = folder / f"telvax-{target}.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for name in PROGRAMS:
                data = f"#!/bin/sh\necho {name} on {target}\n".encode()
                item = tarfile.TarInfo(name)
                item.size = len(data)
                item.mode = 0o755
                item.mtime = 1700000000
                tar.addfile(item, io.BytesIO(data))
        (folder / f"{archive.name}.sha256").write_text(
            f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}\n"
        )


def make_gpg_key(home):
    home.chmod(0o700)
    check(
        ["gpg", "--homedir", str(home), "--batch", "--pinentry-mode", "loopback",
         "--passphrase", "", "--quick-generate-key", "Telvax Test <test@telvax.dev>",
         "default", "default", "never"]
    )
    return check(
        ["gpg", "--homedir", str(home), "--batch", "--armor", "--export-secret-keys", "Telvax Test"]
    )


with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    assets, out = root / "assets", root / "out"
    assets.mkdir()
    make_assets(assets)

    # A corrupted checksum must be refused before anything is packaged.
    bad_assets = root / "bad"
    shutil.copytree(assets, bad_assets)
    sha = bad_assets / "telvax-x86_64-unknown-linux-gnu.tar.gz.sha256"
    sha.write_text("0" * 64 + "  telvax-x86_64-unknown-linux-gnu.tar.gz\n")
    result = run([sys.executable, HERE / "package-linux.py", VERSION, bad_assets, root / "bad-out"])
    assert result.returncode != 0 and "checksum mismatch" in result.stderr, result.stderr

    check([sys.executable, HERE / "package-linux.py", VERSION, assets, out])
    deb_version = VERSION.replace("-", "~")
    debs = [out / f"telvax_{deb_version}_{a}.deb" for a in ("amd64", "arm64")]
    rpms = [out / f"telvax-{deb_version}-1.{a}.rpm" for a in ("x86_64", "aarch64")]
    pkgs = [out / f"telvax-{deb_version}-1-{a}.pkg.tar.zst" for a in ("x86_64", "aarch64")]
    for file in debs + rpms + pkgs + [out / "PKGBUILD", out / "install-telvax.sh", out / "README.md"]:
        assert file.is_file() and file.stat().st_size > 0, file
    pkgbuild = (out / "PKGBUILD").read_text()
    for target in TARGETS:
        digest = hashlib.sha256((assets / f"telvax-{target}.tar.gz").read_bytes()).hexdigest()
        assert digest in pkgbuild, target

    if shutil.which("dpkg-deb"):
        for deb in debs:
            listing = check(["dpkg-deb", "-c", deb])
            assert "./usr/bin/telvax" in listing and "./usr/bin/tvpm" in listing and "./usr/bin/telvaxup" in listing, listing
            assert "./usr/share/doc/telvax/copyright" in listing, listing
            info = check(["dpkg-deb", "-I", deb])
            assert "Depends: libc6 (>= 2.35)" in info
            assert "Homepage: https://github.com/telvax/telvax" in info
            assert "License: MIT OR Apache-2.0" in info
            assert f"Version: {deb_version}" in info
    if shutil.which("rpm"):
        for rpm in rpms:
            listing = check(["rpm", "-qlp", rpm])
            assert listing.split() == ["/usr/bin/telvax", "/usr/bin/tvpm", "/usr/bin/telvaxup"], listing
            requires = check(["rpm", "-qp", "--requires", rpm])
            assert "glibc >= 2.35" in requires
            verified = check(["rpm", "-Kv", rpm])
            # Older rpm prints an MD5 line in addition to the two SHA256 digests.
            assert "BAD" not in verified and verified.count("OK") >= 2, verified
            assert verified.count("SHA256 digest: OK") == 2, verified
        cpio = subprocess.run(["rpm2cpio", rpms[0]], capture_output=True, check=True).stdout
        listed = check(["cpio", "-t"], input=cpio.decode("latin1"), text=True)
        assert "./usr/bin/telvax" in listed and "./usr/bin/tvpm" in listed and "./usr/bin/telvaxup" in listed, listed
    if shutil.which("zstd"):
        for pkg in pkgs:
            listing = check(["tar", "--zstd", "-tf", pkg])
            assert ".PKGINFO" in listing and "usr/bin/telvax" in listing and "usr/bin/tvpm" in listing and "usr/bin/telvaxup" in listing
            pkginfo = check(["tar", "--zstd", "-xOf", pkg, ".PKGINFO"])
            assert "pkgdesc =" in pkginfo and "license = MIT OR Apache-2.0" in pkginfo
            assert "depend = glibc>=2.35" in pkginfo

    # APT: Release hashes cover the Packages files of both architectures.
    release = (out / "dists/stable/Release").read_text()
    assert "Architectures: amd64 arm64" in release and "\nSHA256:\n" in release
    for arch in ("amd64", "arm64"):
        for name in ("Packages", "Packages.gz"):
            data = (out / "dists/stable/main" / f"binary-{arch}" / name).read_bytes()
            assert f"{hashlib.sha256(data).hexdigest()} {len(data):16d} main/binary-{arch}/{name}" in release
        stanza = (out / "dists/stable/main" / f"binary-{arch}" / "Packages").read_text()
        assert "Depends: libc6 (>= 2.35)" in stanza and f"Architecture: {arch}" in stanza
        assert gzip.decompress((out / "dists/stable/main" / f"binary-{arch}" / "Packages.gz").read_bytes()).decode() == stanza

    # DNF: repomd checksums cover each metadata file, and primary.xml lists both RPMs.
    repomd = ET.parse(out / "repodata/repomd.xml").getroot()
    ns = {"r": "http://linux.duke.edu/metadata/repo"}
    for data in repomd.findall("r:data", ns):
        href = data.find("r:location", ns).attrib["href"]
        checksum = data.find("r:checksum", ns).text
        raw = gzip.decompress((out / href).read_bytes())
        assert hashlib.sha256((out / href).read_bytes()).hexdigest() == checksum
        assert hashlib.sha256(raw).hexdigest() == data.find("r:open-checksum", ns).text
        if data.attrib["type"] == "primary":
            primary = ET.fromstring(raw)
            names = [p.find("{http://linux.duke.edu/metadata/common}name").text for p in primary]
            assert names.count("telvax") == 2, names

    # Arch: the repository database has one desc and one files entry per package.
    with tarfile.open(out / "telvax.db.tar.gz", "r:gz") as tar:
        names = tar.getnames()
        assert len(names) == 2 and all(n.endswith("/desc") for n in names), names
        assert b"%DEPENDS%\nglibc>=2.35" in tar.extractfile(names[0]).read()
    with tarfile.open(out / "telvax.files.tar.gz", "r:gz") as tar:
        assert len(tar.getnames()) == 2
        assert b"usr/bin/telvax" in tar.extractfile(tar.getnames()[0]).read()

    # Unsigned fallback must not create signature files.
    assert not (out / "KEY.gpg").exists() and not (out / "dists/stable/InRelease").exists()
    assert "[trusted=yes]" in (out / "install-telvax.sh").read_text()
    assert "gpgcheck=0" in (out / "README.md").read_text()
    if shutil.which("sh"):
        check(["sh", "-n", str(out / "install-telvax.sh")])

    # With a GPG key, all metadata is signed and the setup snippets switch to verification.
    if shutil.which("gpg"):
        home = root / "gnupg"
        home.mkdir()
        key = make_gpg_key(home)
        signed = root / "signed"
        env = dict(os.environ, PACKAGES_GPG_KEY=key)
        result = run([sys.executable, HERE / "package-linux.py", VERSION, assets, signed], env=env)
        assert result.returncode == 0, result.stderr
        for name in ("KEY.gpg", "dists/stable/InRelease", "dists/stable/Release.gpg",
                     "repodata/repomd.xml.asc", "telvax.db.sig"):
            assert (signed / name).is_file(), name
        for args in (
            ["--verify", str(signed / "dists/stable/InRelease")],
            ["--verify", str(signed / "repodata/repomd.xml.asc"), str(signed / "repodata/repomd.xml")],
            ["--verify", str(signed / "telvax.db.sig"), str(signed / "telvax.db.tar.gz")],
        ):
            # gpg prints signature status to stderr.
            verified = run(["gpg", "--homedir", str(home), "--batch", *args])
            assert "Good signature" in verified.stderr, verified.stderr
        setup = (signed / "install-telvax.sh").read_text()
        assert "signed-by=/usr/share/keyrings/telvax-archive-keyring.gpg" in setup
        assert "pacman-key --lsign-key " in setup and "sig=Required" in setup
        check(["sh", "-n", str(signed / "install-telvax.sh")])
        assert "gpgcheck=1" in (signed / "README.md").read_text()

print("package-linux: ok")
