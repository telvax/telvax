#!/usr/bin/env python3
"""Builds native Linux packages and repository metadata from a release's archives.

    scripts/package-linux.py <version> <assets_dir> <out_dir>

Reads `telvax-<target>.tar.gz` (and its `.sha256`) for x86_64 and aarch64, verifies
the checksums, and writes into <out_dir>:

  * .deb, .rpm, .pkg.tar.zst and a PKGBUILD
  * APT metadata (dists/stable/...), DNF metadata (repodata/...),
    Arch repository database (telvax.db.tar.gz, telvax.files.tar.gz)
  * install-telvax.sh and README.md with the repository configuration

Requires `dpkg-deb` and `zstd`; RPMs and repository metadata are written directly,
without rpmbuild or createrepo. When PACKAGES_GPG_KEY contains an ASCII-armored
private key (and optionally PACKAGES_GPG_PASSPHRASE), `gpg` signs the repository
metadata and KEY.gpg is exported; without it the metadata is left unsigned and the
generated snippets use the unsigned flags.
"""

import gzip
import hashlib
import html
import io
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

REPO = "https://github.com/telvax/telvax"
DESCRIPTION = "A statically typed, compiled language for data, ML pipelines and AI serving"
LONG_DESCRIPTION = (
    "Telvax is a statically typed, compiled language for data, ML pipelines and AI serving. "
    "This package provides the telvax compiler and runner and the tvpm package manager."
)
LICENSE = "MIT OR Apache-2.0"
MAINTAINER = "Telvax <maintainers@telvax.dev>"
ROOT = Path(__file__).resolve().parent.parent
BASE_URL = "https://telvax.github.io/packages"

TARGETS = {
    "x86_64-unknown-linux-gnu": {"deb": "amd64", "rpm": "x86_64", "arch": "x86_64", "lead": 1},
    "aarch64-unknown-linux-gnu": {"deb": "arm64", "rpm": "aarch64", "arch": "aarch64", "lead": 19},
}
PROGRAMS = ("telvax", "tvpm", "telvaxup")

# RPM header types.
INT16, INT32, INT64, STRING, BIN, STRING_ARRAY, I18N = 3, 4, 5, 6, 7, 8, 9
HEADER_MAGIC = b"\x8e\xad\xe8\x01\x00\x00\x00\x00"


def fail(message):
    raise SystemExit(f"error: {message}")


def need(tool):
    if not shutil.which(tool):
        fail(f"{tool} is required to build Linux packages (install it and try again)")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def run(cmd, *, text=True, **kwargs):
    result = subprocess.run(cmd, capture_output=True, text=text, **kwargs)
    if result.returncode != 0:
        fail(f"{cmd[0]} failed: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout


def versions(version):
    """Debian, RPM and Arch all use `~` to order pre-releases before the final version."""
    v = version.lstrip("v")
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:[-~][0-9A-Za-z.]+)?", v):
        fail(f"not a version such as 1.2.0 or 1.2.0-rc.1: {version}")
    return v.replace("-", "~")


def load_binaries(assets, target):
    archive = assets / f"telvax-{target}.tar.gz"
    checksum = Path(f"{archive}.sha256")
    if not archive.is_file() or not checksum.is_file():
        fail(f"missing {archive.name} or {archive.name}.sha256 in {assets}")
    want = checksum.read_text().split()[0].lower()
    got = hashlib.sha256()
    with archive.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            got.update(chunk)
    if got.hexdigest() != want:
        fail(f"checksum mismatch for {archive.name}: expected {want}, got {got.hexdigest()}")
    with tarfile.open(archive, "r:gz") as tar:
        members = {m.name.lstrip("./"): m for m in tar.getmembers()}
        if set(members) != set(PROGRAMS) or any(not m.isfile() for m in members.values()):
            fail(f"{archive.name} must contain exactly {', '.join(PROGRAMS)}")
        return {name: tar.extractfile(members[name]).read() for name in PROGRAMS}, members["telvax"].mtime


def copyright_text():
    """A Debian machine-readable copyright with the two license texts of the repository."""
    lines = [
        "Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/",
        "Upstream-Name: telvax",
        f"Upstream-Contact: {MAINTAINER}",
        f"Source: {REPO}",
        "",
        "Files: *",
        "Copyright: 2026 Telvax contributors",
        "License: MIT OR Apache-2.0",
        "",
    ]
    for name, label in (("LICENSE-MIT", "MIT"), ("LICENSE-APACHE", "Apache-2.0")):
        file = ROOT / name
        lines.append(f"License: {label}")
        if file.is_file():
            lines.extend(" " + l if l else "." for l in file.read_text().splitlines())
        else:
            lines.append(f" See {REPO}/blob/main/{name}")
        lines.append("")
    return "\n".join(lines)


def build_deb(out_dir, version, info, binaries, mtime):
    need("dpkg-deb")
    name = f"telvax_{version}_{info['deb']}.deb"
    deb = out_dir / name
    size = sum(len(b) for b in binaries.values())
    control = "\n".join(
        [
            "Package: telvax",
            f"Version: {version}",
            "Section: utils",
            "Priority: optional",
            f"Architecture: {info['deb']}",
            "Depends: libc6 (>= 2.35)",
            f"Installed-Size: {size // 1024 + 1}",
            f"Maintainer: {MAINTAINER}",
            f"Homepage: {REPO}",
            f"License: {LICENSE}",
            f"Description: {DESCRIPTION}",
            *(" " + l for l in LONG_DESCRIPTION.split()),
            "",
        ]
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "DEBIAN").mkdir()
        (root / "DEBIAN" / "control").write_text(control)
        (root / "usr" / "share" / "doc" / "telvax").mkdir(parents=True)
        (root / "usr" / "share" / "doc" / "telvax" / "copyright").write_text(copyright_text())
        (root / "usr" / "bin").mkdir(parents=True)
        for program, data in binaries.items():
            path = root / "usr" / "bin" / program
            path.write_bytes(data)
            path.chmod(0o755)
        for path in root.rglob("*"):
            os.utime(path, (mtime, mtime))
        run(["dpkg-deb", "--build", "--root-owner-group", str(root), str(deb)])
    return {"name": name, "path": deb, "arch": info["deb"], "version": version, "size": size, "deb": deb}


# --- RPM (v4 / format 3), written without rpmbuild -------------------------------------------------

def pack_header(tags, region_tag=None):
    """Serializes an RPM header; `region_tag` adds the v4 immutable region trailer."""
    entries = []
    store = bytearray()
    for tag, typ, val in sorted(tags, key=lambda t: t[0]):
        align = {INT16: 2, INT32: 4, INT64: 8}.get(typ, 1)
        while len(store) % align:
            store.append(0)
        offset = len(store)
        if typ in (STRING, I18N):
            blob, count = val.encode() + b"\0", 1
        elif typ == STRING_ARRAY:
            blob, count = b"".join(s.encode() + b"\0" for s in val), len(val)
        elif typ == BIN:
            blob, count = val, len(val)
        elif typ == INT16:
            blob, count = struct.pack(">" + "H" * len(val), *(v & 0xFFFF for v in val)), len(val)
        elif typ == INT32:
            blob, count = struct.pack(">" + "I" * len(val), *(v & 0xFFFFFFFF for v in val)), len(val)
        elif typ == INT64:
            blob, count = struct.pack(">" + "Q" * len(val), *(v & 0xFFFFFFFFFFFFFFFF for v in val)), len(val)
        else:
            fail(f"unsupported RPM tag type {typ}")
        store.extend(blob)
        entries.append((tag, typ, offset, count))
    if region_tag is not None:
        entries.insert(0, (region_tag, BIN, len(store), 16))
        store.extend(struct.pack(">IIII", region_tag, BIN, (-(len(entries) * 16)) & 0xFFFFFFFF, 16))
    index = b"".join(struct.pack(">IIII", *e) for e in entries)
    return HEADER_MAGIC + struct.pack(">II", len(entries), len(store)) + index + bytes(store)


def pad8(data):
    return data + b"\0" * ((-len(data)) % 8)


def cpio_newc(files, mtime):
    """SVR4 newc archive with ./usr/bin/... entries, as expected by rpm."""
    out = bytearray()
    inode = 1
    for name, data in files:
        path = f"./{name}".encode()
        header = (
            f"070701{inode:08x}{0o100755:08x}0000000000000000"
            f"00000001{mtime:08x}{len(data):08x}0000000000000000"
            f"0000000000000000{len(path) + 1:08x}00000000"
        ).encode()
        out.extend(header)
        out.extend(path + b"\0")
        while len(out) % 4:
            out.append(0)
        out.extend(data)
        while len(out) % 4:
            out.append(0)
        inode += 1
    trailer = "070701" + "0" * (8 * 11) + "0000000b00000000"
    out.extend(trailer.encode() + b"TRAILER!!!\0")
    while len(out) % 4:
        out.append(0)
    return bytes(out)


def build_rpm(out_dir, version, info, binaries, mtime):
    arch = info["rpm"]
    nvra = f"telvax-{version}-1"
    name = f"{nvra}.{arch}.rpm"
    rpm = out_dir / name
    paths = [(f"usr/bin/{program}", binaries[program]) for program in PROGRAMS]
    cpio = cpio_newc(paths, mtime)
    payload = gzip.compress(cpio, compresslevel=9, mtime=0)
    sizes = [len(data) for _, data in paths]
    digests = [sha256(data) for _, data in paths]
    total = sum(sizes)

    main = pack_header(
        [
            (100, STRING_ARRAY, ["C"]),
            (1000, STRING, "telvax"),
            (1001, STRING, version),
            (1002, STRING, "1"),
            (1004, I18N, DESCRIPTION),
            (1005, I18N, LONG_DESCRIPTION),
            (1006, INT32, [mtime]),
            (1007, STRING, "telvax.github.io"),
            (1009, INT32, [total]),
            (1014, STRING, LICENSE),
            (1016, I18N, "Applications/System"),
            (1020, STRING, REPO),
            (1021, STRING, "linux"),
            (1022, STRING, arch),
            (1028, INT32, sizes),
            (1030, INT16, [0o100755] * len(paths)),
            (1033, INT16, [0] * len(paths)),
            (1034, INT32, [mtime] * len(paths)),
            (1035, STRING_ARRAY, digests),
            (1036, STRING_ARRAY, [""] * len(paths)),
            (1037, INT32, [0] * len(paths)),
            (1039, STRING_ARRAY, ["root"] * len(paths)),
            (1040, STRING_ARRAY, ["root"] * len(paths)),
            (1044, STRING, f"telvax-{version}-1.src.rpm"),
            (1045, INT32, [0xFFFFFFFF] * len(paths)),
            (1048, INT32, [12]),  # RPMSENSE_GREATER | RPMSENSE_EQUAL
            (1049, STRING_ARRAY, ["glibc"]),
            (1050, STRING_ARRAY, ["2.35"]),
            (1064, STRING, "4.18.2"),
            (1095, INT32, list(range(1, len(paths) + 1))),
            (1096, INT32, list(range(1, len(paths) + 1))),
            (1097, STRING_ARRAY, [""] * len(paths)),
            (1112, INT32, [8]),  # RPMSENSE_EQUAL
            (1113, STRING_ARRAY, [f"{version}-1"]),
            (1116, INT32, [0] * len(paths)),
            (1117, STRING_ARRAY, [Path(p).name for p, _ in paths]),
            (1118, STRING_ARRAY, ["/usr/bin/"]),
            (1124, STRING, "cpio"),
            (1125, STRING, "gzip"),
            (1126, STRING, "9"),
            (1140, INT32, [0] * len(paths)),
            (1141, INT32, [0] * len(paths)),
            (5011, INT32, [8]),  # SHA256 file digests
            (5062, STRING, "utf-8"),
            (5092, STRING_ARRAY, [sha256(payload)]),
            (5093, INT32, [8]),
            (5097, STRING_ARRAY, [sha256(cpio)]),
        ],
        region_tag=63,
    )
    sig = pack_header(
        [
            (273, STRING, sha256(main)),  # RPMSIGTAG_SHA256
            (1000, INT32, [len(main) + len(payload)]),
            (1004, BIN, hashlib.md5(main + payload).digest()),
            (1007, INT32, [len(cpio)]),
        ],
        region_tag=62,
    )
    lead = struct.pack(
        ">4sBBHH66sHH16s",
        b"\xed\xab\xee\xdb",
        3,
        0,
        0,
        info["lead"],
        nvra.encode()[:65].ljust(66, b"\0"),
        1,
        5,
        b"\0" * 16,
    )
    header_end = len(lead) + len(pad8(sig)) + len(main)
    rpm.write_bytes(lead + pad8(sig) + main + payload)
    return {"name": name, "path": rpm, "arch": arch, "version": version,
            "size": total, "header_end": header_end, "rpm": rpm}


# --- Arch Linux (.pkg.tar.zst + repository database) ---------------------------------------------

def pkgbuild(version, checksums):
    sources = []
    for arch, target in (("x86_64", "x86_64-unknown-linux-gnu"), ("aarch64", "aarch64-unknown-linux-gnu")):
        asset = f"telvax-{target}.tar.gz"
        sources.append(
            f'source_{arch}=("{REPO}/releases/download/v{version}/{asset}" '
            f'"{REPO}/releases/download/v{version}/{asset}.sha256")\n'
            f"sha256sums_{arch}=('{checksums[target]}' 'SKIP')"
        )
    return f'''# Generated by scripts/package-linux.py from the official release archives.
pkgname=telvax
pkgver={version}
pkgrel=1
pkgdesc="{DESCRIPTION}"
arch=('x86_64' 'aarch64')
url="{REPO}"
license=('MIT' 'Apache-2.0')
depends=('glibc>=2.35')
{chr(10).join(sources)}

package() {{
  install -Dm755 telvax "$pkgdir/usr/bin/telvax"
  install -Dm755 tvpm "$pkgdir/usr/bin/tvpm"
}}
'''


def bytes_to_tar(files, mtime):
    """Files as {arcname: bytes} -> uncompressed tar bytes."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w", format=tarfile.GNU_FORMAT) as tar:
        for name, data in sorted(files.items()):
            item = tarfile.TarInfo(name)
            item.size = len(data)
            item.mode = 0o644
            item.mtime = mtime
            item.uid = item.gid = 0
            item.uname = item.gname = "root"
            tar.addfile(item, io.BytesIO(data))
    return out.getvalue()


def build_arch(out_dir, version, info, binaries, mtime):
    need("zstd")
    pkgver = f"{version}-1"
    arch = info["arch"]
    name = f"telvax-{pkgver}-{arch}.pkg.tar.zst"
    pkg = out_dir / name
    size = sum(len(b) for b in binaries.values())
    pkginfo = "\n".join(
        [
            "pkgname = telvax",
            f"pkgver = {pkgver}",
            f"pkgdesc = {DESCRIPTION}",
            f"url = {REPO}",
            f"license = {LICENSE}",
            f"arch = {arch}",
            f"size = {size}",
            "depend = glibc>=2.35",
            f"packager = {MAINTAINER}",
            f"builddate = {mtime}",
            "",
        ]
    )
    files = {".PKGINFO": pkginfo.encode()}
    files.update({f"usr/bin/{program}": data for program, data in binaries.items()})
    tar = io.BytesIO()
    with tarfile.open(fileobj=tar, mode="w", format=tarfile.GNU_FORMAT) as archive:
        for arcname, data in sorted(files.items()):
            item = tarfile.TarInfo(arcname)
            item.size = len(data)
            item.mode = 0o755 if arcname.startswith("usr/bin/") else 0o644
            item.mtime = mtime
            item.uid = item.gid = 0
            item.uname = item.gname = "root"
            archive.addfile(item, io.BytesIO(data))
    run(["zstd", "-q", "-f", "-19", "-o", str(pkg)], input=tar.getvalue(), text=False)
    return {
        "name": name,
        "path": pkg,
        "arch": arch,
        "pkgver": pkgver,
        "version": version,
        "size": size,
        "files": [f"usr/bin/{p}" for p in PROGRAMS],
    }


def arch_repo(out_dir, packages):
    """Writes telvax.db.tar.gz and telvax.files.tar.gz for pacman."""
    db, db_files = {}, {}
    for pkg in packages:
        folder = f"telvax-{pkg['pkgver']}-{pkg['arch']}"
        data = pkg["path"].read_bytes()
        db[f"{folder}/desc"] = "\n".join(
            [
                "%FILENAME%",
                pkg["name"],
                "",
                "%NAME%",
                "telvax",
                "",
                "%BASE%",
                "telvax",
                "",
                "%VERSION%",
                pkg["pkgver"],
                "",
                "%DESC%",
                DESCRIPTION,
                "",
                "%CSIZE%",
                str(len(data)),
                "",
                "%ISIZE%",
                str(pkg["size"]),
                "",
                "%MD5SUM%",
                hashlib.md5(data).hexdigest(),
                "",
                "%SHA256SUM%",
                sha256(data),
                "",
                "%URL%",
                REPO,
                "",
                "%LICENSE%",
                LICENSE,
                "",
                "%ARCH%",
                pkg["arch"],
                "",
                "%DEPENDS%",
                "glibc>=2.35",
                "",
            ]
        ).encode()
        db_files[f"{folder}/files"] = ("%FILES%\n" + "\n".join(pkg["files"]) + "\n\n").encode()
    for name, content in (("telvax.db.tar.gz", db), ("telvax.files.tar.gz", db_files)):
        raw = bytes_to_tar(content, 0)
        (out_dir / name).write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))


# --- Repository metadata: APT, DNF ---------------------------------------------------------------

def apt_repo(out_dir, debs, timestamp):
    dists = out_dir / "dists" / "stable"
    for deb in debs:
        binary = dists / "main" / f"binary-{deb['arch']}"
        binary.mkdir(parents=True, exist_ok=True)
        data = deb["path"].read_bytes()
        stanza = "\n".join(
            [
                "Package: telvax",
                f"Version: {deb['version']}",
                f"Architecture: {deb['arch']}",
                f"Maintainer: {MAINTAINER}",
                f"Installed-Size: {deb['size'] // 1024 + 1}",
                "Depends: libc6 (>= 2.35)",
                "Section: utils",
                "Priority: optional",
                f"Homepage: {REPO}",
                f"License: {LICENSE}",
                f"Filename: {deb['name']}",
                f"Size: {len(data)}",
                f"SHA256: {sha256(data)}",
                f"SHA1: {hashlib.sha1(data).hexdigest()}",
                f"MD5sum: {hashlib.md5(data).hexdigest()}",
                f"Description: {DESCRIPTION}",
                *(" " + l for l in LONG_DESCRIPTION.split()),
                "",
            ]
        )
        (binary / "Packages").write_text(stanza)
        (binary / "Packages.gz").write_bytes(gzip.compress(stanza.encode(), compresslevel=9, mtime=0))

    date = datetime.fromtimestamp(timestamp, timezone.utc).strftime("%a, %d %b %Y %H:%M:%S UTC")
    lines = [
        "Origin: Telvax",
        "Label: Telvax",
        "Suite: stable",
        "Codename: stable",
        f"Architectures: {' '.join(d['arch'] for d in debs)}",
        "Components: main",
        "Description: Telvax official APT repository",
        f"Date: {date}",
    ]
    hashes = {}
    for deb in debs:
        binary = dists / "main" / f"binary-{deb['arch']}"
        for name in ("Packages", "Packages.gz"):
            hashes[f"main/binary-{deb['arch']}/{name}"] = (binary / name).read_bytes()
    for algo, fn in (("MD5Sum", hashlib.md5), ("SHA256", hashlib.sha256)):
        lines.append(f"{algo}:")
        for name in sorted(hashes):
            data = hashes[name]
            lines.append(f" {fn(data).hexdigest()} {len(data):16d} {name}")
    (dists / "Release").write_text("\n".join(lines) + "\n")


def dnf_repo(out_dir, rpms, timestamp):
    repodata = out_dir / "repodata"
    repodata.mkdir(exist_ok=True)
    packages = []
    filelists = []
    others = []
    for rpm in rpms:
        size = rpm["path"].stat().st_size
        packages.append(
            f'  <package type="rpm">\n'
            f"    <name>telvax</name>\n"
            f"    <arch>{rpm['arch']}</arch>\n"
            f'    <version epoch="0" ver="{rpm["version"]}" rel="1"/>\n'
            f'    <checksum type="sha256" pkgid="YES">{sha256(rpm["path"].read_bytes())}</checksum>\n'
            f'    <summary>{html.escape(DESCRIPTION)}</summary>\n'
            f'    <description>{html.escape(LONG_DESCRIPTION)}</description>\n'
            f'    <packager>{html.escape(MAINTAINER)}</packager>\n'
            f'    <url>{REPO}</url>\n'
            f'    <time file="{timestamp}" build="{timestamp}"/>\n'
            f'    <size package="{size}" installed="{rpm["size"]}" archive="{size}"/>\n'
            f'    <location href="{rpm["name"]}"/>\n'
            f"    <format>\n"
            f"      <rpm:license>{LICENSE}</rpm:license>\n"
            f"      <rpm:vendor>Telvax</rpm:vendor>\n"
            f"      <rpm:group>Applications/System</rpm:group>\n"
            f"      <rpm:buildhost>telvax.github.io</rpm:buildhost>\n"
            f"      <rpm:sourcerpm>telvax-{rpm['version']}-1.src.rpm</rpm:sourcerpm>\n"
            f'      <rpm:header-range start="96" end="{rpm["header_end"]}"/>\n'
            f"      <rpm:requires><entry name=\"glibc\" flags=\"12\" ver=\"2.35\"/></rpm:requires>\n"
            f"      <rpm:provides><entry name=\"telvax\" flags=\"8\" ver=\"{rpm['version']}-1\"/></rpm:provides>\n"
            f"      <file>/usr/bin/telvax</file>\n"
            f"      <file>/usr/bin/tvpm</file>\n"
            f"    </format>\n"
            f"  </package>"
        )
        filelists.append(
            f'  <package pkgid="{sha256(rpm["path"].read_bytes())}" name="telvax" arch="{rpm['arch']}">\n'
            f'    <version epoch="0" ver="{rpm["version"]}" rel="1"/>\n'
            f"    <file>/usr/bin/telvax</file>\n"
            f"    <file>/usr/bin/tvpm</file>\n"
            f"  </package>"
        )
        others.append(
            f'  <package pkgid="{sha256(rpm["path"].read_bytes())}" name="telvax" arch="{rpm['arch']}">\n'
            f'    <version epoch="0" ver="{rpm["version"]}" rel="1"/>\n'
            f"  </package>"
        )

    docs = {
        "primary": (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<metadata xmlns="http://linux.duke.edu/metadata/common" '
            'xmlns:rpm="http://linux.duke.edu/metadata/rpm" '
            f'packages="{len(packages)}">\n' + "\n".join(packages) + "\n</metadata>\n"
        ),
        "filelists": (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<filelists xmlns="http://linux.duke.edu/metadata/filelists" '
            f'packages="{len(filelists)}">\n' + "\n".join(filelists) + "\n</filelists>\n"
        ),
        "other": (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<otherdata xmlns="http://linux.duke.edu/metadata/other" '
            f'packages="{len(others)}">\n' + "\n".join(others) + "\n</otherdata>\n"
        ),
    }
    data_tags = []
    for kind, xml in docs.items():
        raw = xml.encode()
        gz = gzip.compress(raw, compresslevel=9, mtime=0)
        digest = sha256(gz)
        target = repodata / f"{digest}-{kind}.xml.gz"
        target.write_bytes(gz)
        data_tags.append(
            f'  <data type="{kind}">\n'
            f'    <checksum type="sha256">{digest}</checksum>\n'
            f'    <open-checksum type="sha256">{sha256(raw)}</open-checksum>\n'
            f'    <location href="repodata/{target.name}"/>\n'
            f"    <timestamp>{timestamp}</timestamp>\n"
            f"    <size>{len(gz)}</size>\n"
            f"    <open-size>{len(raw)}</open-size>\n"
            f"  </data>"
        )
    (repodata / "repomd.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<repomd xmlns="http://linux.duke.edu/metadata/repo" '
        'xmlns:rpm="http://linux.duke.edu/metadata/rpm">\n'
        f"  <revision>{timestamp}</revision>\n" + "\n".join(data_tags) + "\n</repomd>\n"
    )


def sign_repository(out_dir, key):
    """Signs APT and DNF metadata and exports the public key as KEY.gpg; returns its fingerprint."""
    need("gpg")
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        home.chmod(0o700)
        env = dict(os.environ, GNUPGHOME=str(home))
        common = ["gpg", "--batch", "--yes", "--quiet"]
        passphrase = os.environ.get("PACKAGES_GPG_PASSPHRASE")
        if passphrase:
            # A file keeps the passphrase out of the process list and of logs.
            secret = home / "passphrase"
            secret.write_text(passphrase)
            secret.chmod(0o600)
            common += ["--pinentry-mode", "loopback", "--passphrase-file", str(secret)]
        subprocess.run(
            [*common, "--import"],
            input=key.encode(),
            env=env,
            check=True,
            capture_output=True,
        )
        exported = subprocess.run(
            [*common, "--export"],
            env=env,
            check=True,
            capture_output=True,
        ).stdout
        if not exported:
            fail("PACKAGES_GPG_KEY has no exportable public key")
        (out_dir / "KEY.gpg").write_bytes(exported)
        fingerprints = subprocess.run(
            [*common, "--with-colons", "--fingerprint"],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        fingerprint = next((l.split(":")[9] for l in fingerprints if l.startswith("fpr:")), "")

        def gpg(*args, data=None):
            return subprocess.run([*common, *args], input=data, env=env, check=True, capture_output=True)

        release = (out_dir / "dists" / "stable" / "Release").read_bytes()
        (out_dir / "dists" / "stable" / "InRelease").write_bytes(
            gpg("--clearsign", "--digest-algo", "SHA256", "--output", "-", data=release).stdout
        )
        (out_dir / "dists" / "stable" / "Release.gpg").write_bytes(
            gpg("--detach-sign", "--armor", "--digest-algo", "SHA256", "--output", "-", data=release).stdout
        )
        repomd = out_dir / "repodata" / "repomd.xml"
        (out_dir / "repodata" / "repomd.xml.asc").write_bytes(
            gpg("--detach-sign", "--armor", "--digest-algo", "SHA256", "--output", "-", data=repomd.read_bytes()).stdout
        )
        db = out_dir / "telvax.db.tar.gz"
        (out_dir / "telvax.db.sig").write_bytes(
            gpg("--detach-sign", "--armor", "--digest-algo", "SHA256", "--output", "-", data=db.read_bytes()).stdout
        )
        return fingerprint


def snippets(out_dir, signed, fingerprint=""):
    base = os.environ.get("TELVAX_PACKAGES_URL", BASE_URL).rstrip("/")
    keyring = "/usr/share/keyrings/telvax-archive-keyring.gpg"
    setup = '''#!/bin/sh
# Configures the official Telvax package repository (Debian/Ubuntu/Fedora/Arch). Idempotent; needs root.
# Usage: curl -fsSL {{BASE}}/install-telvax.sh | sudo sh
set -eu
[ "$(id -u)" = 0 ] || { echo "error: run this as root" >&2; exit 1; }
base="{{BASE}}"
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
signed=0
if curl -fsSL "$base/KEY.gpg" -o "$tmp" 2>/dev/null && [ -s "$tmp" ]; then
  signed=1
fi

if command -v apt-get >/dev/null 2>&1; then
  curl -fsSI "$base/dists/stable/Release" >/dev/null 2>&1 ||
    { echo "error: the Telvax APT repository ($base) is not published yet" >&2; exit 1; }
  install -d -m 755 /usr/share/keyrings /etc/apt/sources.list.d
  if [ "$signed" = 1 ]; then
    if head -n 1 "$tmp" | grep -q 'BEGIN PGP'; then
      gpg --dearmor --yes --output "$tmp.dearmored" "$tmp"
      install -m 644 "$tmp.dearmored" "{{KEYRING}}"
      rm -f "$tmp.dearmored"
    else
      install -m 644 "$tmp" "{{KEYRING}}"
    fi
    echo "deb [signed-by={{KEYRING}}] $base/ stable main" > /etc/apt/sources.list.d/telvax.list
  else
    echo "deb [trusted=yes] $base/ stable main" > /etc/apt/sources.list.d/telvax.list
  fi
  apt-get update
  echo "install with: apt-get install -y telvax"
elif command -v dnf >/dev/null 2>&1; then
  curl -fsSI "$base/repodata/repomd.xml" >/dev/null 2>&1 ||
    { echo "error: the Telvax DNF repository ($base) is not published yet" >&2; exit 1; }
  install -d -m 755 /etc/yum.repos.d
  if [ "$signed" = 1 ]; then
    printf '[telvax]\\nname=Telvax\\nbaseurl=%s/\\nenabled=1\\ngpgcheck=1\\ngpgkey=%s/KEY.gpg\\n' \\
      "$base" "$base" > /etc/yum.repos.d/telvax.repo
  else
    printf '[telvax]\\nname=Telvax\\nbaseurl=%s/\\nenabled=1\\ngpgcheck=0\\n' \\
      "$base" > /etc/yum.repos.d/telvax.repo
  fi
  echo "install with: dnf install -y telvax"
elif command -v pacman >/dev/null 2>&1; then
  if [ "$signed" = 1 ]; then
    pacman-key --add "$tmp" >/dev/null
    pacman-key --lsign-key "{{FINGERPRINT}}" >/dev/null
    sig=Required
  else
    sig=Never
  fi
  grep -q '^\\[telvax\\]' /etc/pacman.conf ||
    printf '\\n[telvax]\\nServer = %s/\\nSigLevel = %s\\n' "$base" "$sig" >> /etc/pacman.conf
  pacman -Sy
  echo "install with: pacman -S telvax"
else
  echo "error: no supported package manager found" >&2
  exit 1
fi
'''
    (out_dir / "install-telvax.sh").write_text(
        setup.replace("{{BASE}}", base).replace("{{KEYRING}}", keyring).replace("{{FINGERPRINT}}", fingerprint)
    )
    (out_dir / "README.md").write_text(f'''# Telvax Linux packages

Generated by `scripts/package-linux.py` from the official release archives of
<https://github.com/telvax/telvax>. Base URL of this repository: `{base}/`.

| System | Configure | Install |
|---|---|---|
| Debian / Ubuntu | `curl -fsSL {base}/install-telvax.sh \\| sudo sh` | `sudo apt-get install -y telvax` |
| Fedora / RHEL | `curl -fsSL {base}/install-telvax.sh \\| sudo sh` | `sudo dnf install -y telvax` |
| Arch Linux | `curl -fsSL {base}/install-telvax.sh \\| sudo sh` | `sudo pacman -Sy telvax` |

APT source line:

```
deb [{'signed-by=' + keyring if signed else 'trusted=yes'}] {base}/ stable main
```

DNF repository file (`/etc/yum.repos.d/telvax.repo`):

```
[telvax]
name=Telvax
baseurl={base}/
enabled=1
gpgcheck={1 if signed else 0}
{'gpgkey=' + base + '/KEY.gpg' if signed else ''}
```

Repository signing: {'enabled (`KEY.gpg`, `InRelease`, `Release.gpg`, `repomd.xml.asc`).' if signed else 'not enabled; set the PACKAGES_GPG_KEY secret in the release workflow to sign APT, DNF and Arch metadata.'}
''')


def main(argv):
    if len(argv) != 3:
        raise SystemExit(__doc__)
    version = versions(argv[0])
    assets, out_dir = Path(argv[1]), Path(argv[2])
    if not assets.is_dir():
        fail(f"assets directory not found: {assets}")
    out_dir.mkdir(parents=True, exist_ok=True)

    debs, rpms, archs, mtimes, checksums = [], [], [], [], {}
    for target, info in TARGETS.items():
        binaries, mtime = load_binaries(assets, target)
        mtimes.append(mtime)
        checksums[target] = sha256((assets / f"telvax-{target}.tar.gz").read_bytes())
        debs.append(build_deb(out_dir, version, info, binaries, mtime))
        rpms.append(build_rpm(out_dir, version, info, binaries, mtime))
        archs.append(build_arch(out_dir, version, info, binaries, mtime))
    timestamp = int(os.environ.get("SOURCE_DATE_EPOCH", str(max(mtimes))))

    (out_dir / "PKGBUILD").write_text(pkgbuild(version, checksums))
    apt_repo(out_dir, debs, timestamp)
    dnf_repo(out_dir, rpms, timestamp)
    arch_repo(out_dir, archs)

    key = os.environ.get("PACKAGES_GPG_KEY", "").strip()
    fingerprint = sign_repository(out_dir, key) if key else ""
    snippets(out_dir, bool(key), fingerprint)
    for pkg in debs + rpms + archs:
        print(pkg["path"].name)


if __name__ == "__main__":
    main(sys.argv[1:])
