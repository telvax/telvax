#!/usr/bin/env python3
"""Set the version of the Python bindings before a release: python3 scripts/set-python-version.py 1.2.0rc1"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION = re.compile(r'^version = "[^"]+"$', re.MULTILINE)


def pypi_version(tag: str) -> str:
    """A release tag v1.2.0 or v1.2.0-rc.1 becomes the PEP 440 version of the wheel."""
    v = tag[1:] if tag.startswith("v") else tag
    return re.sub(r"-rc\.?(\d+)$", r"rc\1", v, flags=re.IGNORECASE)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 scripts/set-python-version.py <version|tag>")
    version = pypi_version(sys.argv[1])
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:rc\d+)?", version):
        raise SystemExit(f"not a PEP 440 version: {version}")
    files = [ROOT / "python" / "pyproject.toml", ROOT / "python" / "Cargo.toml"]
    for path in files:
        text = path.read_text()
        if not VERSION.search(text):
            raise SystemExit(f"no version field in {path}")
        path.write_text(VERSION.sub(f'version = "{version}"', text, count=1))
        print(f"{path.relative_to(ROOT)}: {version}")


if __name__ == "__main__":
    main()
