#!/usr/bin/env python3
"""Keeps the install/CLI blocks of the other Telvax organization repositories in sync.

Each managed block is delimited in the target file by:
    <!-- telvax:install:start -->
    ...
    <!-- telvax:install:end -->
Only the content between the markers is rewritten; everything else belongs to the repository.
Opens or updates one pull request per repository that changed, using GH_TOKEN.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = Path(__file__).resolve().parent / "org-docs.json"
START = "<!-- telvax:install:start -->"
END = "<!-- telvax:install:end -->"
BRANCH = "docs/auto-sync-org"


def git(args, cwd, env=None):
    e = {**os.environ, **(env or {})}
    return subprocess.run(["git", *args], cwd=cwd, env=e, check=True, text=True, capture_output=True).stdout.strip()


def gh(args, cwd, token):
    e = {**os.environ, "GH_TOKEN": token}
    return subprocess.run(["gh", *args], cwd=cwd, env=e, check=True, text=True, capture_output=True).stdout.strip()


def block(spec, canonical):
    kind = spec["template"]
    sh = canonical["install_sh"]
    ps1 = canonical["install_ps1"]
    up = canonical["install_up_sh"]
    if kind == "channels":
        return "\n".join([
            START,
            "## Install",
            "",
            "```sh",
            sh,
            "```",
            "",
            "```powershell",
            ps1,
            "```",
            "",
            canonical["channels"],
            END,
        ])
    pkg = spec.get("package", "")
    return "\n".join([
        START,
        "## Install",
        "",
        "```sh",
        sh,
        "```",
        "",
        "```powershell",
        ps1,
        "```",
        "",
        f"Then add the package with `telvax add {pkg}` (or `tvpm add {pkg}`) and run `telvax doctor` to check",
        f"your environment. Manage compiler versions with `telvaxup` (`{up}`); see",
        "[Installing Telvax](https://github.com/telvax/telvax/blob/develop/docs/guide/install.md).",
        END,
    ])


def main():
    data = json.loads(MANIFEST.read_text())
    canonical = data["canonical"]
    token = os.environ.get("PACKAGES_TOKEN") or os.environ.get("GH_TOKEN") or ""
    dry_run = os.environ.get("DRY_RUN") == "1" or not token
    head = git(["rev-parse", "--short", "HEAD"], ROOT)
    summary = []

    with tempfile.TemporaryDirectory(prefix="telvax-org-docs-") as tmp:
        for spec in data["targets"]:
            repo = spec["repo"]
            remote = (
                f"https://github.com/telvax/{repo}.git"
                if dry_run
                else f"https://x-access-token:{token}@github.com/telvax/{repo}.git"
            )
            dir = Path(tmp) / repo
            git(["clone", "-q", remote, str(dir)], tmp, {"GIT_TERMINAL_PROMPT": "0"})
            git(["config", "user.name", "github-actions[bot]"], dir)
            git(["config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com"], dir)
            file = dir / spec["file"]
            text = file.read_text()
            replacement = block(spec, canonical)
            if START in text and END in text:
                before, rest = text.split(START, 1)
                _, after = rest.split(END, 1)
                updated = before + replacement + after
            else:
                # First time: append the managed block at the end of the document.
                updated = text.rstrip() + "\n\n" + replacement + "\n"
            status = "changed" if updated != text else "unchanged"
            summary.append({"repo": repo, "file": spec["file"], "status": status})
            if dry_run or status == "unchanged":
                continue
            file.write_text(updated)
            git(["checkout", "-q", "-b", BRANCH], dir)
            git(["add", "-A"], dir)
            if not git(["diff", "--cached", "--name-only"], dir):
                continue
            git(["commit", "-qm", f"docs: sync install block from telvax/telvax@{head}"], dir)
            git(["push", "-qf", "origin", BRANCH], dir)
            title = f"docs: automatic install sync from telvax/telvax@{head}"
            body = f"Automatic sync of the managed install block in `{spec['file']}`.\n"
            pr = gh(["pr", "list", "--base", "main", "--head", BRANCH, "--json", "number", "--jq", ".[].number"], dir, token)
            if pr:
                gh(["pr", "edit", pr, "--title", title, "--body", body], dir, token)
            else:
                gh(["pr", "create", "--base", "main", "--head", BRANCH, "--title", title, "--body", body], dir, token)

    print(json.dumps({"head": head, "dry_run": dry_run, "targets": summary}, indent=2))


if __name__ == "__main__":
    main()
