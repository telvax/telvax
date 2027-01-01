#!/usr/bin/env python3
"""Drafts a CHANGELOG entry from the merged pull requests since a release.

    scripts/changelog-draft.py <version> <changelog.md> --out <file> [--since <ISO date>]
                               [--since-tag <tag>] [--prs <prs.json>] [--repo <owner/repo>]

Reads the changelog, writes the updated copy to `--out` and prints `changed` or `unchanged`. With
`--prs`, the merged pull requests are read from a JSON file (`number`, `title`, `url`, `mergedAt`),
which is how the tests run offline; otherwise `gh pr list` reads them from GitHub. The section is a
starting point for the release notes: titles are grouped by conventional commit and linked to their
pull requests, so a maintainer still writes the prose.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = "telvax/telvax"
TITLE = re.compile(
    r"^(?P<kind>feat|fix|perf|docs|ci|chore|refactor|test|style|build|release)"
    r"(?P<scope>\([^)]*\))?(?P<breaking>!)?:\s*(?P<text>.+)$",
    re.I,
)
GROUPS = {
    "breaking": "Breaking changes",
    "feat": "Features",
    "fix": "Fixes",
    "perf": "Performance",
    "docs": "Docs",
    "ci": "CI",
    "release": "Release",
    "refactor": "Refactoring",
    "test": "Tests",
    "build": "Build",
    "style": "Style",
    "chore": "Chore",
    "other": "Other",
}
ORDER = list(GROUPS)


def parse(pr):
    """The (group, scope, text) of a merged PR, or None when it should not be listed."""
    title = pr.get("title", "").strip()
    if "[skip release]" in title.lower():
        return None
    match = TITLE.match(title)
    if not match:
        return "other", "", title
    kind, scope, breaking, text = match.group("kind", "scope", "breaking", "text")
    return ("breaking" if breaking else kind.lower()), (scope[1:-1].strip() if scope else ""), text.strip()


def grouped(prs, repo=REPO):
    """Group key -> bullets, ordered by merge date then number so re-runs give the same text."""
    found = {}
    for pr in sorted(prs, key=lambda p: (p.get("mergedAt") or "", p.get("number") or 0)):
        parsed = parse(pr)
        if not parsed:
            continue
        group, scope, text = parsed
        label = GROUPS[group] + (f" ({scope})" if scope else "")
        bullet = f"* **{label}:** {text}"
        if pr.get("number"):
            url = pr.get("url") or f"https://github.com/{repo}/pull/{pr['number']}"
            bullet += f" ([#{pr['number']}]({url}))"
        found.setdefault(group, []).append(bullet)
    return found


def section(version, prs, since_tag=None, repo=REPO):
    """The markdown to add to the changelog, or '' when there is no PR to list."""
    bullets = grouped(prs, repo)
    if not bullets:
        return ""
    lines = [f"## {version}", ""]
    if since_tag:
        lines += [f"<!-- Draft from the merged pull requests since {since_tag}. Review before publishing. -->", ""]
    for group in ORDER:
        if group in bullets:
            lines += bullets[group] + [""]
    return "\n".join(lines).rstrip() + "\n"


def apply(changelog, version, prs, since_tag=None, repo=REPO):
    """The changelog with a fresh `## version` section, and whether it changed."""
    entry = section(version, prs, since_tag, repo)
    if not entry:
        return changelog, False
    present = re.search(rf"^##\s+{re.escape(version)}\s*$", changelog, re.M)
    if present:
        # A draft that is regenerated replaces its own section instead of adding a second one.
        following = re.search(r"^##\s+", changelog[present.end():], re.M)
        start = present.start()
        end = present.end() + following.start() if following else len(changelog)
        updated = changelog[:start] + entry.rstrip() + "\n\n" + changelog[end:].lstrip("\n")
    else:
        heading = re.search(r"^#\s+Changelog\s*$", changelog, re.M)
        if not heading:
            raise ValueError("no '# Changelog' heading to put the draft after")
        updated = (
            changelog[:heading.end()].rstrip("\n")
            + "\n\n"
            + entry.rstrip()
            + "\n\n"
            + changelog[heading.end():].lstrip("\n")
        )
    updated = updated.rstrip("\n") + "\n"
    return updated, updated != changelog


def fetch(repo, since=None, gh="gh"):
    """The merged PRs of `repo`, optionally only those merged at or after an ISO date."""
    command = [gh, "pr", "list", "--repo", repo, "--state", "merged", "--limit", "200",
               "--json", "number,title,url,mergedAt"]
    if since:
        command += ["--search", f"merged:>={since}"]
    return json.loads(subprocess.check_output(command, text=True))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("changelog", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--since")
    parser.add_argument("--since-tag")
    parser.add_argument("--prs", type=Path)
    parser.add_argument("--repo", default=REPO)
    args = parser.parse_args(argv)
    prs = json.loads(args.prs.read_text()) if args.prs else fetch(args.repo, args.since)
    updated, changed = apply(args.changelog.read_text(), args.version, prs, args.since_tag, args.repo)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(updated)
    print("changed" if changed else "unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
