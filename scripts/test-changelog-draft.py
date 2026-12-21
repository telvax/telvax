#!/usr/bin/env python3
"""Tests of scripts/changelog-draft.py: python3 scripts/test-changelog-draft.py"""

import importlib.util
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("changelog_draft", HERE / "changelog-draft.py")
draft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(draft)


def pr(number, title, minute=0):
    return {
        "number": number,
        "title": title,
        "url": f"https://github.com/telvax/telvax/pull/{number}",
        "mergedAt": f"2026-12-21T10:{minute:02d}:00Z",
    }


PRS = [
    pr(1, "feat(onnx): execution providers for std.onnx", 1),
    pr(2, "fix: allow large downloads", 2),
    pr(3, "docs: explain the install", 3),
    pr(4, "feat!: change the API", 4),
    pr(5, "perf(tables): faster group_by", 5),
    pr(6, "[skip release] chore: nothing to ship", 6),
    pr(7, "A title with no convention", 7),
]


class SectionTest(unittest.TestCase):
    def test_groups_by_conventional_commit_and_links_the_pr(self):
        text = draft.section("1.2.0", PRS, "v1.1.0")
        self.assertTrue(text.startswith("## 1.2.0\n"))
        self.assertIn("<!-- Draft from the merged pull requests since v1.1.0.", text)
        self.assertIn("* **Breaking changes:** change the API ([#4]", text)
        self.assertIn("* **Features (onnx):** execution providers for std.onnx ([#1]", text)
        self.assertIn("* **Fixes:** allow large downloads ([#2]", text)
        self.assertIn("* **Performance (tables):** faster group_by ([#5]", text)
        self.assertIn("* **Docs:** explain the install ([#3]", text)
        self.assertIn("* **Other:** A title with no convention ([#7]", text)
        self.assertNotIn("#6", text, "[skip release] is not listed")
        order = [text.index("**Breaking changes:**"), text.index("**Features (onnx):**"),
                 text.index("**Fixes:**"), text.index("**Performance (tables):**")]
        self.assertEqual(order, sorted(order))

    def test_bullets_follow_merge_order_and_a_missing_url_is_built_from_the_number(self):
        early = pr(20, "fix: first", 0)
        late = pr(21, "fix: second", 9)
        text = draft.section("1.2.0", [late, early])
        self.assertLess(text.index("first"), text.index("second"))
        text = draft.section("1.2.0", [{"number": 22, "title": "feat: no url"}])
        self.assertIn("([#22](https://github.com/telvax/telvax/pull/22))", text)

    def test_no_prs_is_no_section(self):
        self.assertEqual(draft.section("1.2.0", []), "")
        self.assertEqual(draft.section("1.2.0", [pr(5, "[skip release] chore: no")]), "")


class ApplyTest(unittest.TestCase):
    changelog = "# Changelog\n\n## 1.0.0\n\nOld entry.\n\n## 0.9.0\n\nOlder.\n"

    def test_inserts_after_the_heading_and_before_the_oldest_release(self):
        updated, changed = draft.apply(self.changelog, "1.1.0", PRS)
        self.assertTrue(changed)
        self.assertLess(updated.index("## 1.1.0"), updated.index("## 1.0.0"))
        self.assertIn("Old entry.", updated)
        self.assertIn("Older.", updated)

    def test_regenerating_replaces_the_section_instead_of_duplicating_it(self):
        first, _ = draft.apply(self.changelog, "1.1.0", [pr(1, "fix: first")])
        second, changed = draft.apply(first, "1.1.0", [pr(2, "fix: second")])
        self.assertTrue(changed)
        self.assertEqual(second.count("## 1.1.0"), 1)
        self.assertIn("second", second)
        self.assertNotIn("first", second)
        self.assertIn("Old entry.", second)

    def test_no_prs_leaves_the_changelog_alone(self):
        updated, changed = draft.apply(self.changelog, "1.1.0", [])
        self.assertEqual(updated, self.changelog)
        self.assertFalse(changed)

    def test_a_changelog_without_the_heading_is_an_error(self):
        with self.assertRaises(ValueError):
            draft.apply("## 1.0.0\n\nOld.\n", "1.1.0", PRS)


class CommandTest(unittest.TestCase):
    def test_the_command_reads_a_pr_file_and_writes_the_draft(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            changelog = root / "CHANGELOG.md"
            changelog.write_text("# Changelog\n\n## 1.0.0\n\nOld.\n")
            prs = root / "prs.json"
            prs.write_text(json.dumps([pr(1, "feat: a feature")]))
            out = root / "new.md"
            result = subprocess.run(
                [sys.executable, HERE / "changelog-draft.py", "1.1.0", changelog, "--out", out,
                 "--prs", prs, "--since-tag", "v1.0.0"],
                check=True, capture_output=True, text=True,
            )
            self.assertEqual(result.stdout.strip(), "changed")
            text = out.read_text()
            self.assertIn("## 1.1.0", text)
            self.assertIn("* **Features:** a feature", text)
            self.assertIn("Old.", text)
            # Running it again with the same input does not add another section.
            again = subprocess.run(
                [sys.executable, HERE / "changelog-draft.py", "1.1.0", out, "--out", out,
                 "--prs", prs, "--since-tag", "v1.0.0"],
                check=True, capture_output=True, text=True,
            )
            self.assertEqual(again.stdout.strip(), "unchanged")


if __name__ == "__main__":
    unittest.main()
