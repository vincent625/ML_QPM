"""Portable, data-free tests for the shipped HTML demonstration and renderer."""
import hashlib
from html.parser import HTMLParser
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
from synthetic_rank_report import MODES, prepared_detail, render


class Inspect(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.targets, self.modes, self.resources, self.opened = [], set(), set(), [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.append(a["id"])
        if "data-rk-mode" in a:
            self.modes.add(a["data-rk-mode"])
        if tag == "details" and "open" in a:
            self.opened.append((a["data-rk-sheet"], a["data-rk-position"]))
        if tag in {"script", "iframe", "object", "embed"} or "src" in a:
            self.resources.append(tag)
        if "href" in a:
            self.targets.add(a["href"])


class ReportTests(unittest.TestCase):
    def test_shipped_page_is_reproducible_private_data_free_and_standalone(self):
        source = prepared_detail()
        result = render(source)
        self.assertEqual(result.encode(), (ROOT / "examples/synthetic_rank_report.html").read_bytes())
        self.assertEqual(re.findall(r"<svg.*?</svg>", source), re.findall(r"<svg.*?</svg>", result))
        dom = Inspect()
        dom.feed(result)
        self.assertEqual(dom.modes, set(MODES))
        self.assertEqual(len(dom.ids), len(set(dom.ids)))
        self.assertTrue(all(t.startswith("#") and t[1:] in dom.ids for t in dom.targets))
        self.assertFalse(dom.resources)
        self.assertEqual(dom.opened, [("independent", "1")])
        self.assertIn("All counts, curves, D/E values and positions are invented", result)
        self.assertIn("No statistical tests were performed", result)
        self.assertNotRegex(result, r"(?i)(?:https?://|file://|obs_[0-9a-f]{10,}|\bGNXS-\d+)")

    def test_rank_and_exact_navigation_do_not_create_new_rankings(self):
        result = render(prepared_detail())
        def operations(mode, slot):
            pattern = rf'<section class="dx-panel" id="dx-barcode-{mode}-{slot}".*?</section>'
            return re.findall(r'data-op="(\d+)"', re.search(pattern, result, re.S)[0])
        self.assertEqual(operations("independent", 2), ["22","21","34"])
        self.assertEqual(operations("matched", 2), ["22","22","22"])
        self.assertEqual(operations("exact", 3), ["34","34","34"])
        self.assertEqual(operations("supported", 1), [])
        self.assertNotIn('data-rk-for="supported" data-rk-rank=', result)
        with self.assertRaises(ValueError):
            render(result)

    def test_cli_requires_verified_input_and_refuses_to_overwrite(self):
        raw = prepared_detail().encode()
        cmd = [sys.executable, "-B", str(ROOT / "pipeline/qpm_rank_toggle.py")]
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/"source.html", Path(tmp)/"toggle.html"
            src.write_bytes(raw)
            def run(sha):
                return subprocess.run([*cmd,str(src),str(dst),"--sha256",sha],capture_output=True)
            self.assertNotEqual(run("0"*64).returncode,0)
            self.assertFalse(dst.exists())
            sha=hashlib.sha256(raw).hexdigest()
            self.assertEqual(run(sha).returncode,0)
            self.assertEqual(dst.read_text(),render(raw.decode()))
            self.assertNotEqual(run(sha).returncode,0)


if __name__ == "__main__":
    unittest.main()
