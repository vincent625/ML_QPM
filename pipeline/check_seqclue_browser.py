"""Read-only offline Chromium checks: --case DIR [--case DIR ...] or --fleet DIR."""
import argparse
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

from playwright.sync_api import sync_playwright


PAGES = ("report.html", "detail.html")
TOGGLES = """branch => {
    const all = q => [...branch.querySelectorAll(q)];
    const roles = all('[data-role-button]'), slots = all('[data-slot-button]');
    const panels = all('[data-panel]'), visited = new Set();
    if (!roles.length || !slots.length || !panels.length) throw Error('No rank controls');
    for (const r of roles) {
        r.click();
        const mode = r.dataset.roleButton;
        if (r.getAttribute('aria-pressed') !== 'true') throw Error('Inactive role ' + mode);
        const available = panels.filter(p => p.dataset.panel === mode);
        if (!available.length) throw Error('Missing mode ' + mode);
        for (const s of slots.filter(s => available.some(p => p.dataset.slot === s.dataset.slotButton))) {
            if (available.length > 1 && !s.getClientRects().length) throw Error('Hidden rank');
            s.click();
            const visible = panels.filter(p => p.getClientRects().length);
            if (s.getAttribute('aria-pressed') !== 'true' || visible.length !== 1 ||
                visible[0].dataset.panel !== mode || visible[0].dataset.slot !== s.dataset.slotButton ||
                !visible[0].innerText.trim()) throw Error('Wrong rank ' + mode + '/' + s.dataset.slotButton);
            if (document.documentElement.scrollWidth > innerWidth + 1) throw Error('Rank overflow');
            visited.add(visible[0]);
        }
    }
    if (visited.size !== panels.length) throw Error('Unreachable QPM panel');
    return branch.dataset.qpmBranch;
}"""


def check(page, folder):
    source = folder / "results.json"
    assert source.is_file() and not source.is_symlink(), source
    results = json.loads(source.read_bytes())
    assert results["observation_id"] and (not folder.name.startswith("obs_") or
                                         folder.name == results["observation_id"]), folder
    errors, anchors, links = [], {}, {}
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("requestfailed", lambda request: errors.append(request.failure))
    for name in PAGES:
        file = folder / name
        assert not file.is_symlink() and file.is_file(), file
        page.goto(file.as_uri(), wait_until="load")
        assert "SeqClue" in page.title() and "QPM Sentinel" not in page.content(), file
        ids = page.locator("[id]").evaluate_all("els => els.map(e => e.id)")
        assert len(set(ids)) == len(ids), (file, "duplicate IDs")
        anchors[file] = set(ids)
        links[file] = page.locator("a[href]").evaluate_all("els => els.map(e => e.href)")
        page.evaluate("document.images.length && Array.from(document.images, e => e.loading='eager')")
        page.wait_for_function("Array.from(document.images).every(e => e.complete && e.naturalWidth > 0)")
        if name == "report.html":
            assert page.locator('header a[href="detail.html"]').count() == 1, file
            assert not page.locator('a[href="detail.html#coverage"], a[href="detail.html#csa-diagnostics"]').count(), file
        else:
            for selector in ("#csa-diagnostics", "#stat-priority #coverage"):
                assert page.locator(selector).count() == 1, (file, selector)
            branches = [b.evaluate(TOGGLES) for b in page.locator("section[data-qpm-branch]").all()]
            assert sorted(branches) == sorted(results["screening"]["branches"]), (file, branches)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), file
        assert not errors, (file, errors[:3])
    for file, targets in links.items():
        reached = set()
        for url in targets:
            parsed = urlsplit(url)
            target = Path(unquote(parsed.path)).resolve()
            assert parsed.scheme == "file" and not parsed.netloc, (file, "external link")
            assert target.is_relative_to(folder) and target.is_file(), (file, target)
            if target.suffix.lower() in (".html", ".htm"):
                assert target in anchors, (file, "unexpected report", target)
            if parsed.fragment:
                assert unquote(parsed.fragment) in anchors.get(target, set()), (file, parsed.fragment)
            reached.add(target)
        assert set(anchors) - {file} <= reached, (file, "missing navigation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument("--case", type=Path, action="append")
    select.add_argument("--fleet", type=Path)
    args = parser.parse_args()
    cases = args.case
    if args.fleet:
        root = args.fleet / "cases" if (args.fleet / "cases").is_dir() else args.fleet
        cases = [root] if (root / "results.json").exists() else sorted(root.glob("obs_*"))
    if not cases or not __debug__:
        parser.error("No cases found, or assertions are disabled")
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        context = browser.new_context(offline=True, service_workers="block")
        context.route("**/*", lambda r: r.continue_() if r.request.url.startswith("file:") else r.abort())
        context.set_default_timeout(15000)
        for folder in cases:
            for width in (1280, 390):
                page = context.new_page()
                page.set_viewport_size({"width": width, "height": 880})
                check(page, folder.resolve(strict=True))
                page.close()
            print("OK 1280/390", folder.name, flush=True)
        browser.close()


if __name__ == "__main__":
    main()
