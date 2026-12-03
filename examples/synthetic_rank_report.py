"""Create the standalone ranked-waveform demo using only invented inputs.

python examples/synthetic_rank_report.py --out /path/to/a/new-local-file.html
"""
import argparse
from html import escape
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from qpm_rank_toggle import MODES, render


VIEWS = (("same_run", "Same run"), ("same_instrument", "Same instrument"),
         ("all_instruments", "All instruments"))
OPS = {21: ("Transfer A · aspiration", -1), 22: ("Transfer A · dispense", 1),
       34: ("Transfer B · aspiration", -1)}
# Constructed positions and scores illustrate the navigator, not a fitted model.
ROWS = {"independent": [(21, 22, 21), (22, 21, 34)],
        "matched": [(21, 21, 21), (22, 22, 22)],
        "earliest": [(21, 21, 21)], "later": [(22, 22, 22)],
        "supported": [None], "top": [(21, 22, 21)], "shared": [(21, 21, 21)],
        "unresolved": [None], "exact": [(21, 21, 21), (22, 22, 22), (34, 34, 34)]}
SCORES = {21: ((3.2, 4.0), (1.5, 2.0), (2.8, 3.0)),
          22: ((2.1, 2.0), (2.2, 2.6), (1.1, 1.2)),
          34: ((0.7, 0.8), (0.9, 0.7), (1.8, 1.7))}
CSS = """
*{box-sizing:border-box}body{margin:0;background:#f4f6f3;color:#173937;font:16px/1.5 system-ui,sans-serif}
main{max-width:1100px;margin:auto;padding:1.5rem}header,.sheet{background:white;border:1px solid #cad9d1;
border-radius:.7rem;margin-bottom:1rem;padding:1rem 1.4rem}h1{font:700 clamp(1.7rem,4vw,3rem) Georgia,serif;
margin:.15em 0}h2,h3,h4,p{margin:.3em 0 .55em}.flag{letter-spacing:.09em;color:#346953;font-size:.8rem;
font-weight:bold}.brow{display:grid;grid-template-columns:3rem 1fr 5rem;gap:.6rem;align-items:center;
margin:.2rem 0;max-width:43rem}.track{background:#edf1eb}.bar{display:block;background:#238173;height:.7rem}
.bar.affected{background:#c46a35}.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.6rem;
margin-top:.65rem}.card{border:1px solid #cad9d1;background:#fff;border-radius:.5rem;padding:.65rem;min-width:0}
.card p,.legend,small{font-size:.85rem;color:#405b53}svg{width:100%;height:auto}.score{font-weight:bold}
.key{display:inline-block;width:1.3rem;border-top:3px solid #c46a35}.key.ref{border-top:2px dashed #267581}
a{color:#086958}.rk-toggle .dx-panel{scroll-margin-top:8rem}
@media(max-width:720px){main{padding:.55rem}.cards{grid-template-columns:1fr}}
"""


def wave(op, view_index):
    sign = OPS[op][1]
    def line(target):
        pts = []
        for i in range(25):
            t = i / 24
            base = 15 * math.sin(math.pi * t) ** 1.3
            event = (14 if op == 21 else 10 if op == 22 else 7) * math.exp(-((t - .67) / .19) ** 2)
            a = (base + event) if target else (base * (1 - .05 * view_index))
            pts.append(f"{8+t*200:.2f},{40-sign*a:.2f}")
        return " ".join(pts)
    return (f'<svg viewBox="0 0 216 82" role="img" aria-label="Invented operation {op}: '
            f'target and comparison waveform."><path d="M8 40H208" stroke="#e0e6df"/>'
            f'<polyline points="{line(False)}" fill="none" stroke="#267581" stroke-width="2" stroke-dasharray="4 3"/>'
            f'<polyline points="{line(True)}" fill="none" stroke="#c46a35" stroke-width="2.5"/></svg>')


def card(op, j, mode):
    key, title = VIEWS[j]
    d, e = SCORES[op][j]
    pair = "affected vs. comparison barcodes" if j == 0 else "affected vs. historical median"
    link = (f'<p><a href="#dx-barcode-exact-{list(OPS).index(op)+1}">Compare this operation across views</a></p>'
            if mode != "exact" else "")
    return (f'<article class="card" data-view="{key}" data-op="{op}"><h4>{title}</h4>'
            f'<p>Op {op} · {escape(OPS[op][0])}</p><div class="wave">{wave(op,j)}</div>'
            f'<p>{pair}</p><p class="score">D {d:.1f} · E {e:.1f}</p>{link}</article>')


def panel(mode, position, events):
    title = escape(MODES[mode][0])
    content = ('<p class="dx-position-note">No published positions</p><p>'
               + ("No statistical tests were performed in this illustration." if mode == "supported"
                  else "No background-missing example was constructed.") + '</p>' if events is None else
               '<div class="cards">' + ''.join(card(op, j, mode) for j, op in enumerate(events)) + '</div>')
    return (f'<section class="dx-panel" id="dx-barcode-{mode}-{position}" data-panel="{mode}" '
            f'data-slot="{position}" aria-label="{title} · position {position}">{content}</section>')


def prepared_detail():
    bars = []
    for i, v in enumerate((.72, 8.45, 8.92, 9.12), start=1):
        cls = " affected" if i == 1 else ""
        bars.append(f'<div class="brow"><b>DNA {i}</b><span class="track"><span class="bar{cls}" '
                    f'style="width:{v*10:.1f}%"></span></span><span>{v:.2f} M</span></div>')
    panels = ''.join(panel(mode, pos, events) for mode, rows in ROWS.items()
                     for pos, events in enumerate(rows, start=1))
    return ('''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>QPM Sentinel · synthetic ranked-waveform demo</title><style id="unified-detail-style">'''
            + CSS + '''</style></head><body><main><header><p class="flag">QPM SENTINEL · v0.35.0 · SYNTHETIC DEMO</p>
<h1>Barcode imbalance despite passing the read floor</h1><p>27.21 million reads · illustrative floor: 25 million.
One of four invented DNA barcodes has a lower yield.</p></header>
<section class="sheet"><h2>Barcode yield</h2><p>Assigned reads · linear scale, from zero to 10 million.</p>'''
            + ''.join(bars) + '''</section><section class="sheet"><section id="rankings-barcode">
<h2>Investigate the transfer</h2><p>Try <b>Independent discovery → 2</b>, then <b>Matched events → 2</b>.
Independent comparisons may select different operations; a matched comparison holds the operation fixed.</p>
<div class="dx-explorer" data-dx-branch="barcode"><div class="legend"><span class="key"></span> Target
 &nbsp; <span class="key ref"></span> Comparison · arbitrary sensor units vs. normalized operation progress</div>
<details><summary>Published positions</summary>'''
            + panels + '''</details></div></section></section><footer>This is an interface demonstration, not a fleet finding.
All counts, curves, D/E values and positions are invented. No instruments, samples, previous runs or archives were used.
No p-values, delivered-volume estimates or causal conclusions are reported.</footer></main></body></html>''')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New HTML file; an existing file is never overwritten")
    args = parser.parse_args()
    data = render(prepared_detail()).encode("utf-8")
    with args.out.open("xb") as f:
        f.write(data)


if __name__ == "__main__":
    main()
