"""Mode × display-position switch for a sealed unified Genexus detail page.

Only navigator markup changes. The original section for each operation contains
the complete unchanged cards and SVGs. Native fragment navigation reveals its
ancestor <details>; the common name makes all panels in one branch exclusive.
Browsers can thus handle direct URLs, Back and keyboard controls without JS.
"""
from collections import defaultdict
from html import escape
import re

MODES = {
    "independent": ("Independent discovery", "Each view has its own ranked list. The same display position can show different operations. Tied priorities keep their published rank."),
    "matched": ("Matched events", "Compare the source report’s matched operations. An unavailable comparison is not replaced by another event."),
    "earliest": ("Earliest divergence", "First published operation passing the D and E gates in each view. Chronology does not establish onset or cause."),
    "supported": ("First statistically supported", "First qualifying divergence with statistical support in that view. An unreported test is not a negative result."),
    "top": ("Highest-ranked operation", "Highest published priority in each view. Ties are retained; display order is not a tiebreaker."),
    "later": ("Later support", "A later, distinct operation selected by the source report. It provides context, not independent confirmation or a causal sequence."),
    "shared": ("Shared operations", "Operations identified by the source report as qualifying across its comparison views. The historical reference pools overlap."),
    "unresolved": ("D only", "Deviation D was available without the matched background needed for excess E. No combined rank is assigned."),
    "exact": ("Exact operation", "Inspect the selected published operation. Cross-view cards appear together only for a comparison explicitly paired in the source report; a missing counterpart is never substituted."),
}


_ORDER = ('independent', 'matched', 'earliest', 'later', 'supported', 'top',
          'shared', 'unresolved', 'exact')
_BRANCH = re.compile(r'<div class="dx-explorer" data-dx-branch="(barcode|low)">')
_END = '</details></div></section></section>'
_PANEL = re.compile(r'<section class="dx-panel" id="dx-(barcode|low)-([a-z]+)-([1-9]\d*)"'
                    r' data-panel="\2" data-slot="\3" aria-label="[^"]+">.*?</section>', re.S)
_LEGEND = re.compile(r'<div class="legend"[^>]*>.*?</div>', re.S)
_OP = re.compile(r'<article class="card" data-view="[^"]+" data-op="(\d+)">')
_MARK = '<style id="qpm-rank-toggle-style">'

_STYLE = """
.rk-toggle{margin:.5rem 0;color:#173d38}
.rk-toggle .rk-eyebrow{margin:0;font:700 .73rem/1.4 system-ui;letter-spacing:.055em;color:#516960;text-transform:uppercase}
.rk-toggle .rk-switch{background:#f4f8f5;border:1px solid #d1dfd8;border-radius:.65rem;padding:.7rem .8rem;display:grid;gap:.6rem;margin-bottom:.65rem}
.rk-toggle .rk-switch nav{display:flex;align-items:center;flex-wrap:wrap;gap:.32rem .38rem;margin:0}
.rk-toggle .rk-switch a{padding:.3rem .58rem;background:#fff;border:1px solid #b4c9c0;border-radius:.35rem;text-decoration:none;color:#234e45;font:600 .86rem/1.35 system-ui;display:inline-flex;align-items:center;justify-content:center}
.rk-toggle .rk-switch a:hover{background:#e1eee8;color:#163f35}
.rk-toggle .rk-switch a:focus-visible{outline:3px solid #226da1;outline-offset:2px}
.rk-toggle .rk-switch .rk-rank{min-width:1.7rem}
.rk-toggle .rk-switch .rk-ranks{display:none;padding-top:.45rem;border-top:1px solid #d5e1db;min-width:0}
.rk-toggle .rk-switch .rk-label{margin-right:.3rem;font-weight:700;font-size:.83rem;color:#375a50}
.rk-toggle .rk-switch .rk-empty{color:#53675e;font-size:.86rem}
.rk-toggle .rk-selected-word{display:none}
.rk-toggle .rk-small{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap}
.rk-toggle details.rk-sheet{margin:0;padding:0;border:0;border-radius:0;box-shadow:none;background:none}
.rk-toggle details.rk-sheet>summary[hidden]{display:none}
/* Same-document Back/Forward may restore the fragment but not the native
   open attribute. Present that URL's actual target, not a stale open sheet. */
.rk-toggle:has(>.rk-sheet>.dx-panel:target)>.rk-sheet:not(:has(>.dx-panel:target)){display:none}
.rk-toggle>.rk-sheet:has(>.dx-panel:target)::details-content{content-visibility:visible;display:block}
.rk-toggle .rk-mode-title{margin:.6rem 0 .2rem;font:bold 1.02rem/1.3 system-ui;color:#214d43}
.rk-toggle .dx-panel{scroll-margin-block-start:min(14rem,35vh)}
@media(max-width:650px){.rk-toggle .rk-switch{padding:.6rem}.rk-toggle .rk-switch a{padding:.4rem .55rem}.rk-toggle .dx-panel{scroll-margin-block-start:min(24rem,51vh)}}
"""


def _need(ok, msg):
    if not ok:
        raise ValueError(msg)


def _switch(branch, old):
    matches = tuple(_PANEL.finditer(old))
    _need(matches and len(matches) == old.count('<section'), 'Unrecognized or missing operation panel')
    groups = defaultdict(list)
    for match in matches:
        b, mode, idx = match.groups()
        _need(b == branch and mode in _ORDER and int(idx) == len(groups[mode]) + 1,
              'Unexpected branch, duplicate position or noncontiguous ranking')
        groups[mode].append(match[0])
    _need(set(groups) == set(_ORDER), 'Missing waveform comparison mode')
    legends = _LEGEND.findall(old)
    _need(len(legends) == 1, 'Missing comparison legend')
    css, controls, ranks, sheets = [], [], [], []
    selected = '<span class="rk-selected-word rk-small"> (selected)</span>'
    zone = f'.rk-toggle[data-dx-branch="{branch}"]'
    def active(selector):
        return (selector+'{background:#086958;color:#fff;border-color:#086958;box-shadow:inset 0 -2px #034c40}'+
                selector+' .rk-selected-word{display:block}')
    def current_sheet(mode, pos=None):
        part=f'[data-rk-sheet="{mode}"]'
        if pos is not None:
            part+=f'[data-rk-position="{pos}"]'
        return (zone+':is(:has(>.rk-sheet'+part+'>.dx-panel:target),'
                ':not(:has(>.rk-sheet>.dx-panel:target)):has(>.rk-sheet[open]'+part+'))')
    for mode in _ORDER:
        title, note = MODES[mode]
        label = escape(title)
        key = f'dx-{branch}-{mode}'
        panels = groups[mode]
        current = current_sheet(mode)
        css.append(current+f' .rk-ranks[data-rk-positions="{mode}"]'+'{display:flex}')
        css.append(active(current+f' .rk-switch [data-rk-mode="{mode}"]'))
        empty = '<p class="dx-position-note">No published positions</p>' in panels[0]
        _need(not empty or len(panels) == 1, 'No published positions but multiple ranked panels')
        controls.append(f'<a href="#{key}-1" data-rk-mode="{mode}" aria-controls="{key}-1">{label}{selected}</a>')
        row = [f'<nav class="rk-ranks" data-rk-positions="{mode}" aria-label="{label} positions">']
        if empty:
            row.append('<span class="rk-empty">No published positions for this view.</span>')
        else:
            row.append('<span class="rk-label">'+('Operation' if mode=='exact' else 'Display position')+'</span>')
        for pos, panel in enumerate(panels, 1):
            ref = f'{key}-{pos}'
            if not empty:
                ops = list(dict.fromkeys(_OP.findall(panel)))
                optxt = ', '.join(ops)
                choice = f'Op {ops[0]}' if mode=='exact' and len(ops)==1 else str(pos)
                info = f'{title}, position {pos} of {len(panels)}' + (f' · Op {optxt}' if optxt else '')
                row.append(f'<a class="rk-rank" data-rk-rank="{pos}" data-rk-for="{mode}" '
                           f'href="#{ref}" aria-controls="{ref}" title="{escape(info)}">{choice}{selected}</a>')
                css.append(active(current_sheet(mode,pos)+' '
                                  f'[data-rk-for="{mode}"][data-rk-rank="{pos}"]'))
            opened = ' open' if mode=='independent' and pos==1 else ''
            sheets.append(f'<details class="rk-sheet" name="qpm-switch-{branch}" data-rk-sheet="{mode}" '
                          f'data-rk-position="{pos}"{opened}><summary hidden>{label} · {pos}</summary>'
                          f'<h5 class="rk-mode-title">{label}</h5><p class="dx-note">{escape(note)}</p>'
                          f'{panel}</details>')
        ranks.append(''.join(row)+'</nav>')
    result = (f'<div class="dx-explorer rk-toggle" data-dx-branch="{branch}">'
              '<h4 class="dx-title">Workflow evidence explorer</h4>'
              '<p class="dx-note">Choose a view, then a display position to switch the waveforms below.</p>'
              '<div class="rk-switch"><p class="rk-eyebrow">Evidence view</p>'
              f'<nav aria-label="{branch} waveform views">'+''.join(controls)+'</nav>'+''.join(ranks)+'</div>'
              +legends[0]+''.join(sheets)+'</div>')
    return result, ''.join(css)


def render(detail_html: str) -> str:
    """Upgrade the local selector in each investigated branch; otherwise return original bytes."""
    _need(isinstance(detail_html, str) and _MARK not in detail_html and
          '<style id="unified-detail-style">' in detail_html, 'Not original unified detail HTML')
    branches=list(_BRANCH.finditer(detail_html))
    _need(len(branches)==detail_html.count(' data-dx-branch=') and
          len(set(b[1] for b in branches))==len(branches),'Unexpected waveform branch wrapper')
    if not branches:
        return detail_html
    output, rules, cursor=[], [], 0
    for b in branches:
        close = detail_html.find(_END, b.end())
        _need(b.start()>=cursor and close>=b.end(), 'Unclosed or nested waveform explorer')
        end=close+len('</details></div>')
        block, css = _switch(b[1], detail_html[b.end():end])
        output.extend([detail_html[cursor:b.start()], block])
        rules.append(css)
        cursor=end
    output.append(detail_html[cursor:])
    html=''.join(output)
    _need(html.count('</head>')==1, 'Missing case stylesheet location')
    return html.replace('</head>', _MARK+_STYLE+''.join(rules)+'</style></head>', 1)

def _main():
    """Offline, fail-closed adapter for existing, trusted unified detail HTML."""
    import argparse
    import hashlib
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Trusted, previously verified v0.35 unified detail HTML (not a CSA).")
    p.add_argument("destination", type=Path, help="New file alongside the source, to preserve relative diagnostics links.")
    p.add_argument("--sha256", required=True, help="Expected source_detail content SHA-256 from your trusted release receipt.")
    args = p.parse_args()
    if args.source.resolve().parent != args.destination.parent.resolve():
        p.error("Destination must be beside the source; the renderer preserves relative links.")
    if not re.fullmatch(r"[a-fA-F0-9]{64}", args.sha256):
        p.error("Expected a 64-character SHA-256 digest.")
    data = args.source.read_bytes()
    if hashlib.sha256(data).hexdigest() != args.sha256.lower():
        p.error("Source hash mismatch; no output written.")
    output = render(data.decode("utf-8"))
    with args.destination.open("xb") as f:
        f.write(output.encode("utf-8"))


if __name__ == "__main__":
    _main()
