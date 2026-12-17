"""Offline chart of original flow readings with an optional pointwise peer reference."""
import math
from numbers import Real


TARGET = "#b43e13"
MEDIAN = "#00665f"
BAND = "#bde3d9"


def _series(values, n=None):
    points = tuple(values)
    if len(points) < 2 or (n is not None and len(points) != n):
        raise ValueError("Flow traces must share at least two contiguous flow indices")
    if any(isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) for x in points):
        raise ValueError("Expected finite numeric flow readings")
    return tuple(map(float, points))


def _axis(minimum, maximum):
    """Full, linear scale including spikes, with a nonzero range for constant traces."""
    band = maximum - minimum
    pad = .055 * band if band else max(1, abs(maximum) * .02)
    low, high = minimum - pad, maximum + pad
    step = (high - low) / 4
    if not math.isfinite(step) or step <= 0:
        raise ValueError("Invalid flow scale")
    power = 10 ** math.floor(math.log10(step))
    stride = min((m * power for m in (1, 2, 2.5, 5, 10)), key=lambda x: abs(x - step))
    ticks = range(math.ceil(low / stride), math.floor(high / stride) + 1)
    return low, high, [i * stride for i in ticks]


def _key(color, text, dash=False):
    rule = f"2px {'dashed' if dash else 'solid'} {color}"
    return (f'<span style="display:inline-flex;gap:.35rem;align-items:center">'
            f'<i style="width:1.4rem;border-top:{rule}"></i>{text}</span>')


def render_chart(target, median=None, lower=None, upper=None):
    """Render consecutive flow indices starting at zero, never smooth or impute values.

    Supply the median alone for a sparse reference, or neither median nor band
    when no reference is available. The caller reports the donor count and source.
    """
    target = _series(target)
    n = len(target)
    if median is not None:
        median = _series(median, n)
    if (lower is None) != (upper is None) or (lower is not None and median is None):
        raise ValueError("A reference band requires both bounds and the median")
    if lower is not None:
        lower, upper = _series(lower, n), _series(upper, n)
        if any(not a <= b <= c for a, b, c in zip(lower, median, upper)):
            raise ValueError("The median must be inside the reference band")

    lo, hi, ticks = _axis(min(min(target), min(lower or median or target)),
                          max(max(target), max(upper or median or target)))

    # Text remains at the report font size on phones. SVG and HTML ticks
    # share a proportional coordinate system independent of the viewport.
    def x(i):
        return i / (n - 1)

    def y(v):
        return (hi - v) / (hi - lo)

    def points(values, reverse=False):
        indexes = range(n-1, -1, -1) if reverse else range(n)
        return " ".join(f"{1000*x(i):.2f},{200*y(values[i]):.2f}" for i in indexes)

    keys = [_key(TARGET, "This run")]
    description = (f"{n:,} sequencing flows, indices 0–{n-1}. "
                   f"Recorded flow rate ranges from {min(target):.5g} to {max(target):.5g}.")
    if median is not None:
        keys.append(_key(MEDIAN, "Lane-matched median", dash=True))
        description += f" Peer median ranges from {min(median):.5g} to {max(median):.5g}."
    if lower is not None:
        keys.append(f'<span><i style="display:inline-block;width:1.3rem;height:.65rem;background:{BAND};'
                    'border:1px solid #8cbaae;margin-right:.35rem"></i>Peer 5th–95th</span>')
        description += " Shading shows the peer 5th–95th percentiles at each flow."

    grid, labels = [], []
    for v in ticks:
        grid.append(f'<line x1="0" x2="1000" y1="{200*y(v):.3f}" y2="{200*y(v):.3f}" '
                    f'stroke="{"#9eb4af" if v == 0 else "#e0eae7"}" vector-effect="non-scaling-stroke"/>')
        labels.append(f'<span style="position:absolute;right:calc(100% + .4rem);top:{100*y(v):.3f}%;'
                      f'transform:translateY(-50%)">{v:.6g}</span>')
    steps = min(4, n-1)
    for j in range(steps+1):
        i = round((n-1)*j/steps)
        dx = 0 if j == 0 else -100 if j == steps else -50
        labels.append(f'<span style="position:absolute;left:{100*x(i):.3f}%;top:calc(100% + .25rem);'
                      f'transform:translateX({dx}%)">{i}</span>')

    paths = []
    if lower is not None:
        paths.append(f'<polygon points="{points(lower)} {points(upper,True)}" fill="{BAND}"/>')
    paths.append(f'<polyline fill="none" stroke="{TARGET}" stroke-width="1.65" stroke-linejoin="round" '
                 f'vector-effect="non-scaling-stroke" points="{points(target)}"/>')
    if median is not None:
        paths.append(f'<polyline fill="none" stroke="{MEDIAN}" stroke-width="2.1" stroke-dasharray="6 4" '
                     f'vector-effect="non-scaling-stroke" points="{points(median)}"/>')
    return (
        '<figure style="margin:.8rem 0;break-inside:avoid;color:#365856;font:normal .8rem/1.4 system-ui,sans-serif;'
        'font-variant-numeric:tabular-nums">'
        '<figcaption style="display:flex;flex-wrap:wrap;align-items:center;gap:.35rem 1rem;justify-content:space-between">'
        '<strong style="color:#183d3d">Recorded flow rate</strong>'
        f'<span style="display:flex;align-items:center;gap:.25rem 1rem;flex-wrap:wrap">{"".join(keys)}</span></figcaption>'
        '<div style="position:relative;margin:.8rem .15rem 1.45rem 3.2em;line-height:1.15;white-space:nowrap">'
        '<svg class="flow-trace-chart" xmlns="http://www.w3.org/2000/svg" role="img" '
        'viewBox="0 0 1000 200" preserveAspectRatio="none" '
        'style="display:block;width:100%;height:clamp(150px,20vw,218px);background:#fafcfb;border-bottom:1px solid #afc3bf">'
        f'<title>{description}</title>{"".join(grid)}{"".join(paths)}</svg>'
        f'<div aria-hidden="true">{"".join(labels)}</div></div>'
        '<div style="text-align:center;padding-left:3.2em">Sequencing flow index</div></figure>'
    )
