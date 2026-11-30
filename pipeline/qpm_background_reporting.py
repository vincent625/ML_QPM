"""Report text for descriptive excess and separately held-out calibration."""
from __future__ import annotations

import html


def html_section(manifest: dict | None) -> str:
    if not manifest:
        return ""
    alpha = html.escape(str(manifest.get("alpha", .05)))
    return f'''<section id="historical-background"><h2>Historical abnormalities: background first, ranking second</h2>
<p><strong>E = (target D − background median D) / (background 95th-percentile D − background median D).</strong>
E = 1 is the empirical upper reference boundary. Only resolved E &gt; 1 events enter the historical anomaly shortlist.
E measures excess, not a probability or “times more significant.” Each comparison view has its own matched background.
Fewer than three good runs, flat or unstable backgrounds remain unresolved; within-background results are retained in the audit and do not certify normality.</p>
<p>Independent historical panels distinguish <strong>calibrated significant abnormalities</strong> from
<strong>exploratory above-background abnormalities</strong>. The former are ordered by adjusted probability then E;
the latter by E within matching component coverage. Up to five qualifying events are shown; empty slots are never filled with ordinary or unresolved operations.
A separate same-run difference is retained even if historical comparison is within background.</p>
<p><strong>Two scores, two purposes:</strong> displayed D and E use the descriptive full matched reference.
The separately labeled calibration D uses a template and amplitude/shape/timing/local scales fitted only on a frozen reference partition.
Individual operations from disjoint good physical runs are then scored identically to the target.
One maximum score per compatible calibration run prevents repeated operations from inflating independent sample size;
operation counts and component coverage must match. Target and sibling observations are excluded.</p>
<p>The upper-tail rank probability is (1 + calibration run-maxima at least as large as target calibration D) / (n + 1).
This is conservative only under comparable, exchangeable good-run blocks; it is not a probability that the operation caused failure.
Benjamini–Yekutieli adjustment at alpha {alpha} covers all scanned operation-by-view hypotheses before E filtering, allowing arbitrary dependence.
Unavailable probabilities remain missing and cannot become significance. Pooled raw-count comparisons remain exploratory while cross-instrument sensor comparability is unverified.
Sparse calibration limits resolution: 18 calibration runs cannot produce a rank probability below 1/19.</p>
<p>Dropout specificity is separate: deviations also present in surviving paths suggest shared variation, not selective barcode loss.
Same-run path-label permutation tests retain their replication requirements and separate DNA/RNA BH adjustment.
Historical pools overlap and are not independent confirmation. No result establishes delivered volume, failure onset or a root cause.</p>
<p class="files"><a href="qpm_historical_background_audit.csv">Every historical operation and classification</a>
<a href="qpm_historical_calibration_blocks.csv">Disjoint reference/calibration membership and scores</a>
<a href="qpm_historical_background_manifest.json">Policy, multiplicity and calibration audit</a></p>
<p class="muted">Method references: <a href="https://doi.org/10.1214/22-AOS2244">Conformal outlier calibration</a>;
<a href="https://doi.org/10.1214/aos/1013699998">FDR control under dependence</a>.
These references motivate the method; they do not validate exchangeability in this observational instrument cohort.</p></section>'''
