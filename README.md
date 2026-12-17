# SeqClue for Genexus

**v0.36.0 · Formerly QPM Sentinel · Private/internal research and engineering prototype**

A sequencing run can pass its total-read target while individual barcodes lose most of their reads. Another run can produce too few reads even though its barcode yields are balanced. SeqClue investigates these as **two different problems**.

Qualitative Pipetting Monitoring (QPM) records aspiration and dispense waveforms across thousands of workflow operations. SeqClue connects those traces to barcode paths, sequencing outcomes and plugin measurements in a Genexus Customer Support Archive (CSA). The local report shows **what differed, when it first appeared, and what evidence supports or weakens that lead**. It does not change instrument settings or establish root cause.

[See the features](#visual-guide) · [Try the synthetic demo](#quick-start-no-csa-required) · [Read a report](#how-to-read-a-report) · [See the results](#what-the-studies-found) · [Run on an approved CSA](docs/usage.md)

## What's new in v0.36.0

- **One command for a new CSA or a fleet.** [run_plugin.py](pipeline/run_plugin.py) uses one reporting pipeline for both. It generates reports directly from numerical evidence, without opening earlier HTML reports.
- **Two pages per case.** Start with `report.html` for the screening reason and leading evidence. Open `detail.html` for interactive QPM rankings, matched waveforms, coverage and CSA comparisons. Use `results.json` for structured results.
- **More low-read evidence.** Review ranked metrics together with sequencing flow per active lane, vacuum and library-preparation checks, including temperature. Missing evidence remains unresolved.

[v0.36 setup and limitations](docs/v0.36.0.md) · [Source modules](pipeline/seqclue_pipeline/) · [Portable tests](tests/)

## v0.35 reference bank and synthetic demo

- **Try the ranked-step report:** download [the standalone synthetic HTML](examples/synthetic_rank_report.html) and open it in your browser. In **Independent discovery**, position 2 can show a different operation in each comparison; in **Matched events**, the operation stays fixed across columns. Switch to **Later support** to see a subsequent step without opening another report. The plots and numbers in the demo are invented. [Report guide](docs/v0.35-report.md)
- **Use the correct baseline:** the combined cohort spans **3,335 archives, 2,335 physical runs and 48 instruments**. The actual waveform reference contains **157,126 eligible waveforms from 372 runs on 20 instruments**. Those are fleet totals, not the number of historical peers available for any one operation. Git includes the [pinned baseline receipt](configs/v035_baseline_receipt.json) and a [local verifier](docs/v0.35-baseline.md), **not** the production bank.
- **Know what changed:** the internal presentation covers **2,738 run/lane reports**. The ranked-step update kept the existing v0.35 scores and saved waveforms; it changed how investigators navigate them. Real reports and original plugin images remain in controlled storage. The repository includes reporting code and an offline example, not the fleet of private reports.

## What changed since v0.18?

| When investigating… | What the current report adds |
| --- | --- |
| **Barcode dropout or imbalance** | The screen can detect a low-yield group even when it contains most of the barcodes. It separates low-yield from overrepresented candidates, then maps affected and comparison paths to workflow operations. |
| **An unusual QPM waveform** | See the waveform difference **D** and how far it exceeds its matched background **E**. Switch between independently ranked leads and the **same target operation** across comparison views. Earliest observed, first statistically supported, highest-ranked and later supporting events are distinguished. |
| **Low reads without a barcode flag** | Review both the historical **QPM** comparison and the **top 10 CSA plugin metrics** from the total-read model. The list reflects global model importance; the target measurements and prior-good-run ranges are specific to the case. Missing metrics aren't counted as normal. |
| **An out-of-range image metric — new in v0.34.1** | Open the **original plugin images** that contributed to the measurement and, when verified, the same scientific view from one matched prior good run. The numerical peer distribution remains available separately. |

## Visual guide

The next two figures illustrate how to read the evidence. All barcode yields, waveforms and metric values in **these two examples** are synthetic; neither figure is a screenshot from a customer run.

### Barcode imbalance: follow the affected path

![Synthetic DNA barcode 2 yields 0.35 million reads versus 7.3–7.8 million in three comparison paths. Its aspiration dips farther and its later dispense peaks higher than the comparison median.](docs/assets/barcode_walkthrough.png)

A visible waveform difference can guide inspection even when only one barcode is affected. With a single affected path, the comparison is descriptive: it does not establish that an operation caused the imbalance.

### Low reads: check pipetting and plugin metrics separately

![Synthetic GX8 lane with 18 million reads against a 25 million minimum. One dispense stays inside its prior QPM band, while RawTrace image-entropy spread is 0.360 bits, below the 20-peer range of 0.397–0.443.](docs/assets/low_read_walkthrough.png)

The illustrated dispense is not flagged; that does **not** clear other pipetting operations. The out-of-range RawTrace metric is the lead to inspect here. For an eligible flagged image metric, the report links the contributing **original target and matched peer images** when verified. A native numeric field has no equivalent image to open.

[Reproduce the barcode figure](docs/figures/render_barcode_walkthrough.py) · [Reproduce the low-read figure](docs/figures/render_low_read_walkthrough.py)

## Quick start: no CSA required

For a visual walkthrough, open [the synthetic ranked report](examples/synthetic_rank_report.html) **after downloading it**. GitHub's file viewer shows the HTML source rather than running the controls. The separate command below demonstrates the numerical scorer.

From the repository root, with Python 3.11 on Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/synthetic_deviation.py
```

The [demo](examples/synthetic_deviation.py) prints scores for two **invented** traces using the real waveform scorer. A trace identical to its template gives **D = 0.00**; increasing its excursion gives **D = 4.39, E = 6.61**, with amplitude the largest contributor. Neither trace has command/reply timestamps, so timing is omitted rather than treated as zero. The demo prints JSON; it does not generate a case report or measure a delivered volume.

## How to read a report

```mermaid
flowchart LR
    A["CSA: barcode yields, QPM and plugin results"] --> B["Screen barcode balance and read yield"]
    B -->|Barcode flag| C["Map affected and comparison paths"]
    C --> D["Compare within the run and against prior good runs"]
    B -->|Low performance| E["Compare QPM operations with history"]
    B -->|Low performance| F["Compare top 10 CSA metrics with prior good runs"]
    D --> G["Report: waveforms, coverage and supporting evidence"]
    E --> G
    F --> G
```

**1. Start with the outcome.** Barcode bars use a linear read scale. DNA and RNA are screened separately; controls are excluded from grouping. Where expected allocation is unknown, a split is **relative imbalance**, not proof of unintended sample loss. Barcode-specific QPM analysis runs only for verified `sampleToReport` workflows. Low-performance analysis can run separately, including for `libraryToReport`.

For reads, distinguish **below the chip/lane minimum** from **low relative to matched peers**. The project screening minima are **12.5M per analyzed lane for GX5**, **25M for GX7/GX8**, and **50M for GX9**. They are not manufacturer acceptance specifications. A run can pass the absolute minimum and still be flagged relative to peers.

**2. Compare the waveforms.** Each view answers a different question:

| View | Comparison | What to watch for |
| --- | --- | --- |
| **Same run** | Affected versus surviving/comparison barcode paths at a mapped operation group | A single affected path can still be plotted. Same-run AUC and permutation inference require at least three independent paths per group; retries don't add replication. |
| **Same instrument** | Target operation versus compatible operations from earlier good runs on this instrument | Match operation type, liquid class, volume, pipette, geometry and command settings—not the operation number alone. |
| **All instruments** | Target versus a pooled, compatible good-run history **including** the target instrument when eligible | This pool overlaps the same-instrument pool. Agreement is useful but is not independent confirmation. |

Historical waveform references can be displayed from **one compatible prior physical run**. That does not make a percentile or statistical test reliable: check the counts, calibration status and missing evidence on each card. Historical **outcome** comparisons have a separate default minimum of **eight** compatible prior physical runs. Traces marked `Er72` are excluded from scoring and evidence selection.

**3. Separate magnitude, unusualness and statistical support.** **D** combines amplitude, contour shape, verified command-to-reply elapsed time and localized differences over the available components. **E = 1** is the matched background's empirical 95th percentile, not a p-value. The shortlist requires **D ≥ 1 and E > 1**; within each evidence tier, the report averages the D and E **ranks**, not their raw values. In the v0.35 diagnostic brief, adjusted **p ≤ 0.05** takes priority over a raw-p-only finding, which is not corrected for multiple testing. If the background is unavailable, D can still be shown separately. The report does not force five findings.

In **Independent discovery**, each view can select a different operation. Use **Matched event** to compare the same target operation across views. “Earliest” means the first *covered* operation meeting the stated rule—not necessarily the start of the failure.

**4. Inspect the evidence behind a low-read metric.** For example, if **RawTrace image-entropy spread** falls below its matched range, open the **numerical peer comparison** first: how far outside is it, and how many good physical runs contributed? Then open **View original plugin images** to inspect matched views side by side. The pictured peer is one actual run, not an average image; the metric summarizes a set of images, not necessarily the first image shown. A native ChipDiagnostics number has no “original image” for that field. RawTrace and chip clues identify what to investigate, not a confirmed Nuc/Salt or chip fault.

## What the studies found

**Fleet coverage and original-image evidence.** The project screened **2,630 archive entries**. The v0.34.1 audit covered **2,059 run/lane reports**, representing **1,789 physical runs on 43 instruments**. It republished the existing scores; it did not retrain the models. Of **372 flagged metric results**, **219** had verified target and matched peer images, **142** were native numeric results, and **11** had no publishable original. Galleries appeared in **108 reports**. These are counts of evidence availability, not diagnostic accuracy. [Release audit summary](docs/v0.34.1.md)

**Same-run sequencing outcomes.** In the earlier leave-one-instrument-out Elastic Net study, lower mean absolute error (MAE) was better:

| Outcome | Median baseline | Context alone | Full diagnostic model |
| --- | ---: | ---: | ---: |
| Total reads (million reads) | 27.45 | 11.53 | **10.64** |
| Mean raw read length (bp) | 32.54 | 17.06 | **14.56** |

![Held-out instrument prediction errors for total reads and raw read length: median baseline, context alone and full diagnostic model.](docs/assets/outcome_models.png)

The read-count and read-length evaluations covered **1,665** and **1,663** physical runs, respectively, across **42 instruments**. Context explained much of the gain over the median; adding diagnostics improved both outcomes further. Raw read accuracy had too few labels for a reliable evaluation. In a separate six-instrument, 312-run experiment, earlier CSA data did **not** reliably improve next-run forecasts over recent outcomes alone.

**What QPM recognizes about transfer volume.** In an earlier held-out-instrument benchmark, each PIP2 task used **five programmed volume levels**, **450 physical runs** and **43 instruments**. Each heatmap row is a liquid class and operation; its label lists the five volumes. The outlined column shows the model chosen **inside training** rather than the best-looking model on the test set.

![Balanced accuracy on unseen instruments across six PIP2 liquid-class and operation tasks. Models selected inside training scored 70.2–84.9%, versus majority-class baselines of 20.0–21.1%.](docs/assets/qpm_volume_models.png)

<details>
<summary>Read the model-selection results as a table</summary>

| Liquid class | Aspiration | Dispense |
| --- | ---: | ---: |
| 49 | 70.2% | 80.8% |
| 55 | 77.6% | 83.3% |
| 61 | 84.9% | 84.9% |

</details>

Majority-class baselines were **20.0–21.1%**. A separate Extra Trees regression benchmark had **12.18 µL MAE** against the programmed volume on unseen instruments. These are nominal-volume signatures. Independent volume measurements are needed before claiming that a pipette actually under- or over-delivered.

## Run on approved data

| I have… | Where to start |
| --- | --- |
| A single CSA or the retained fleet and approved private inputs | [SeqClue v0.36](docs/v0.36.0.md): use `python pipeline/run_plugin.py --help` to see both modes. |
| A folder of new CSA files | [Manual replay](pipeline/run_manual_csa_plugin.py): use `--stage inspect` for an inventory; a full replay needs a compatible private reference bank. |
| A prepared project and an observation, archive or run identifier | [Report entry point](pipeline/qpm_dropout_plugin.py): choose one selector and a private output directory. |
| No instrument data | Open the [interactive sample report](examples/synthetic_rank_report.html), run the synthetic scorer above, or run the [packaged tests](tests/). None requires instrument access. |

[Local usage guide](docs/usage.md) · [Screening and matching policies](configs/) · [v0.35 release notes](docs/v0.35.0.md) · [Earlier v0.34.1 source inventory](docs/release-source-v0.34.1.json)

## Verification and limits

- **Portable checkout:** To repeat the tests on Linux, install pytest in the environment above and run `PYTHONPATH=pipeline python -m pytest -q tests`. See the [v0.35 verification notes](docs/v0.35.0.md) for what the source-only release does and does not verify.
- **Reproducibility:** Record the code revision, configuration, target archive hash and reference-bank manifest with a private report. No customer archives, original run images, individual reports, trained model binaries or production baselines are distributed here. Only load private model/cache files from trusted sources.
- **Next validation:** Compare leads against blinded engineering reviews and independently measured transfer volumes; measure review time, false alarms and unresolved cases in a pilot. The software tests do not establish diagnostic sensitivity, cost savings or clinical suitability.

**SeqClue author:** Yan Zhu. **Project team:** Yan Zhu and Chao Wang. See the [private/internal use notice](NOTICE.md) before redistribution.
