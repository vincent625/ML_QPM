# Genexus_QPM · QPM Sentinel

**v0.34.1 · Private/internal research and engineering prototype**

QPM Sentinel reads Genexus Customer Support Archives (CSAs) to investigate two different questions: *which barcode paths diverged during a run*, and *which measured signals help explain an unusually low read count*. It runs locally, reports what it compared, and does not change instrument settings.

| Investigation | What the report shows |
| --- | --- |
| Barcode dropout or imbalance | DNA and RNA yields assessed separately, affected and comparison paths, the earliest qualifying waveform difference and later supporting operations. |
| Low reads | QPM operation rankings against good-run history, plus the ten leading CSA plugin metrics compared with compatible earlier runs. |
| Flagged image-derived metric | Where verified, original plugin images from the target and a matched prior good run. The pictured peer is an individual run, **not** a median image. Native numerical fields remain numerical. |

Same-run, same-instrument and pooled all-instrument comparisons are shown separately. The historical pools overlap. A missing comparison is not a normal result, a large waveform deviation is not a p-value, and an image or waveform cannot by itself establish the cause of a failure.

## Try it without private assets

Use a Python environment with the [runtime dependencies](requirements.txt) installed. From the repository root:

```bash
python -m pip install -r requirements.txt
python examples/synthetic_deviation.py
python -m unittest discover -s tests -p test_synthetic_deviation_demo.py -v
```

The [synthetic demo](examples/synthetic_deviation.py) sends two invented pressure curves through the actual deviation and background scorers. It demonstrates scoring, not a full clinical or instrument workflow.

## Running on authorized local inputs

- [New CSA input](pipeline/run_manual_csa_plugin.py): use `--help` for archive inspection or a local replay. A full report needs a separately provisioned, compatible, trusted reference bank and its configured assets.
- [Prepared project](pipeline/qpm_dropout_plugin.py): use `--help` for selection by observation, archive or run. Keep generated reports and reference banks outside the checkout.
- Only load model/cache files from trusted internal sources. No private archives, production baselines, trained model binaries, original run images, or individual run reports are included here.

See [local usage and data requirements](docs/usage.md) for command examples and what to provision separately.

## Results

[Release notes and verification](docs/v0.34.1.md) describe what changed and what was withheld. The figure below is an **earlier retrospective benchmark**, not new training or a performance claim for the image-gallery release.

![Held-out instrument performance: median, context-only and full diagnostic models for total reads and mean read length.](docs/assets/outcome_models.png)

On held-out instruments the full model reduced mean absolute error from **27.45M to 10.64M reads** and from **32.54 to 14.56 bp** versus a median baseline. Context alone reached 11.53M and 17.06 bp. These models use information from the *same run*; they do not establish an ability to forecast the next poor run. QPM volume signatures refer to programmed commands, not independently measured delivery.

Maintainers: Yan Zhu and Chao Wang. See [internal-use notice](NOTICE.md).
