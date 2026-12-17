# Running locally

For the **SeqClue v0.38 single-archive and fleet commands**, start with [the current guide](v0.38.0.md). The earlier commands below are retained for existing deployments.

Use Python 3.11 with the pinned packages in `requirements.txt`. Start with `python examples/synthetic_deviation.py` if you do not have approved data. The synthetic result needs neither a model download nor an instrument connection.

For v0.35, see [how to verify the separately supplied production baseline](v0.35-baseline.md) and [how to open the ranked-step report demo](v0.35-report.md). The prebuilt synthetic HTML works offline without installing Python.

## Inspect a new CSA

Choose directories outside the source checkout. The inspection writes a local manifest and can stage an embedded archive; its output is **private**, even when you only request inspection.

```bash
python pipeline/run_manual_csa_plugin.py \
  --input-dir /path/to/approved/new_archives \
  --out /path/to/private/inspection \
  --stage inspect
```

## Produce a report

For an already prepared project, choose **one** selector: observation ID, archive ID, or run name. Use a local configuration appropriate to your authorized reference bank.

```bash
python pipeline/qpm_dropout_plugin.py \
  --project /path/to/approved/project \
  --config /path/to/private/qpm_dropout_plugin_config.json \
  --observation-id YOUR_OBSERVATION_ID \
  --output-dir /path/to/private/report
```

For a folder of new archives, use the manual runner with `--stage all`, an explicit `--baseline /path/to/approved/reference_snapshot`, and a fresh private output directory. The replay needs the **compatible prepared bank**, not just a folder containing good-run CSAs. An activated bank is checked against its manifest. The replay must not promote targets into the good-run bank.

The full bank for legacy replays is maintained separately from the compact [v0.38 banks](v0.38.0.md#required-private-references) used by `run_plugin.py`. Depending on the analysis, legacy replay may require original files for verified image galleries. Obtain these through your approved internal channel. Do not replace missing inputs with empty data to obtain a result.

The [legacy configuration](../configs/qpm_dropout_plugin_config.json) is retained for earlier banks. The [v0.35 policy examples](../configs/v0.35.0/) describe the combined-bank settings; an actual v0.35 replay uses the matching configuration and exclusion audit from the approved, verified bank. The portable examples use a generic veto-audit path. Keep the veto enabled: a missing configured audit is an error, not permission to use every run.

The report runtime is not an instrument installer or a live controller. Do not commit banks, archives, reports, run metadata or caches. Record the Git revision, bank manifest hash, target archive hash and configuration in the private analysis record.
