# IEEE report figures — P0 handoff (review pending Figure 5)

Source experiment: `development` at `6a313852a6d1bb9d89b8cd3254840819b77ee807` (Nov. 24).
The original Phase 4 files in the parent directory remain untouched.
This directory contains the report's compact figures, supporting numerical
evidence, and a SHA-256 provenance manifest. Five of the six report assets are
byte-identical to the December 2 report package. Figure 5 is deliberately
marked **PROVISIONAL** because its source coefficient CSV is not proven to be
the locked fit. Do not merge an unqualified Figure 5 claim into the manuscript.

| Figure | Status and source |
|---|---|
| 1 | RQ1 validation comparison; official Blueprint table, zero-based error axis |
| 2 | RQ2 feature ablation; official Blueprint table, narrow MAE axis for small differences |
| 3 | Original archived RQ3 scatter; Git blob identity checked |
| 4 | Original archived RQ3 error/stratified plot; Git blob identity checked |
| 5 | Archived coefficients (associated Phase 4 train summary: 83,462 rows); provisional, not a verified locked-model fit |
| 6 | 83,461/21,204/1,496 eligible scoring observations, independently reconstructed from NBA logs; all scores included in 2-point bins, % within each cohort |

The independent scoring-log audit reproduced the eligible counts for all six
seasons and historical means to six decimal places, including both validation
baselines and the registered holdout baseline. It is a target/history audit,
**not** verification of all 18 feature columns or the exact Blueprint CSV bytes.
The eight observations at 62+ points (seven train, one validation) are included,
unlike the old 0–60-point plot. No new candidate was selected or tuned.
The holdout season-to-date mean (MAE 4.902868, RMSE 6.460845) is post hoc
context, not a change to the prespecified 10-game baseline. The locked
RQ3 result remains MAE 4.875 vs 4.922; RMSE 6.404 vs 6.493.

## Rebuild the review figures from tracked evidence

From the repository root:

```sh
uv sync --frozen --group dev
uv run --frozen python -m scripts.freeze_report_figures \
  --output-dir artifacts/ieee_archive
uv run --frozen python -m unittest discover -s tests -p 'test_report_figures.py' -v
```

The archive command verifies the RQ1/RQ2 source tables, histogram totals and
tail, required feature labels, and original RQ3 PNG blob identities. It never
claims to refit the frozen model. It creates the five supported figures and a
visibly provisional Figure 5, not a file named `fig5_coefficients.pdf`.
The output directory must not already exist. PDF/PNG bytes may vary with the
rendering environment and metadata; the checked-in files are the actual
report assets. See `provenance.json` for their exact SHA-256 hashes.
Optional `--nba-log-dir PATH` repeats the independent audit from the six
original LeagueGameLog player JSON responses named 2021-22.json through
2026-27.json; hashes are recorded in `evidence/source_log_sha256.json`.
Raw JSON files are intentionally not committed; the aggregate evidence is.

## Finalize using the official, checksum-matched team data

The original local-test ZIP/team cache is needed. The following are **not**
tracked Git files: the exact train/validation Feature CSVs and the registered
holdout clean CSV plus `report_test.json`. Obtain them from the team rather
than substitute a newly fetched cache. Their recorded identities are:

- Train: 83,461 rows; SHA-256
  `8dd8238d58def16ef522e55c0b648f4bbc1619830e0dda7c10329639499b6cdb`
- Validation: 21,204 rows; SHA-256
  `667d89f375d6d7c23f8f3deb0acbaa2c6711aec51273199e38c132eed54e99b5`
- Holdout: the registered regular-season window through 2026-11-22; 1,496
  eligible appearances of 5,545, 307 players and 104 eligible games;
  248 source games. Use the existing RQ3 preparation audit.

If the exact cached test data have not been prepared, run
`uv run --frozen python -m scripts.prepare_rq3 --offline` with the original
complete NBA cache; do not extend the cutoff or retune. Use the team's
actual local paths in the command below:

```sh
uv run --frozen python -m scripts.freeze_report_figures --verified \
  --train-csv artifacts/blueprint_v1/rq3_inputs/official_train_2021_2025.csv \
  --validation-csv data/clean/validation_2025_2026.csv \
  --test-dir data/clean/rq3_through_2026-11-22 \
  --output-dir artifacts/ieee_verified
```

The command checks exact train and validation SHA-256, calls the existing
official RQ3 evaluator (Ridge F1, alpha 100, SVD, training-only scaling/fit),
requires the unrounded validation metrics to reproduce, then verifies the
holdout coverage, rounded metrics, bootstrap differences/intervals, ten
largest outliers, minutes-stratified results, and independently audited
scoring aggregates. Only after those checks does it export the locked
`fig5_coefficients.pdf`, its CSV, other IEEE figures, and a manifest.
A wrong or missing official input causes an explicit failure. No output
directory containing a purported locked figure is created on failure.
The existing `scripts.evaluate_results` CLI now also checks the official
train/validation SHA-256 and the RQ3 manifest and predictions before plotting,
and no longer truncates large scores in its legacy Figure 6.

**Merge gate:** copy the verified figure and coefficient CSV into the final
manuscript assets and update the manuscript's interpretation using the verified
values (do not assume the archived coefficients equal them). If the exact
files remain unavailable, omit Figure 5 or retain only the visibly provisional
version with the following caption:

> Exploratory standardized Ridge F1 coefficients from the archived Phase 4
> training cache. The cache contains one more row than the locked training
> split; the values are not independently verified as the locked fit's weights.

Keep the locked RQ3 model metrics and the prespecified holdout comparison
unchanged. No claims of full-season or betting profitability are supported.

## Local verification performed for this handoff

- Recomputed the six season-log aggregates from the recorded original JSONs;
  the aggregate CSVs matched to numerical precision, all source hashes matched.
- All eight new report-figure regression tests and four existing feature-leakage
  tests passed in the available local Python environment; original PNG Git hashes matched. Figures 1, 2, 3, 4,
  and 6 in this directory are the actual prior report files.
- The full verified-model mode is **not yet executed**: the exact official
  data package is unavailable in the Git checkout, its releases/actions,
  the other visible branches, and the available project files.
  The local environment has no NBA API/XGBoost/notebook dependencies;
  the locked team environment is required for the complete repository suite
  and real-model run. Full suite discovery also finds the pre-existing
  `tests/test_training.py` import of absent `scripts.train_model`; resolve that
  legacy test separately before claiming a clean full suite. These are explicit
  limitations, not successful checks.
