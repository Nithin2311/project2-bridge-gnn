# Reproduction record: fresh-clone re-run of 2026-11-19/20

Reference: the artifacts committed on `main` before this run (grid of 2026-11-09, baselines re-run 2026-11-13; reference
`params_json` predates the `index_from`/`index_to`/`test_index_from` flags). Re-run: a fresh `git clone` of
`https://github.com/Nithin2311/project2-bridge-gnn.git` into a sibling folder, `uv sync --extra dev --extra gnn`,
`uv run pytest -q` (175 passed), `./scripts/run_all.sh --check`, then `./scripts/run_all.sh` under `caffeinate`.

| | |
|---|---|
| Grid commit | `e98d56e01d4ef1873bf0d25d321959929e6a8937` (steps 00-09, 08, 08b, collect, macros) |
| B2 commit | `acb747b` pulled into the same clone afterwards; `07_experiments.py --ids B2`, then `run_all.sh --from 08` |
| Machine | Apple M4, 24 GB, macOS 26.6.2, CPU only |
| Environment | python 3.13.9, torch 2.15.0, torch_geometric 2.8.1, polars 2.1.0, scikit-learn 1.9.1, numpy 2.5.4, duckdb 1.5.6; uv 0.11.31; `uv.lock` sha256 27bb2476... |
| Project 1 input | `../project1-bridge-dx` at `b851488`, `outputs/` of 2026-10-23 (frozen) |
| Start / end | 2026-11-19T20:12:53Z / 2026-11-20T04:06:49Z (7 h 54 min); B2 pass 04:08-04:37Z |

## Step timings (`outputs/logs/run_all.log`)

| Label | Step | Elapsed | Exit |
|---|---|---|---|
| 00 | input check | 105 s | 0 |
| 01 | rows and row codes | 117 s | 0 |
| 02 | node features, tabular features, graph artifacts | 2 s | 0 |
| 03 | directed, BH and null layers | 10 s | 0 |
| 04 | motif census | 471 s | 0 |
| 05 | tabular baselines, 31 jobs (incl. metastatic and C1) | 1,891 s | 0 |
| 06 | main GNN comparison, 12 jobs (incl. metastatic) | 1,464 s | 0 |
| 07 | experiment grid, 87 jobs | 20,883 s | 0 |
| 09 | pre-2020 rebuild and B5 / backtest runs | 2,121 s | 0 |
| 08 | evaluation (bootstraps, strata, paired deltas, figures) | 1,372 s | 0 |
| 08b, collect, macros | fragments, artifact copy, macros | < 2 s | 0 |
| B2 | 3 jobs + `--from 08` | 7 min + 22 min | 0 |

## Comparison (`scripts/compare_runs.py`, tolerance 0.02 for torch rows)

Per-row check of the result tables (joined on run, target, seed):

| Table | Rows in both trees | Rows with identical AUROC and AUPRC | Rows that differ |
|---|---|---|---|
| `results/baselines.csv` | 135 | 105 | 30: `C1-25-hgb`, `C1-50-hgb` (all seeds) |
| `results/gnn.csv` | 540 | 510 | 30: `C1-25`, `C1-50` (all seeds) |

Every GNN row outside C1 reproduced **bit-for-bit** (max |delta AUROC| = 0 over 510 rows; the 0.02 tolerance was never
needed): torch on this CPU is deterministic given the seeds. Every tabular row outside C1 reproduced exactly. In the
evaluation tables (`runs`, `runs_agg`, `strata`, `paired`) no numeric column differs on any matched row outside C1.

**Expected differences, by design**

1. **C1 rows** (`C1-25`, `C1-50`, `C1-25-hgb`, `C1-50-hgb`). The reference GNN subsample lists were written by a shell loop on
   2026-11-09 before the step 07 driver existed; the reference boosting rows were re-run on 2026-11-13 on those same lists.
   The driver draws its own lists from the same seeds, and both families now train on identical lists
   (`tests/test_driver.py::test_write_subsamples_identical_across_families`), but those lists differ from the Nov 9
   ones, so every C1 row changes (max |delta AUROC| 0.12 on 25 % cohorts). The report's C1 numbers are the re-run's.
2. **New rows.** The secondary target `cancer_metastatic` (3 GNNs + 4 baselines, `targets: all`) and the B2 bipartite
   variant exist only in the re-run, so the row counts of every results and evaluation table grew; `compare_runs`
   reports these as "rows differ".
3. **Paired table.** The reference bootstrapped every run against both baselines (1,320 rows); the re-run pairs only
   the configured runs plus the explicit ablation pairings (225 rows, plus B2). The 120 pairs present in both agree.
4. **`params_json`.** Reference GNN rows lack the later-added null flags and record the cross-check feature directory
   (`features_xcheck`, bit-identical to step 02's matrix) instead of `outputs/features`; `compare_runs` ignores path
   keys and null-valued keys, so the only remaining `params_json` differences are the C1 rows' selected epochs.
5. **Removed file.** `layers/edges_directed_dayone.csv` (a stale duplicate) was removed from the reference before the run.

### Full comparison (nothing excluded)

| file | column | status | max abs diff | rows old | rows new | note |
|---|---|---|---|---|---|---|
| eval/tables/paired.csv | * | exceeds |  | 1320 | 270 | rows differ: 1320 old, 270 new, 120 matched on ['run_id', 'baseline', 'target', 'seed'] |
| eval/tables/reliability.csv | * | exceeds |  | 1350 | 1450 | rows differ: row counts (positional) |
| eval/tables/runs.csv | * | exceeds |  | 675 | 725 | rows differ: 675 old, 725 new, 672 matched on ['run_id', 'target', 'model', 'threshold_source', 'degenerate_threshold', 'seed'] |
| eval/tables/runs.csv | auroc | exceeds | 0.1163 | 675 | 725 |  |
| eval/tables/runs.csv | auprc | exceeds | 0.07556 | 675 | 725 |  |
| eval/tables/runs.csv | brier | exceeds | 0.03195 | 675 | 725 |  |
| eval/tables/runs.csv | slope | exceeds | 6.927 | 675 | 725 |  |
| eval/tables/runs.csv | intercept_joint | exceeds | 15.72 | 675 | 725 |  |
| eval/tables/runs.csv | citl | exceeds | 4.946 | 675 | 725 |  |
| eval/tables/runs.csv | tp | exceeds | 75 | 675 | 725 |  |
| eval/tables/runs.csv | fp | exceeds | 1354 | 675 | 725 |  |
| eval/tables/runs.csv | fn | exceeds | 75 | 675 | 725 |  |
| eval/tables/runs.csv | tn | exceeds | 1354 | 675 | 725 |  |
| eval/tables/runs.csv | precision | exceeds | 0.1291 | 675 | 725 |  |
| eval/tables/runs.csv | recall | exceeds | 0.8242 | 675 | 725 |  |
| eval/tables/runs.csv | f1 | exceeds | 0.07997 | 675 | 725 |  |
| eval/tables/runs.csv | threshold | exceeds | 0.1052 | 675 | 725 |  |
| eval/tables/runs.csv | pred_pos_rate | exceeds | 0.8156 | 675 | 725 |  |
| eval/tables/runs.csv | auroc_lo | exceeds | 0.09272 | 675 | 725 |  |
| eval/tables/runs.csv | auroc_hi | exceeds | 0.08921 | 675 | 725 |  |
| eval/tables/runs.csv | auprc_lo | exceeds | 0.01918 | 675 | 725 |  |
| eval/tables/runs.csv | auprc_hi | exceeds | 0.06169 | 675 | 725 |  |
| eval/tables/runs_agg.csv | * | exceeds |  | 135 | 145 | rows differ: 135 old, 145 new, 134 matched on ['run_id', 'target', 'model', 'any_degenerate_threshold', 'n_seeds', 'ci_seed'] |
| eval/tables/runs_agg.csv | auroc_mean | exceeds | 0.05017 | 135 | 145 |  |
| eval/tables/runs_agg.csv | auroc_sd | exceeds | 0.03515 | 135 | 145 |  |
| eval/tables/runs_agg.csv | auprc_mean | exceeds | 0.02872 | 135 | 145 |  |
| eval/tables/runs_agg.csv | auprc_sd | exceeds | 0.01294 | 135 | 145 |  |
| eval/tables/runs_agg.csv | brier_mean | exceeds | 0.00876 | 135 | 145 |  |
| eval/tables/runs_agg.csv | brier_sd | exceeds | 0.00993 | 135 | 145 |  |
| eval/tables/runs_agg.csv | slope_mean | exceeds | 1.299 | 135 | 145 |  |
| eval/tables/runs_agg.csv | citl_mean | exceeds | 1.256 | 135 | 145 |  |
| eval/tables/runs_agg.csv | f1_mean | exceeds | 0.03523 | 135 | 145 |  |
| eval/tables/runs_agg.csv | f1_sd | exceeds | 0.02265 | 135 | 145 |  |
| eval/tables/runs_agg.csv | auroc_seed | exceeds | 0.09051 | 135 | 145 |  |
| eval/tables/runs_agg.csv | auprc_seed | exceeds | 0.0339 | 135 | 145 |  |
| eval/tables/runs_agg.csv | auroc_lo | exceeds | 0.09272 | 135 | 145 |  |
| eval/tables/runs_agg.csv | auroc_hi | exceeds | 0.08921 | 135 | 145 |  |
| eval/tables/runs_agg.csv | auprc_lo | exceeds | 0.01918 | 135 | 145 |  |
| eval/tables/runs_agg.csv | auprc_hi | exceeds | 0.06169 | 135 | 145 |  |
| eval/tables/runs_agg_rounded.csv | * | exceeds |  | 135 | 145 | rows differ: 135 old, 145 new, 134 matched on ['run_id', 'target', 'model', 'any_degenerate_threshold', 'n_seeds', 'ci_seed'] |
| eval/tables/runs_agg_rounded.csv | auroc_mean | exceeds | 0.05 | 135 | 145 |  |
| eval/tables/runs_agg_rounded.csv | auroc_sd | exceeds | 0.035 | 135 | 145 |  |
| eval/tables/runs_agg_rounded.csv | auprc_mean | exceeds | 0.028 | 135 | 145 |  |
| eval/tables/runs_agg_rounded.csv | auprc_sd | exceeds | 0.013 | 135 | 145 |  |
| eval/tables/runs_agg_rounded.csv | brier_mean | exceeds | 0.009 | 135 | 145 |  |
| eval/tables/runs_agg_rounded.csv | brier_sd | exceeds | 0.01 | 135 | 145 |  |
| eval/tables/runs_agg_rounded.csv | slope_mean | exceeds | 1.299 | 135 | 145 |  |
| eval/tables/runs_agg_rounded.csv | citl_mean | exceeds | 1.256 | 135 | 145 |  |
| eval/tables/runs_agg_rounded.csv | f1_mean | exceeds | 0.035 | 135 | 145 |  |
| eval/tables/runs_agg_rounded.csv | f1_sd | exceeds | 0.023 | 135 | 145 |  |
| eval/tables/runs_agg_rounded.csv | auroc_seed | exceeds | 0.091 | 135 | 145 |  |
| eval/tables/runs_agg_rounded.csv | auprc_seed | exceeds | 0.034 | 135 | 145 |  |
| eval/tables/runs_agg_rounded.csv | auroc_lo | exceeds | 0.092 | 135 | 145 |  |
| eval/tables/runs_agg_rounded.csv | auroc_hi | exceeds | 0.089 | 135 | 145 |  |
| eval/tables/runs_agg_rounded.csv | auprc_lo | exceeds | 0.019 | 135 | 145 |  |
| eval/tables/runs_agg_rounded.csv | auprc_hi | exceeds | 0.062 | 135 | 145 |  |
| eval/tables/strata.csv | * | exceeds |  | 1543 | 1662 | rows differ: 1543 old, 1662 new, 1543 matched on ['stratum', 'level', 'run_id', 'target', 'seed'] |
| eval/tables/strata.csv | auroc | exceeds | 0.2189 | 1543 | 1662 |  |
| eval/tables/strata.csv | auprc | exceeds | 0.2646 | 1543 | 1662 |  |
| results/baselines.csv | * | exceeds |  | 135 | 155 | rows differ: 135 old, 155 new, 135 matched on ['run_id', 'family', 'model', 'target', 'layer', 'features', 'seed'] |
| results/baselines.csv | params_json | exceeds | 28 | 135 | 155 | 28 cells differ |
| results/baselines.csv | dev_oof_auprc | exceeds | 0.1505 | 135 | 155 |  |
| results/baselines.csv | test_auroc | exceeds | 0.1163 | 135 | 155 |  |
| results/baselines.csv | test_auprc | exceeds | 0.07021 | 135 | 155 |  |
| results/baselines.csv | test_brier | exceeds | 0.03195 | 135 | 155 |  |
| results/gnn.csv | * | exceeds |  | 540 | 570 | rows differ: 540 old, 570 new, 540 matched on ['run_id', 'family', 'model', 'target', 'layer', 'features', 'seed'] |
| results/gnn.csv | params_json | exceeds | 29 | 540 | 570 | 29 cells differ |
| results/gnn.csv | dev_oof_auprc | exceeds | 0.1959 | 540 | 570 |  |
| results/gnn.csv | test_auroc | exceeds | 0.08989 | 540 | 570 |  |
| results/gnn.csv | test_auprc | exceeds | 0.07556 | 540 | 570 |  |
| results/gnn.csv | test_brier | exceeds | 0.03 | 540 | 570 |  |

### Comparison with `--exclude-runs C1- B2`

| file | column | status | max abs diff | rows old | rows new | note |
|---|---|---|---|---|---|---|
| eval/tables/paired.csv | * | exceeds |  | 1200 | 225 | rows differ: 1200 old, 225 new, 120 matched on ['run_id', 'baseline', 'target', 'seed'] |
| eval/tables/reliability.csv | * | exceeds |  | 1230 | 1300 | rows differ: row counts (positional) |
| eval/tables/runs.csv | * | exceeds |  | 615 | 650 | rows differ: 615 old, 650 new, 615 matched on ['run_id', 'target', 'model', 'threshold_source', 'degenerate_threshold', 'seed'] |
| eval/tables/runs_agg.csv | * | exceeds |  | 123 | 130 | rows differ: 123 old, 130 new, 123 matched on ['run_id', 'target', 'model', 'any_degenerate_threshold', 'n_seeds', 'ci_seed'] |
| eval/tables/runs_agg_rounded.csv | * | exceeds |  | 123 | 130 | rows differ: 123 old, 130 new, 123 matched on ['run_id', 'target', 'model', 'any_degenerate_threshold', 'n_seeds', 'ci_seed'] |
| eval/tables/strata.csv | * | exceeds |  | 1403 | 1487 | rows differ: 1403 old, 1487 new, 1403 matched on ['stratum', 'level', 'run_id', 'target', 'seed'] |
| results/baselines.csv | * | exceeds |  | 105 | 125 | rows differ: 105 old, 125 new, 105 matched on ['run_id', 'family', 'model', 'target', 'layer', 'features', 'seed'] |
| results/gnn.csv | * | exceeds |  | 510 | 525 | rows differ: 510 old, 525 new, 510 matched on ['run_id', 'family', 'model', 'target', 'layer', 'features', 'seed'] |

All eight remaining rows are row-count differences from the new metastatic and pairing rows; every matched cell is exact.

## What the submitted artifacts are

`outputs/artifacts/` on `main` is the re-run tree (grid at `e98d56e`, B2 at `acb747b`), copied with
`collect_artifacts.py`; `features_xcheck/` is the one-off cross-check kept from 2026-11-13 and is not produced by
`run_all.sh`. The report's fragments and `macros.tex` were regenerated from this tree.


## Second pass (2026-11-20, after the review panel): controls and seed-pooled evaluation

In the same clone, `git fetch` and checkout of the panel-fix branch at `67de427` (the control runs), then `07_experiments.py --ids B-cov_lr D1-empty`
(covariates-only logistic regression on all targets; edgeless GraphSAGE on the primary targets), `10_cohort_tables.py`
and `run_all.sh --from 08` (evaluation with seed-pooled paired rows and the sex-gap bootstrap, fragments, collect,
macros), the latter at `632247d` after a further pull. Step 08 took 24 min on this pass (37 min on the pass that also carried the sex-gap bootstrap). Step 10 (cohort tables, new) was run; nothing upstream of step 08 among the modelling steps was re-run, so every previously reported row is unchanged;
the comparison against the first-pass tree, excluding the runs that only exist in the second pass and the C1 rows:

| file | column | status | max abs diff | rows old | rows new | note |
|---|---|---|---|---|---|---|
| eval/tables/paired.csv | * | exceeds |  | 225 | 516 | rows differ: 225 old, 516 new, 225 matched on ['run_id', 'baseline', 'target', 'seed'] |
| eval/tables/sex_gap.csv | * | missing_file |  |  |  | absent in old |

The remaining rows are the added runs (new rows in the results and evaluation tables) and the paired table, which
now carries one seed-pooled row (`seed = -1`) per pairing and pairs against five references instead of two.

### Third pass (2026-11-20): seed-mean paired bootstrap

The code review of the fix branch found that the first pooled row averaged probabilities over seeds, which scores a
five-seed ensemble and favours stochastic models over deterministic baselines by about 0.01 AUROC. The pooled row now
holds the seed-mean paired bootstrap (`metrics.paired_delta_seeds`): on each shared patient resample, the mean over
seeds of AUROC(A) minus the mean over the reference's seeds of AUROC(B); its point estimate equals the mean per-seed
difference. `run_all.sh --from 08` was re-run in the clone at `7cb36a5` (step 08: 23 min). Nothing upstream changed.
Per-seed rows are identical to the second pass; only the `seed = -1` rows changed.


### Fourth pass (2026-11-20): report figure and multiplicity

`scripts/08_figures.py` (new, label `08f`) drew `eval/figures/fig_main_<target>.pdf` in the clone at `2e6d57e`; it reads
predictions only. Benjamini-Hochberg q-values over the seed-mean pairings are computed by `scripts/report_macros.py`
and `scripts/08_report_baselines.py` from `paired.csv` (no re-run). Honest scope of the reproduction: the grid, baselines,
evaluation and figures of the main run come from one command at `e98d56e`; B2, the covariates-only and edgeless controls,
step 10 and the figures were added in the same clone at the later commits named above and were each run once. A reader
who runs `run_all.sh` at `main` today gets all of them in one command; that single-command run has not itself been
repeated.

### Fifth pass (2026-12-01): the post hoc family after the instructor's review

Design `docs/REVISION-DESIGN.md` (pre-registration in its Section 5), plan `docs/plans/plan8-revision.md`. Run in the same clone,
pulled to branch `nithin/revision-kim` (code at `9a8b670` for the runs and the 08 chain, `8a91c17` for the macros). Nothing
upstream of step 05 among the modelling steps was re-run; every previously reported row is unchanged.

| What | Commands in the clone | Runtime | Exit |
|---|---|---|---|
| Proximity features (new step) | `02b_proximity.py` | 34 s | 0 |
| Edgeless GAT / GCN | `07_experiments.py --ids D1-empty-gat D1-empty-gcn` (6 jobs) | about 40 min, concurrent with 02b and the baselines | 0 |
| Proximity logistic regressions | `07_experiments.py --ids B-cov_prox_lr B-bridge_prox_lr` (6 jobs) | about 10 min | 0 |
| Target-anchored GNNs | `07_experiments.py --ids B7-sage B7-gat B7-gcn` (9 jobs) | about 2 h 20 min, concurrent with 08s | 0 |
| Within-stratum paired deltas (new step) | `08_strata_paired.py` (first run) | 1,721 s under contention | 0 |
| Evaluation chain | `run_all.sh --from 08` (08: 3,145 s; 08f 3 s; 08b 1 s; 08s 1,475 s; collect; macros) | 1 h 17 min | 0 |
| Cohort tables | `10_cohort_tables.py` then `run_all.sh --from collect` (label_counts.csv had not been produced in this clone) | 2 s | 0 |

Comparison, `compare_runs.py` old = the pass-4 artifacts committed on `main` (`5d3ecc5`), new = this clone: 254 exact column
comparisons, 0 within tolerance, 8 row-count flags (the script exits 1 on them; no value differs), 1 file present only in the new tree (`eval/tables/paired_strata.csv`, new step).
The eight "rows differ" entries are row-count differences only: a key join on every shared table finds every old row and no
value difference (`results/gnn.csv` 585/585, `results/baselines.csv` 175/175, `eval/tables/paired.csv` 642/642,
`runs_agg.csv` 152/152, `strata.csv` 1,744/1,744, `sex_gap.csv` 34/34; `reliability.csv` is compared positionally and gained
rows for the new runs). New rows: 75 GNN result rows (D1-empty-gat, D1-empty-gcn, B7-sage, B7-gat, B7-gcn), 30 baseline
rows (B-cov_prox_lr, B-bridge_prox_lr), 288 paired rows (the pre-registered pairings, seed-mean and per-seed), 180
within-stratum rows. The generated report fragments of step 08b are byte-identical to pass 4 (the post hoc pairings are
excluded from the Benjamini-Hochberg family by `eval.post_hoc_runs`); `report/macros.tex` gains the post hoc keys, the
`\pairs` strata keys, the median test age and the development out-of-fold AUPRC per run.

Development-set record, written before any test column of the anchored runs was read (out-of-fold AUPRC on selection
seed 0, anchored against counterpart): cardiometabolic 0.270 vs 0.267 (GraphSAGE), 0.260 vs 0.245 (GAT), 0.257 vs 0.241
(GCN); hematology 0.148 vs 0.148, 0.155 vs 0.141, 0.158 vs 0.157; mental health 0.120 vs 0.117, 0.118 vs 0.111,
0.121 vs 0.115. Honest scope: the single-command `run_all.sh` at this commit has not been repeated; the new steps and the
08 chain were each run once in the clone as listed.

Proximity features (step 02b, re-run after the final review to write `proximity_summary.csv`; the step is deterministic and the
per-row files are unchanged in content): per target, rows / core members / share of rows with no seed code / mean PageRank mass on
the core on Layer U and on Layer D / mean adjacent share / mean hop distance:

- cardiometabolic: 1,681 / 53 / 0.017 / 0.1029 / 0.0089 / 0.517 / 1.147
- cancer_hematologic: 5,443 / 21 / 0.008 / 0.0331 / 0.0030 / 0.603 / 1.072
- mental_health: 4,430 / 10 / 0.009 / 0.0201 / 0.0013 / 0.653 / 1.077
- cancer_metastatic: 8,963 / 10 / 0.006 / 0.0072 / 0.0000 / 0.133 / 1.299

Definition note (final review): each PageRank score is the mean over the row's seed codes of that code's single-seed PageRank mass on
the core. On Layer U this equals personalising uniformly on the seed set; on Layer D (379 of 496 nodes dangling) it does not, and
the mean-of-single-seed quantity is what was computed and reported. A future full re-run would add the flags `anchor: none` and
`n_anchors: 0` to every existing GNN run's `params_json` (flags only; no number changes).

### Sixth pass (2026-12-01, after the third review panel)

One new pairing, `B6c` (the frozen 1-hop context-expansion run) against `G-sage`, added to `eval.paired_runs` and `eval.post_hoc_runs`
at the panel's request; no model retrained. In the clone (code `7b91bcd` for step 08, `c8d89bb` for figures and macros):
`08_evaluate.py` (about 2 h 20 min under contention), `08_figures.py`, `08_report_baselines.py`, then `run_all.sh --from collect`.
`compare_runs.py` against the pass-5 artifacts: 271 exact column comparisons, 0 within tolerance, 0 exceeding; the only row
additions are the three seed-mean and fifteen per-seed `B6c` vs `G-sage` rows in `paired.csv` (seed-mean: cardiometabolic
+0.036 [-0.019, +0.085], hematology -0.021 [-0.057, +0.017], mental health +0.042 [-0.026, +0.118]). Also in this pass: the curated
figures redrawn at two-column size (`eval/figures.py`, no number changes) and thousands separators in every integer macro.
