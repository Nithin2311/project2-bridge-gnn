# project2-bridge-gnn

CAI 5155 Network Analysis & ML with Graphs, Fall 2026. Project 2 (due **Fri Dec 4**): do bridge diagnoses and
graph structure predict a patient's entry into a disease community within 12 months? GCN / GraphSAGE / GAT on
patient subgraphs of the Project 1 comorbidity network, against tuned non-graph baselines, with the rubric's
five experiment families.

Team: Nithin Palyam, Dylan Girrens.

**Code only.** No EHRShot data, caches, predictions with patient ids, or checkpoints are ever committed.
`.gitignore` enforces it; keep it that way. The only CSVs allowed in git are the aggregate, category-level
artifacts under `outputs/artifacts/`.

## Read first

1. `docs/DESIGN.md` — the design (what, why, every decision).
2. `docs/DATA-CONTRACT.md` — the files that cross between steps and people; schemas are law.
3. `docs/INTERFACES.md` — the CLI contracts for steps 05 and 06 and the experiment grid.
4. Plans: `docs/plans/plan1-foundation.md` (Nithin) and
   `docs/plans/planD-dylan-features-baselines-driver.md` (Dylan).

## Layout

```
config/p2.yaml            every parameter with its reason
config/experiments.yaml   the experiment grid (IDs from the design, section 8)
src/bridgegnn/            library: config, contract, synth (fixtures), inputs, rows, extract, features, tabular, driver, ...
scripts/NN_*.py           pipeline steps in order; each writes to outputs/
tests/                    unit tests on synthetic data (no EHRShot needed)
outputs/                  gitignored except .gitkeep and artifacts/
docs/                     design, plans, contracts
```

## Setup

```bash
uv sync --extra dev --extra gnn                       # dev = pytest, ruff; gnn = torch + PyTorch Geometric (step 06)
export EHRSHOT_DATA="/path/to/FinalProject/data"      # the 13 CSVs; default ../FinalProject/data
uv run pytest -q                                      # synthetic tests, no data needed
uv run python scripts/00_check_inputs.py              # verifies Project 1 outputs and the DuckDB cache
```

Project 1 (`../project1-bridge-dx`) is a path dependency: its category map, label rules, range helper and null
models are imported (duckdb is pinned below 2.0 for that), and its `outputs/` folder is read as input. It is frozen;
nothing here writes to it. DuckDB runs in memory with views over the CSVs; no cache file is kept.

## Pipeline

| Step | Script | Owner |
|---|---|---|
| 00 | `00_check_inputs.py` — P1 outputs present, DuckDB tables, class balance | N (done) |
| 01 | `01_rows.py` — label rows + per-row code sets with windows and target masks; ~4 min | N (done) |
| 02 | `02_features.py` — node feature matrix, bags, pooled features, artifacts | D (done) |
| 03 | `03_directed_layer.py` — directed precedence edges (+ gap / day-one sensitivities), U-bh edges, 5 rewired + 1 shuffled null graphs; ~10 s | N (done) |
| 04 | `04_motifs.py` — triad census vs 100 directed rewirings, bridge middle shares, A -> bridge -> core chains; ~3 min | N (done) |
| 05 | `05_baselines.py` — non-graph baselines, GroupKFold, refit, test once | D (done) |
| 06 | `06_gnn.py` — GCN / SAGE / GAT on patient subgraphs; GroupKFold selection, refit, test once; all experiment flags; 25-135 s per (arch, target) on the M4 | N (done) |
| 07 | `07_experiments.py` — drives the experiment grid | D (done) |
| 08 | `08_evaluate.py` — patient-bootstrap CIs, calibration, F1 at the dev threshold, strata, paired deltas, ROC/PR/curve figures, LaTeX tables | N (done) |
| 09 | `09_pre2020_graph.py` — pre-2020 rebuild (P1 rules) and the B5 / backtest runs via step 06 | N (done) |
| all | `run_all.sh` — the labels above in order, logged, resumable; `collect_artifacts.py`, `compare_runs.py` | N (done) |

## Reproduce from scratch

Everything in `outputs/artifacts/` is produced by one command (`scripts/run_all.sh`); the committed tree was built by that command at `e98d56e` plus later additions run in the same clone (see `outputs/artifacts/REPRODUCTION.md` for the pass-by-pass record).

Prerequisites:

- **EHRShot** (Stanford; access under its data-use agreement, non-commercial, no re-identification, no redistribution):
  the 13 CSVs in one folder, pointed to by `EHRSHOT_DATA` (default `../FinalProject/data`).
- **Project 1** at `../project1-bridge-dx` (https://github.com/Nithin2311/project1-bridge-dx, private; ask the authors), commit `b851488`, with its `outputs/` produced by that repo's pipeline
  (`uv run python run_all.py`, run of 2026-10-23). This repo imports it as a path dependency and reads, read-only:
  `graph_main.graphml`, `patient_split.csv`, `patient_category.parquet`, `target_definitions.csv`, `bridges.csv`,
  `nodes.csv`, `graph_nodes.csv`, `p2/node_features.csv`, `p2/p2_labels.parquet`, `p2/graph_backbone_topk.graphml`
  and the Fisher pair table. Several of these are patient-level and are never committed anywhere.
- `uv` (0.11 or later) and a C toolchain for the pinned wheels; about 10 GB of disk for outputs.

`run_all.sh` fills `outputs/artifacts/` in place (the `collect` label empties and rewrites the collected subfolders), so
copy the committed reference tree out first if you want to compare against it afterwards.

```bash
git clone https://github.com/Nithin2311/project2-bridge-gnn.git && cd project2-bridge-gnn
uv sync --extra dev --extra gnn
export EHRSHOT_DATA="/path/to/FinalProject/data"
cp -r outputs/artifacts ../reference-artifacts   # keep the committed tree for the comparison below
./scripts/run_all.sh --check            # tests, dry run of the grid, input check (~2 min)
./scripts/run_all.sh                    # ~8 h on an M4 (measured 7 h 54 min): grid 5.8 h, baselines 32 min, evaluation 23 min
uv run python scripts/compare_runs.py ../reference-artifacts outputs/artifacts --exclude-runs C1- --md REPRODUCTION.md
```

`run_all.sh` runs the labels `00 01 02 03 02b 04 10 05 06 07 09 08 08f 08b 08s collect macros` in order (05 = all tabular baselines through
the step 07 driver, 06 = the main GNN comparison, 07 = the remaining grid, 08b = the report fragments), appends
timestamped START/END lines per label to `outputs/logs/run_all.log`, stops at the first failure and resumes with
`--from <label>`. Measured runtimes on an M4 (CPU, fresh clone of 2026-11-19): 00 105 s, 01 117 s, 02 2 s, 03 10 s,
04 8 min, 10 < 1 min, 05 32 min, 06 24 min, 07 5 h 48 min, 09 35 min, 08 23 min, 08b/collect/macros seconds.

`collect_artifacts.py` copies the aggregate set (`bridgegnn.artifacts.PATTERNS`: results, evaluation tables and
figures, layers, motifs, pre-2020 summary, node feature matrices) into `outputs/artifacts/`; it refuses parquet and
patient-list files, so nothing patient-level can land there. `compare_runs.py` then checks the new tree against a
reference tree table by table: `exact` means identical; `within_tol` is allowed only for torch-dependent numbers
(GNN rows of `results/gnn.csv` and the step 08 tables) up to 0.02; everything else, including the selected
hyperparameters in `params_json`, must match exactly. The fresh-clone comparison that produced the committed
artifacts is recorded in `outputs/artifacts/REPRODUCTION.md`.

### Only the tabular comparison

```bash
uv run python scripts/02_features.py
uv run python scripts/07_experiments.py --only-baselines
uv run python scripts/08_evaluate.py
```

If the Project 1 handoff and step 01 files are stored separately, pass their directories to step 02 using
`--p1-outputs` and `--rows-dir`. Put `rows.parquet` under the configured Project 2 output directory for step 07
patient subsampling and step 08 evaluation. Step 02 and step 05 also accept `--synthetic` for a local smoke run.
The driver accepts `--dry-run` to list resolved commands and `--ids` to rerun selected experiments.

The main model comparison uses the three primary targets; the main GNNs and four baselines also run on the
underpowered secondary target (`targets: all` in the grid). The report fragments in `report/` describe the
non-graph comparison and its reproducible inputs.

## Branches

`main` is protected by convention: work on `nithin/<step>` or `dylan/<step>`, open a PR, the other reviews.
Cross-check branches (`nithin/xcheck-02`, ...) reimplement the other person's step and are compared, not merged.

## Deliverables map (Project 2 rubric, section 10)

- **Data artifacts** (`outputs/artifacts/`, committed): node list `nodes.csv` (496 categories with prevalence and degree) and
  `node_index.csv`; edge lists `graph_edges.csv` (Layer U), `layers/edges_directed*.csv` (Layer D variants) and
  `layers/edges_bh.csv`; the node feature matrix `node_x.npy` with its column manifest `feature_groups.json`; graph
  construction thresholds `construction_thresholds.json`; layer and null-graph statistics under `layers/`; the pre-2020
  rebuild summary under `pre2020/`; motif tables under `motifs/`; cohort tables under `cohort/`; `proximity_summary.csv`.
  Row-level feature matrices and predictions carry patient ids and are never committed; `run_all.sh` regenerates them.
- **Code**: `scripts/` (steps 00-10, the driver, evaluation, figures, reproduction tools) and `src/bridgegnn/`; dependencies
  in `pyproject.toml` and `uv.lock`; preprocessing and graph construction in steps 01-04 and 09; this README and
  `docs/` (design, data contract, interfaces, plans).
- **Training logs and hyperparameter records**: every result row in `outputs/artifacts/results/{gnn,baselines}.csv`
  carries its full configuration and selected hyperparameters in `params_json`; per-(run, target, seed) selection and
  refit curves, grid scores and best parameters are written to `outputs/logs/06_*.json` and the baseline grid searches to
  `outputs/logs/05_*.log` (no patient ids). The logs are not committed (14 MB, regenerated by `run_all.sh`); the logs of
  the run behind the committed artifacts ship with the course submission as `project2-bridge-gnn_training_logs.zip`.
  Selected configurations are also tabulated in the report supplement.
- **Checkpoints**: optional in the rubric and not saved; every model refits in seconds to minutes from the logged
  configuration (`06_gnn.py --run-id <id> --target <t>`), and the test predictions are reproduced bit-for-bit
  (`outputs/artifacts/REPRODUCTION.md`).
- **Report**: separate repository `project2-bridge-gnn-report` (main PDF and supplement; every number is a macro
  generated from `outputs/artifacts/` by `scripts/report_macros.py`).
