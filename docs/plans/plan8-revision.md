# Plan 8: Revision after instructor feedback (2026-12-01)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the pre-registered post hoc family (proximity features, edgeless GAT/GCN, within-stratum paired deltas, target-anchored GNN) and the three wording revisions, without touching any frozen run, and refresh the submission package by Dec 3.

**Architecture:** New code is additive: a `proximity` module and step `02b` write a per-row proximity table that step 05 joins for two new logistic models; a `strata` module and step `08s` compute within-stratum seed-mean paired deltas from existing predictions; step 06 gains `--anchor core`, which appends the target core's nodes to every patient subgraph and pools them separately. Post hoc pairings are excluded from the frozen Benjamini-Hochberg family through `eval.post_hoc_runs`. Code is committed in the working repo and run in the sibling clone `../project2-bridge-gnn-rerun`, the only tree with the pass-2 predictions.

**Tech Stack:** Python 3.12, uv, polars, networkx, scikit-learn, torch 2.15 + PyG 2.8.1 (CPU), pytest; LaTeX (pdflatex + bibtex) in the report repo.

**Spec:** `docs/REVISION-DESIGN.md` (read it first; Section 5 is the pre-registration and binds every task).

## Global Constraints

- Frozen results never change: no existing run id, prediction file, results row, or `paired.csv` row may differ after this plan (`compare_runs.py` old = pass-2 artifacts must show zero diffs on existing rows).
- Selection on the development set only: five-fold GroupKFold, selection seed 0, dev out-of-fold AUPRC; test touched once per listed run; every listed run's test result is reported.
- Every parameter in `config/p2.yaml` or `config/experiments.yaml`, never in code. Every table through `contract.write/read`. No patient-level file (parquet, txt) committed or collected; `artifacts.FORBIDDEN_SUFFIXES` enforces it.
- The `is_anchor` flag and the extra pooling exist only when `--anchor core` is on; `in_dim` of every existing run is unchanged.
- Post hoc runs (`eval.post_hoc_runs`) are excluded from the Benjamini-Hochberg family; `\nPairings` and every frozen `q_bh` stay identical.
- Report: `main.pdf` at most eight pages; `make check` green (page count 6 to 8, no undefined references, no three-decimal literals in `sections/*.tex`).
- Docs in this repo carry no tooling markers (shared with Dylan). Commit messages follow the repo's `area: what` style.
- Execution tree for every run: `../project2-bridge-gnn-rerun`, after `git pull "<working repo path>" main` there. Never run modelling steps in the working repo.
- Test suite baseline: 202 passed (`uv run --no-sync pytest -q`). Every task leaves it green.

## Review Focus

1. A row with no seed code (empty masked subgraph) must get zero PageRank mass, zero adjacent share and the distance cap, and must still be present in the proximity table. Pinned in Task 2 (`test_row_features_empty_row`).
2. A proximity table missing any row of a split must fail loudly in step 05, never silently produce NaN features. Pinned in Task 3 (`test_attach_raises_on_missing_row`).
3. Turning anchors on must not change `in_dim`, flags or examples of any run that does not use them. Pinned in Task 6 (`test_flags_unchanged_without_anchors`, dry-run comparison step).
4. A stratum with fewer than `eval.min_stratum_pos` positives must yield null deltas with its n and pos, not a number or a crash. Pinned in Task 5 (`test_paired_by_stratum_small_stratum_is_null`).
5. Adding post hoc pairings must leave `\nPairings`, `\nPairingsBH` and every frozen `q_bh` macro unchanged. Pinned in Task 4 (`test_post_hoc_runs_excluded_from_bh`).

---

### Task 1: Edgeless GAT and GCN controls

**Files:**
- Modify: `config/experiments.yaml` (family D block)
- Modify: `config/p2.yaml` (`eval.paired_runs`, new `eval.post_hoc_runs`)
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: run ids `D1-empty-gat`, `D1-empty-gcn`; config key `eval.post_hoc_runs: list[str]` consumed by Tasks 4 and 5.

- [ ] **Step 1: Write the failing test**

```python
def test_post_hoc_runs_are_listed_experiments(cfg):
    ids = {e["id"] for e in yaml.safe_load(Path("config/experiments.yaml").read_text())["experiments"]}
    post_hoc = cfg["eval"]["post_hoc_runs"]
    assert {"D1-empty-gat", "D1-empty-gcn"} <= set(post_hoc) <= ids
    pairs = [tuple(p) for p in cfg["eval"]["paired_runs"]]
    assert ("D1-empty-gat", "G-gat") in pairs and ("D1-empty-gcn", "G-gcn") in pairs
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --no-sync pytest tests/test_config.py -q -k post_hoc`
Expected: FAIL with `KeyError: 'post_hoc_runs'`

- [ ] **Step 3: Add the two experiments and the config keys**

In `config/experiments.yaml` after `D1-empty`:
`{id: D1-empty-gat, family: D, base: gnn, targets: primary, overrides: {arch: gat, layer: N, null-graph: empty}, note: "edgeless control for GAT"}` and the same with `gcn`.
In `config/p2.yaml` under `eval:` add `[D1-empty-gat, G-gat]` and `[D1-empty-gcn, G-gcn]` to `paired_runs`, and a new key `post_hoc_runs: [D1-empty-gat, D1-empty-gcn]` with a comment that these pairings stay out of the Benjamini-Hochberg family (design Section 5). Later tasks append to this list.

- [ ] **Step 4: Run the test and the driver dry run**

Run: `uv run --no-sync pytest tests/test_config.py tests/test_driver.py -q && uv run --no-sync python scripts/07_experiments.py --dry-run --ids D1-empty-gat D1-empty-gcn`
Expected: tests pass; dry run lists six jobs with `--arch gat --layer N --null-graph empty` (and gcn).

- [ ] **Step 5: Commit**

```bash
git add config/experiments.yaml config/p2.yaml tests/test_config.py
git commit -m "grid: edgeless controls for GAT and GCN (post hoc family, excluded from the BH family)"
```

- [ ] **Step 6: Run in the clone**

```bash
cd ../project2-bridge-gnn-rerun && git pull "$OLDPWD" main && uv run python scripts/07_experiments.py --ids D1-empty-gat D1-empty-gcn
```
Expected: six runs, each about 15 s; `outputs/results/gnn.csv` gains 30 rows (2 ids x 3 targets x 5 seeds); no existing row changed (`git diff --stat` is empty for tracked files; results are untracked there).

---

### Task 2: Proximity features (module, contract, step 02b)

**Files:**
- Create: `src/bridgegnn/proximity.py`
- Create: `scripts/02b_proximity.py`
- Modify: `src/bridgegnn/contract.py` (`SCHEMAS["proximity"]`, `FEATURE_PREFIXES`)
- Modify: `config/p2.yaml` (new `proximity:` block)
- Modify: `scripts/run_all.sh` (label `02b` after `02`)
- Test: `tests/test_proximity.py`, `tests/test_run_all.py`

**Interfaces:**
- Produces:
  - `proximity.PROX_COLS = ["prox_ppr_u", "prox_ppr_d", "prox_adj_share", "prox_min_dist"]`
  - `proximity.ppr_matrix(g: nx.Graph | nx.DiGraph, order: list[str], damping: float, weight: str = "weight") -> np.ndarray` (n x n, row i = PageRank vector personalised on `order[i]`, columns in `order`; nodes of `order` absent from `g` give a zero row)
  - `proximity.core_mass(P: np.ndarray, seeds: list[int], core: list[int]) -> float` (mean over seeds of `P[s, core].sum()`; 0.0 for no seeds)
  - `proximity.adjacent_share(g: nx.Graph, seeds: list[str], core: set[str]) -> float`
  - `proximity.min_distance(g: nx.Graph, seeds: list[str], core: set[str], cap: int) -> int`
  - `proximity.row_features(rows_t: pl.DataFrame, row_codes: pl.DataFrame, target: str, g_u: nx.Graph, g_d: nx.DiGraph, core: list[str], cfg: dict) -> pl.DataFrame` with columns `person_id, index_date, target` + `PROX_COLS`, one row per row of `rows_t`, seeds = `in_main_graph & ~masked_{target} & in_lb1095` (the window column named by `cfg["proximity"]["lookback"]`)
  - `proximity.core_members(target_defs: pl.DataFrame, target: str) -> list[str]` (`in_core` rows)
  - Step 02b output: `outputs/features/proximity_{target}.parquet`, contract `proximity`.
- Consumes: `config.load()`, `contract.read(out / "rows.parquet", "rows")`, `row_codes.parquet`, `config.p1_outputs(cfg) / "graph_main.graphml"`, `config.p1_outputs(cfg) / "target_definitions.csv"`, `out / "layers" / "graph_directed.graphml"`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_proximity.py
import networkx as nx, numpy as np, polars as pl, pytest
from bridgegnn import contract, proximity

def path_graph():
    g = nx.path_graph(["a", "b", "c", "d"]); nx.set_edge_attributes(g, 1.0, "weight"); return g

def test_ppr_matrix_is_linear_in_personalisation():
    g = path_graph(); order = list(g)
    P = proximity.ppr_matrix(g, order, damping=0.85)
    direct = nx.pagerank(g, alpha=0.85, personalization={"a": 0.5, "c": 0.5}, weight="weight")
    expected = np.array([direct[n] for n in order])
    assert np.allclose(P[[0, 2]].mean(axis=0), expected, atol=1e-6)
    assert P.shape == (4, 4) and np.allclose(P.sum(axis=1), 1.0, atol=1e-6)

def test_ppr_matrix_zero_row_for_node_absent_from_graph():
    P = proximity.ppr_matrix(path_graph(), ["a", "zz"], damping=0.85)
    assert P[1].sum() == 0.0

def test_core_mass_adjacent_share_min_distance():
    g = path_graph(); core = {"d"}
    P = proximity.ppr_matrix(g, list(g), 0.85)
    assert proximity.core_mass(P, [0], [3]) == pytest.approx(P[0, 3])
    assert proximity.core_mass(P, [], [3]) == 0.0
    assert proximity.adjacent_share(g, ["a", "c"], core) == 0.5
    assert proximity.min_distance(g, ["a", "c"], core, cap=5) == 1
    assert proximity.min_distance(g, [], core, cap=5) == 5
    g.remove_edge("c", "d")
    assert proximity.min_distance(g, ["a"], core, cap=5) == 5

def test_row_features_shape_and_empty_row(built_prox):   # fixture: synth rows, row_codes, graphs, core for mental_health
    df = proximity.row_features(**built_prox)
    contract.validate(df, "proximity")
    assert df.height == built_prox["rows_t"].height and df.columns[3:] == proximity.PROX_COLS
    empty = df.join(built_prox["rows_t"].filter(pl.col("n_codes_lb1095") == 0).select("person_id", "index_date"), on=["person_id", "index_date"])
    assert empty.height > 0
    assert (empty["prox_ppr_u"] == 0).all() and (empty["prox_adj_share"] == 0).all() and (empty["prox_min_dist"] == 5).all()
    assert df["prox_min_dist"].max() <= 5 and (df["prox_ppr_u"] >= 0).all() and (df["prox_adj_share"] <= 1).all()

def test_core_codes_are_never_seeds(built_prox):
    # a row whose only in-window codes are core members has no seeds: zero mass, cap distance
    ...  # construct one such row_codes frame from the fixture and assert prox_ppr_u == 0 and prox_min_dist == 5

def test_contract_prefix_accepts_prox():
    assert "prox_" in contract.FEATURE_PREFIXES
```

The `built_prox` fixture builds rows and row_codes exactly as `tests/test_gnn_data.py::built` does, uses `synth.graph` as `g_u`, `synth.graph.to_directed()` as `g_d`, `proximity.core_members(synth.target_defs, "mental_health")` as `core`, and a `cfg` with `proximity: {damping: 0.85, dist_cap: 5, lookback: 1095}`. The synthetic rows include landmarks with zero in-window codes; if `n_codes_lb1095 == 0` never occurs for that target, pick the target among `TARGETS` that has one.

Also in `tests/test_run_all.py` extend the label assertion to include `02b` (and `08s` for Task 5) in order.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --no-sync pytest tests/test_proximity.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'bridgegnn.proximity'`

- [ ] **Step 3: Contract and config**

`contract.SCHEMAS["proximity"] = {"person_id": pl.Int64, "index_date": pl.Date, "target": pl.Utf8, "prox_ppr_u": pl.Float64, "prox_ppr_d": pl.Float64, "prox_adj_share": pl.Float64, "prox_min_dist": pl.Float64}`; append `"prox_"` to `FEATURE_PREFIXES`.
`config/p2.yaml` new block with reasons in comments: `proximity: {damping: 0.85, dist_cap: 5, lookback: 1095}` (0.85 = networkx default, restart 0.15; cap 5 exceeds the Layer U diameter seen from any seed; same window as the tabular features).

- [ ] **Step 4: Implement `src/bridgegnn/proximity.py`**

Signatures from the Interfaces block. `ppr_matrix` loops over `order`, calls `nx.pagerank(g, alpha=damping, personalization={node: 1.0}, weight=weight, tol=1e-10, max_iter=500)` for nodes in `g` and fills the row in `order` (networkx redistributes dangling mass by the personalisation vector by default, the behaviour the design wants on Layer D). `min_distance` uses `nx.multi_source_dijkstra_path_length`-free BFS: `nx.single_source_shortest_path_length(g, s, cutoff=cap)` per seed, min over seeds of min over core, `cap` when nothing reached. `row_features` groups the filtered row_codes per `(person_id, index_date)`, maps categories to `order` indices, and builds the four columns; `order` = sorted main-graph categories present in `row_codes`'s `category` universe (use `g_u.nodes` sorted). Return columns in the contract order and `contract.validate(df, "proximity")` before returning.

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run --no-sync pytest tests/test_proximity.py tests/test_contract.py -q`
Expected: PASS

- [ ] **Step 6: Write `scripts/02b_proximity.py` and the run_all label**

Argparse: `--outputs`, `--p1-outputs` (same semantics as `02_features.py`), `--targets` (default `cfg["task"]["primary_targets"] + secondary`). Loads graphs and `target_definitions.csv`, computes `row_features` per target on `rows.filter(target == t)`, writes `outputs/features/proximity_{t}.parquet` with `contract.write`, prints per target: rows, share with zero seeds, mean of each `prox_` column (aggregate only). `run_all.sh`: `LABELS=(00 01 02 02b 03 ...)` and `run_step 02b uv run python scripts/02b_proximity.py` after step 02's line; update the header comment's label list. Note Layer D comes from step 03, so place `02b` after `03` in both the label array and the run order (the label name stays `02b`).

- [ ] **Step 7: Run step 02b in the working repo on the synthetic smoke path or directly in the clone**

Run in the clone after pulling: `uv run python scripts/02b_proximity.py`
Expected: four parquet files under `outputs/features/`, row counts equal to `rows.parquet` per target (5,443 / 1,681 / 4,430 / 8,963 order of magnitude; check against `rows.parquet`), zero-seed share about equal to `share_empty` in `outputs/cohort/subgraph_sizes.csv`.

- [ ] **Step 8: Commit**

```bash
git add src/bridgegnn/proximity.py scripts/02b_proximity.py src/bridgegnn/contract.py config/p2.yaml scripts/run_all.sh tests/test_proximity.py tests/test_run_all.py
git commit -m "proximity: personalised PageRank, adjacency and distance to the target core per row (step 02b)"
```

---

### Task 3: Proximity logistic models in step 05

**Files:**
- Modify: `src/bridgegnn/tabular.py` (`GROUPS`, `LRS`, `PREFIX`)
- Modify: `src/bridgegnn/proximity.py` (add `attach`)
- Modify: `scripts/05_baselines.py` (join + manifest entry)
- Modify: `config/experiments.yaml`, `config/p2.yaml`
- Modify: `scripts/08_report_baselines.py` and `scripts/08_figures.py` label dicts (names only)
- Test: `tests/test_tabular.py`, `tests/test_proximity.py`

**Interfaces:**
- Produces: models `cov_prox_lr` = `("DEMO", "UTIL", "PROX")`, `bridge_prox_lr` = `("BRIDGE", "DEMO", "UTIL", "PROX")`, `PREFIX["PROX"] = "prox_"`, both in `LRS`; `proximity.attach(tables: dict[str, pl.DataFrame], prox: pl.DataFrame) -> dict[str, pl.DataFrame]` (left join on `person_id, index_date, target`; raises `contract.ContractError` naming the split and count if any `prox_` value is null after the join); run ids `B-cov_prox_lr`, `B-bridge_prox_lr`.
- Consumes: Task 2 outputs.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_tabular.py
def test_prox_models_select_prox_columns():
    cols = ["c_X99", "demo_age", "util_n_rows", "bridge_n_flag", "prox_ppr_u", "prox_min_dist"]
    assert tabular.feature_columns("cov_prox_lr", cols) == ["demo_age", "util_n_rows", "prox_ppr_u", "prox_min_dist"]
    assert tabular.feature_columns("bridge_prox_lr", cols) == ["demo_age", "util_n_rows", "bridge_n_flag", "prox_ppr_u", "prox_min_dist"]
    assert "cov_prox_lr" in tabular.LRS and tabular.grid("cov_prox_lr") == tabular.grid("cov_lr")

# tests/test_proximity.py
def test_attach_joins_and_raises_on_missing_row():
    tables = {"train": pl.DataFrame({"person_id": [1, 2], "index_date": [date(2018,1,1)]*2, "target": ["mental_health"]*2, "split": ["train"]*2, "positive": [False, True]})}
    prox = pl.DataFrame({"person_id": [1], "index_date": [date(2018,1,1)], "target": ["mental_health"], "prox_ppr_u": [0.1], "prox_ppr_d": [0.0], "prox_adj_share": [1.0], "prox_min_dist": [1.0]})
    with pytest.raises(contract.ContractError, match="train"):
        proximity.attach(tables, prox)
    full = pl.concat([prox, prox.with_columns(pl.lit(2, dtype=pl.Int64).alias("person_id"))])
    out = proximity.attach(tables, full)
    assert out["train"].columns[-4:] == proximity.PROX_COLS and out["train"].height == 2

def test_run_accepts_prox_manifest(cfg):
    # tabular.run with feature_groups containing "PROX": proximity.PROX_COLS on a tiny three-split table must not raise the manifest error
    ...
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --no-sync pytest tests/test_tabular.py tests/test_proximity.py -q -k "prox or attach"`
Expected: FAIL with `ValueError: unknown baseline 'cov_prox_lr'` / `AttributeError: attach`

- [ ] **Step 3: Implement**

`tabular.py`: add the two `GROUPS` entries (comment: post hoc, design Section 6.1), `PREFIX["PROX"]`, extend `LRS`. `proximity.attach` as specified. `05_baselines.py`: after `tables` and `groups` are loaded, `if "PROX" in tabular.GROUPS[args.model]: prox = contract.read(features / f"proximity_{args.target}.parquet", "proximity"); tables = proximity.attach(tables, prox); groups = {**groups, "PROX": proximity.PROX_COLS}`. `08_report_baselines.py` `BASELINES`-style dicts and `08_figures.py`/`08_evaluate.py` `LABELS`: add `"B-cov_prox_lr": "Covariates + proximity LR"`, `"B-bridge_prox_lr": "Bridge + proximity LR"` (labels only; the curated figure set is unchanged).

- [ ] **Step 4: Config**

`experiments.yaml` (new block `# ---- P: post hoc family (design docs/REVISION-DESIGN.md section 5) ----`):
`{id: B-cov_prox_lr, family: P, base: baseline, targets: primary, overrides: {model: cov_prox_lr}, note: "covariates + proximity to the target core"}` and `B-bridge_prox_lr` likewise.
`p2.yaml` `eval.paired_runs` += `[B-cov_prox_lr, B-cov_lr]`, `[B-bridge_prox_lr, B-bridge_lr]`, `[G-gcn, B-cov_prox_lr]`, `[G-sage, B-cov_prox_lr]`, `[G-gat, B-cov_prox_lr]` (run minus reference, the GNN first as everywhere else); `eval.post_hoc_runs` += both ids.

- [ ] **Step 5: Run tests and the driver dry run**

Run: `uv run --no-sync pytest -q && uv run --no-sync python scripts/07_experiments.py --dry-run --ids B-cov_prox_lr B-bridge_prox_lr`
Expected: all pass; six baseline jobs.

- [ ] **Step 6: Commit, pull into the clone, run**

```bash
git add -A src/bridgegnn/tabular.py src/bridgegnn/proximity.py scripts/05_baselines.py scripts/08_report_baselines.py scripts/08_figures.py scripts/08_evaluate.py config tests
git commit -m "baselines: covariates+proximity and bridge+proximity logistic regressions (post hoc)"
cd ../project2-bridge-gnn-rerun && git pull "$OLDPWD" main && uv run python scripts/02b_proximity.py && uv run python scripts/07_experiments.py --ids B-cov_prox_lr B-bridge_prox_lr
```
Expected: `outputs/results/baselines.csv` gains 30 rows (logistic models are seed-invariant, so one fit per target is reused across seeds, as for `cov_lr`); `outputs/logs/05_*_cov_prox_lr.log` shows the three-point C grid.

---

### Task 4: Post hoc pairings outside the Benjamini-Hochberg family

**Files:**
- Modify: `src/bridgegnn/report_macros.py` (`build` signature, `main`)
- Modify: `scripts/08_report_baselines.py` (BH filter)
- Test: `tests/test_report_macros.py`

**Interfaces:**
- Produces: `report_macros.build(artifacts: Path, rows_summary: dict | None, post_hoc_runs: Iterable[str] = ()) -> str`; a pairing whose `run_id` or `baseline` is in `post_hoc_runs` gets `p_norm` and `q_bh` = `n/a` and does not count in `nPairings`, `nPairingsExclZero`, `nPairingsBH`.
- Consumes: `cfg["eval"]["post_hoc_runs"]` (Task 1).

- [ ] **Step 1: Write the failing test**

```python
def test_post_hoc_runs_excluded_from_bh(tmp_path):
    a = tree(tmp_path)
    paired = pl.read_csv(a / "eval/tables/paired.csv")
    extra = paired.with_columns(pl.lit("D1-empty-gat").alias("run_id"), pl.lit("G-gat").alias("baseline"))
    pl.concat([paired, extra]).write_csv(a / "eval/tables/paired.csv")
    without = report_macros.build(a, None, post_hoc_runs=["D1-empty-gat"])
    assert r"\nPairings}{1}" in without and "pair:D1-empty-gat:G-gat:cardiometabolic:q_bh}{n/a}" in without
    assert "pair:G-sage:B-hgb_all:cardiometabolic:q_bh}{" in without
    with_all = report_macros.build(a, None)
    assert r"\nPairings}{2}" in with_all
```
Adjust the exact csname spelling to `_csname`'s output (read it once; the assertion is on the generated line).

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --no-sync pytest tests/test_report_macros.py -q -k post_hoc`
Expected: FAIL with `TypeError: build() got an unexpected keyword argument 'post_hoc_runs'`

- [ ] **Step 3: Implement**

`report_macros.build`: `primary = head.filter((pl.col("target") != "cancer_metastatic") & ~pl.col("run_id").is_in(ph) & ~pl.col("baseline").is_in(ph))` where `ph = list(post_hoc_runs)`; rows not in `qmap` already print `n/a`. `main()` passes `cfg["eval"].get("post_hoc_runs", [])`. `08_report_baselines.py` line ~197: same filter on `prim`; the post hoc rows keep their interval cells and print `n/a` for q (confirm the row builder tolerates a missing key; it uses `qmap.get`).

- [ ] **Step 4: Run tests**

Run: `uv run --no-sync pytest tests/test_report_macros.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/bridgegnn/report_macros.py scripts/08_report_baselines.py tests/test_report_macros.py
git commit -m "multiplicity: post hoc runs stay out of the Benjamini-Hochberg family"
```

---

### Task 5: Within-stratum paired deltas (step 08s)

**Files:**
- Create: `src/bridgegnn/eval/strata.py`
- Create: `scripts/08_strata_paired.py`
- Modify: `config/p2.yaml` (`eval.strata` block)
- Modify: `src/bridgegnn/report_macros.py` (`\pairs` macro)
- Modify: `scripts/run_all.sh` (label `08s` after `08b`)
- Test: `tests/test_eval_strata.py`, `tests/test_report_macros.py`, `tests/test_run_all.py`

**Interfaces:**
- Produces:
  - `strata.row_flags(rows: pl.DataFrame, row_codes: pl.DataFrame, nodes: pl.DataFrame, sparse_max_codes: int, rare_prevalence: float, window_col: str = "in_lb1095") -> pl.DataFrame` with `person_id, index_date, target, sparse_history (Utf8: "lt10"/"ge10"), rare_code (Utf8: "rare"/"none")`; sparse = `n_codes_lb1095 <= sparse_max_codes`; rare = the row has an unmasked in-window main-graph code whose `prevalence` in `nodes` is `< rare_prevalence`.
  - `strata.paired_by_stratum(preds: pl.DataFrame, flags: pl.DataFrame, pairs: list[tuple[str, str]], strata: list[str], n_bootstrap: int, seed: int, min_pos: int) -> pl.DataFrame` with schema `run_id, baseline, target, stratum, level, seed (-1), n, pos, n_seeds_a, n_seeds_b, d_auroc, d_auroc_lo, d_auroc_hi, d_auprc, d_auprc_lo, d_auprc_hi`; deltas null when `pos < min_pos` or `n - pos < 1`.
  - Output file `outputs/eval/tables/paired_strata.csv`; macro `\pairs{run}{ref}{target}{stratum}{level}{col}` for `col` in `d_auroc, d_auroc_lo, d_auroc_hi, d_auprc, d_auprc_lo, d_auprc_hi, n, pos`.
  - Config: `eval.strata: {sparse_max_codes: 9, rare_prevalence: 0.02, runs: [G-gcn, G-sage, G-gat, B2], references: [B-cov_lr, B-bridge_lr, B-hgb_all]}`.
- Consumes: `metrics.paired_delta_seeds`, `report.load_predictions`, `outputs/artifacts/nodes.csv` (step 02 writes it there).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_eval_strata.py  (reuse make_preds/make_rows from tests/test_eval_report.py by import)
def test_row_flags_levels(built):   # synth rows/row_codes fixture as in test_gnn_data, plus a nodes frame with prevalence
    f = strata.row_flags(rows, row_codes, nodes, sparse_max_codes=9, rare_prevalence=0.5)
    assert set(f["sparse_history"].unique()) <= {"lt10", "ge10"} and set(f["rare_code"].unique()) <= {"rare", "none"}
    assert f.height == rows.height
    # a row whose codes are all above the prevalence threshold is "none"; threshold 1.01 makes every code rare
    assert (strata.row_flags(rows, row_codes, nodes, 9, 1.01).filter(pl.col("n_codes_lb1095") > 0)["rare_code"] == "rare").all()

def test_paired_by_stratum_schema_and_small_stratum_is_null():
    preds = pl.concat([make_preds("G-sage", "sage", [0, 1], seed=0), make_preds("B-cov_lr", "cov_lr", [0], seed=1)])
    flags = make_rows(preds).with_columns(pl.lit("lt10").alias("sparse_history"), pl.lit("none").alias("rare_code"))
    out = strata.paired_by_stratum(preds, flags, [("G-sage", "B-cov_lr")], ["sparse_history", "rare_code"], 20, 0, min_pos=3)
    assert out.columns == ["run_id", "baseline", "target", "stratum", "level", "seed", "n", "pos", "n_seeds_a", "n_seeds_b",
                           "d_auroc", "d_auroc_lo", "d_auroc_hi", "d_auprc", "d_auprc_lo", "d_auprc_hi"]
    assert (out["seed"] == -1).all() and out.filter(pl.col("stratum") == "sparse_history")["level"].to_list() == ["lt10"]
    big = strata.paired_by_stratum(preds, flags, [("G-sage", "B-cov_lr")], ["sparse_history"], 20, 0, min_pos=10_000)
    assert big["d_auroc"].is_null().all() and big["n"][0] > 0 and big["pos"][0] > 0

# tests/test_report_macros.py
def test_pairs_macro_from_paired_strata(tmp_path):
    a = tree(tmp_path)
    write(a, "eval/tables/paired_strata.csv", pl.DataFrame({"run_id": ["G-sage"], "baseline": ["B-cov_lr"], "target": ["cardiometabolic"], "stratum": ["sparse_history"], "level": ["lt10"], "seed": [-1], "n": [435], "pos": [42], "n_seeds_a": [5], "n_seeds_b": [1], "d_auroc": [0.0123], "d_auroc_lo": [-0.05], "d_auroc_hi": [0.07], "d_auprc": [0.0], "d_auprc_lo": [-0.01], "d_auprc_hi": [0.02]}))
    out = report_macros.build(a, None)
    assert r"\newcommand{\pairs}[6]" in out and "pairs:G-sage:B-cov_lr:cardiometabolic:sparse_history:lt10:d_auroc}" in out and ":n}{435}" in out
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --no-sync pytest tests/test_eval_strata.py tests/test_report_macros.py -q`
Expected: FAIL with `ModuleNotFoundError: bridgegnn.eval.strata` and a missing `\pairs` line

- [ ] **Step 3: Implement `strata.py`**

`row_flags`: rare set = `nodes.filter(pl.col("prevalence") < rare_prevalence)["category"]`; per target, `row_codes.filter(in_main_graph & ~masked_{t} & window_col & category.is_in(rare))` grouped on keys gives the rare rows; join back to `rows` of that target; levels as strings. `paired_by_stratum`: test predictions only; per pair, target, stratum, level: pool per `(person_id, index_date)` the sorted-seed probability lists for both runs (same construction as `report.summarise`'s `_test` with `POOLED_SEED`), inner join on keys, assert labels equal, then `metrics.paired_delta_seeds(y, PA, PB, person_id, n_bootstrap, seed)`; when `pos < min_pos` or no negatives, write the row with null deltas. Build the frame with an explicit schema so an empty result still has the columns.

- [ ] **Step 4: Script, config, macro, run_all label**

`scripts/08_strata_paired.py`: loads cfg, predictions, rows, row_codes, `outputs/artifacts/nodes.csv` (fail with a clear message if absent), computes flags, pairs = product of `eval.strata.runs` x `eval.strata.references` restricted to runs with predictions, writes `paired_strata.csv`, prints the table. `report_macros.py`: `HEADER` gains `\newcommand{\pairs}[6]{...}` on the same pattern; `build` reads `eval/tables/paired_strata.csv` when present and emits `pairs:` csnames for the eight columns (`n`, `pos` with `{:d}`, deltas with `{:+.3f}`). `run_all.sh`: `08s` after `08b` in `LABELS` and `run_step 08s uv run python scripts/08_strata_paired.py`.

- [ ] **Step 5: Run tests**

Run: `uv run --no-sync pytest -q`
Expected: PASS (202 + new)

- [ ] **Step 6: Commit, pull, run in the clone**

```bash
git add src/bridgegnn/eval/strata.py scripts/08_strata_paired.py src/bridgegnn/report_macros.py config/p2.yaml scripts/run_all.sh tests
git commit -m "evaluation: within-stratum seed-mean paired deltas for sparse histories and rare codes (step 08s)"
cd ../project2-bridge-gnn-rerun && git pull "$OLDPWD" main && uv run python scripts/08_strata_paired.py
```
Expected: `outputs/eval/tables/paired_strata.csv` with 4 runs x 3 refs x 3 targets x 4 levels = 144 rows (fewer if B2 lacks a target); hematology `lt10` has 41 positives, cardiometabolic 42, mental health 45; runtime 10 to 15 min.

---

### Task 6: Target-anchored GNN (`--anchor core`)

**Files:**
- Modify: `src/bridgegnn/gnn/data.py` (`Options.anchors`, `feature_columns`, `build_examples`)
- Modify: `src/bridgegnn/gnn/models.py` (`SubgraphGNN(anchor_col=-1)`, `build_model`)
- Modify: `scripts/06_gnn.py` (`--anchor`, core loading, `in_dim`, flags, hetero guard)
- Modify: `config/experiments.yaml`, `config/p2.yaml`
- Modify: `scripts/08_report_baselines.py`, `scripts/08_evaluate.py`, `scripts/08_figures.py` label dicts (names only)
- Test: `tests/test_gnn_data.py`, `tests/test_gnn_models.py`, `tests/test_cli_filters.py` (dry-run tests live there)

**Interfaces:**
- Produces:
  - `data.Options` gains `anchors: tuple[str, ...] = ()`; `data.feature_columns(groups, features, anchors: bool = False)` returns `flags = ["is_virtual", "is_context", "is_anchor"]` when `anchors` else the two today; `data.ANCHOR_FLAG = "is_anchor"`.
  - `build_examples`: when `opts.anchors`, `nodes = codes + context + anchors_present` (anchors in `node_index` order, excluding any already in `codes + context`), `x` gains the third flag column set to 1 on anchor rows, TEMP zero on anchors, virtual case = virtual row + anchor rows.
  - `models.SubgraphGNN(..., anchor_col: int = -1)`: when `anchor_col >= 0` the head takes `4 * hidden + cov_dim` and pools patient and anchor nodes separately (`mask = x[:, anchor_col] > 0.5`, `global_mean_pool(h[m], batch[m], size=n_graphs)` for each block with `n_graphs = cov.shape[0]`); `build_model` drops `anchor_col` for `hetero`.
  - Step 06 `--anchor {none,core}`; with `core`, `opts.anchors` = `proximity.core_members(target_defs, target)`, `model_kwargs["anchor_col"] = n_static + n_temp + 2`, `in_dim += 1`, flags record `anchor` and `n_anchors`; `--arch hetero --anchor core` exits with "does not support --anchor core".
  - Run ids `B7-sage`, `B7-gat`, `B7-gcn` (family P, `overrides: {anchor: core, arch: ...}`).
- Consumes: `proximity.core_members` (Task 2).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_gnn_data.py
def test_flags_unchanged_without_anchors(built):
    fc = data.feature_columns(built["groups"], ALL)
    assert fc["flags"] == ["is_virtual", "is_context"]
    assert data.feature_columns(built["groups"], ALL, anchors=True)["flags"] == ["is_virtual", "is_context", "is_anchor"]

def test_anchors_appended_in_index_order_with_flag(built, synth):
    core = sorted(synth.targets["core"]["mental_health"])
    exs = ex(built, anchors=tuple(core))
    cat_of = dict(zip(built["node_index"]["idx"], built["node_index"]["category"]))
    idx_of = {v: k for k, v in cat_of.items()}
    n_static = len(built["groups"]["node_columns"])
    for e in exs:
        assert e.x.shape[1] == n_static + 3 + 3
        anchor_rows = np.where(e.x[:, -1] == 1)[0]
        assert [cat_of[e.node_ids[i]] for i in anchor_rows] == sorted(core, key=lambda c: idx_of[c])
        assert len(anchor_rows) == len(core) and (e.x[anchor_rows, -2] == 0).all()
        assert (e.x[anchor_rows, n_static:n_static + 3] == 0).all()        # TEMP zero on anchors
        assert not set(e.node_ids[: len(e.node_ids) - len(core)]) & {idx_of[c] for c in core}   # never patient nodes
    empty = [e for e in exs if e.x[0, -3] == 1]                             # virtual row first, anchors after
    assert empty and all(e.x.shape[0] == 1 + len(core) for e in empty)

def test_anchor_edges_included(built, synth):
    core = sorted(synth.targets["core"]["mental_health"])
    g = built["g"]
    exs = ex(built, anchors=tuple(core))
    cat_of = dict(zip(built["node_index"]["idx"], built["node_index"]["category"]))
    found = False
    for e in exs:
        cats = [cat_of[i] if i >= 0 else None for i in e.node_ids]
        for s, d in e.edge_index.T:
            if cats[s] in core or cats[d] in core:
                assert g.has_edge(cats[s], cats[d]); found = True
    assert found

# tests/test_gnn_models.py
@pytest.mark.parametrize("arch", ["gcn", "sage", "gat"])
def test_anchor_pooling_shapes(arch):
    exs = make_examples(f=6)
    for e in exs:                          # mark the last node of each example as an anchor
        e.x[:, -1] = 0; e.x[-1, -1] = 1
    m = models.build_model(arch=arch, in_dim=6, cov_dim=3, hidden=16, depth=2, dropout=0.1, heads=4, agg="mean",
                           n_nodes=20, embedding_dim=8, use_embedding=True, anchor_col=5)
    assert m.head[0].in_features == 4 * 16 + 3
    batch = next(iter(DataLoader(models.to_pyg(exs), batch_size=4)))
    out = m(batch.x, batch.edge_index, batch.edge_weight, batch.node_ids, batch.batch, batch.cov)
    assert out.shape == (4,) and torch.isfinite(out).all()

def test_build_model_hetero_ignores_anchor_col():
    models.build_model(arch="hetero", in_dim=6, cov_dim=3, hidden=16, depth=2, dropout=0.1, heads=4, agg="mean",
                       n_nodes=20, embedding_dim=8, use_embedding=True, anchor_col=-1)

# tests/test_cli_filters.py (dry-run style already used there)
def test_anchor_core_dry_run_adds_one_input_dim_and_rejects_hetero(...):
    base = dry_run(["--run-id", "t", "--target", "mental_health", "--arch", "sage"])
    anc = dry_run([... same ..., "--anchor", "core"])
    assert anc["model_kwargs"]["in_dim"] == base["model_kwargs"]["in_dim"] + 1
    assert anc["model_kwargs"]["anchor_col"] == base["model_kwargs"]["in_dim"] and anc["flags"]["n_anchors"] > 0
    assert base["model_kwargs"].get("anchor_col", -1) == -1
    with pytest.raises(SystemExit, match="anchor"):
        dry_run([..., "--arch", "hetero", "--anchor", "core"])
```
If `tests/test_cli_filters.py` has no dry-run helper for step 06, add one mirroring how `test_rebuild.py` or `test_driver.py` invokes `scripts/06_gnn.py --dry-run` (subprocess with `--p1-outputs` pointing at the synthetic tree, or `runpy` with `argv`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --no-sync pytest tests/test_gnn_data.py tests/test_gnn_models.py tests/test_cli_filters.py -q -k anchor`
Expected: FAIL with `TypeError: Options.__init__() got an unexpected keyword argument 'anchors'`

- [ ] **Step 3: Implement data.py**

`Options.anchors: tuple[str, ...] = ()` (default keeps every existing call). `N_FLAGS` becomes a function of anchors: `n_flags = 3 if opts.anchors else 2`. In `build_examples`, after `context` is built: `anchors = sorted((a for a in opts.anchors if a in cat2idx and a not in cs_all), key=idx)` where `cs_all = set(codes) | set(context)`; `nodes = codes + context + anchors`; flags matrix `(len(nodes), n_flags)` with `is_context` on context rows and `is_anchor` on anchor rows; virtual case builds `x` with the virtual row plus anchor rows (anchor static features, zero TEMP, flags) and `ids = [-1] + anchor ids`; `edges_for(nodes)` unchanged (anchors in the induced subgraph). `feature_columns(groups, features, anchors=False)` returns the flag names accordingly; `in_dim` callers use `len(fc["flags"])`.

- [ ] **Step 4: Implement models.py and step 06**

`SubgraphGNN.__init__(..., anchor_col: int = -1)`: store; `head` input `(4 if anchor_col >= 0 else 2) * hidden + cov_dim`. `forward`: if `anchor_col >= 0`, `n_graphs = cov.shape[0]`, `m = x[:, anchor_col] > 0.5`, patient block = mean and max pool over `~m`, anchor block over `m`, both with `size=n_graphs`, concatenated in that order; else today's readout. `global_max_pool` on an empty block returns zeros for that graph; patient blocks are never empty (virtual node), anchor blocks are never empty under `--anchor core`. `build_model`: `kwargs.pop("anchor_col", None)` for `hetero`. Step 06: `ap.add_argument("--anchor", default="none", choices=["none", "core"])`; after the hetero/expand guard add the hetero/anchor guard; load `target_definitions.csv` from `config.p1_outputs(cfg)` only when `core`; `fc = data.feature_columns(groups, features, anchors=bool(anchors))`; `in_dim = n_static + n_temp + len(fc["flags"])`; `model_kwargs["anchor_col"] = in_dim - 1 if anchors else -1`; `flags["anchor"] = args.anchor; flags["n_anchors"] = len(anchors)`.

- [ ] **Step 5: Run the tests, then the no-anchor regression check**

Run: `uv run --no-sync pytest -q`
Expected: PASS.
Then in the working repo compare a dry run against the frozen flags: `uv run --no-sync python scripts/06_gnn.py --run-id x --target cardiometabolic --arch sage --dry-run | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['model_kwargs']['in_dim'], d['model_kwargs'].get('anchor_col'))"`
Expected: `in_dim` equal to the value in `outputs/logs/06_G-sage_cardiometabolic.log` (first JSON line, `model_kwargs.in_dim`) and `anchor_col` `-1`.

- [ ] **Step 6: Config and labels**

`experiments.yaml` P block: `{id: B7-sage, family: P, base: gnn, targets: primary, overrides: {arch: sage, anchor: core}, note: "target core nodes as anchors, separate readout"}`, `B7-gat`, `B7-gcn`. `p2.yaml`: `paired_runs` += `[B7-sage, G-sage]`, `[B7-gat, G-gat]`, `[B7-gcn, G-gcn]`, `[B7-sage, B-cov_prox_lr]`, `[B7-gat, B-cov_prox_lr]`, `[B7-gcn, B-cov_prox_lr]`, `[B7-sage, B-cov_lr]`, `[B7-gat, B-cov_lr]`, `[B7-gcn, B-cov_lr]`; `post_hoc_runs` += the three ids. Label dicts: `"B7-sage": "Anchored GraphSAGE"` etc.

- [ ] **Step 7: Commit, pull, run in the clone**

```bash
git add src/bridgegnn/gnn scripts/06_gnn.py scripts/08_*.py config tests
git commit -m "gnn: --anchor core adds the target core's nodes to every patient subgraph with a separate anchor readout (B7, post hoc)"
cd ../project2-bridge-gnn-rerun && git pull "$OLDPWD" main && uv run python scripts/07_experiments.py --dry-run --ids B7-sage B7-gat B7-gcn && uv run python scripts/07_experiments.py --ids B7-sage B7-gat B7-gcn
```
Expected: nine jobs; cardiometabolic graphs carry 53 anchors so a run takes longer than 15 s (budget up to a few minutes each); `gnn.csv` gains 45 rows. Record the three dev out-of-fold AUPRC values per target from the result rows before looking at any test column: they name the development winner (design Section 5).

---

### Task 7: Evaluation chain, artifacts, reproduction record

**Files:**
- Modify: `outputs/artifacts/**` (collected from the clone), `outputs/artifacts/REPRODUCTION.md`
- Modify: `report/*.tex` fragments and `report/macros.tex` (generated)

**Interfaces:**
- Consumes: every run from Tasks 1, 3, 6 and the strata table from Task 5.
- Produces: refreshed `outputs/artifacts/` in the working repo on `main`; `scripts/compare_runs.py` output; pass-3 section in `REPRODUCTION.md`.

- [ ] **Step 1: Run the 08 chain in the clone**

```bash
cd ../project2-bridge-gnn-rerun && ./scripts/run_all.sh --from 08
```
Expected: labels `08 08f 08b 08s collect macros` all `exit=0` in `outputs/logs/run_all.log`; about 45 min.

- [ ] **Step 2: Compare against the pass-2 artifacts**

```bash
cd ../project2-bridge-gnn && uv run --no-sync python scripts/compare_runs.py --old outputs/artifacts --new ../project2-bridge-gnn-rerun/outputs/artifacts
```
Expected: zero differing rows among existing (run, target, seed) keys in `results/*.csv`; new rows only for the eleven new run ids; `paired.csv` existing rows identical (the bootstrap reseeds per call). Any diff on an existing row stops the plan until explained.

- [ ] **Step 3: Copy artifacts, record pass 3, commit**

`rsync -a --delete ../project2-bridge-gnn-rerun/outputs/artifacts/ outputs/artifacts/` (artifacts only; never `predictions/`), then append a "Pass 3 (2026-12-0x)" section to `outputs/artifacts/REPRODUCTION.md`: clone commit, steps run (02b, 07 for the eleven ids, 08 chain), runtimes from `run_all.log`, the compare_runs summary, and the sentence that no frozen row changed. Check `git status` shows no parquet or txt. Commit: `results: post hoc family (proximity, edgeless GAT/GCN, strata, anchored GNN) and reproduction pass 3`.

---

### Task 8: Report wording revisions (instructor's three points)

**Files (report repo `../project2-bridge-gnn-report`):**
- Modify: `sections/03-graph.tex` (paragraph on the targets), `sections/07-conclusion.tex` (Limitations), `sections/06-experiments.tex` (mental-health sentences out), `sections/s9-ablations.tex` (mental-health sentences in)
- Modify (pipeline): `src/bridgegnn/report_macros.py` cohort scalars (`testAgeMedianCM`)
- Test: `tests/test_report_macros.py` (scalar present), `make check`

**Interfaces:**
- Consumes: `cohort.csv` columns `test_age_median`; existing macros `\testFemalePctCM`, `\testOldPctCM`.
- Produces: macro `\testAgeMedianCM` (and the other targets, `{:d}` years).

- [ ] **Step 1: Add the median-age scalar (pipeline)**

Test in `tests/test_report_macros.py`: write a `cohort/cohort.csv` row in `tree()` with `test_age_median` and assert `\testAgeMedianCM}{48}` appears. Implement next to `testFemalePct` (line ~199). Run `uv run --no-sync pytest tests/test_report_macros.py -q`; commit `macros: median test age per core`. Regenerate `report/macros.tex` (`uv run --no-sync python scripts/report_macros.py`) and run `./sync_from_pipeline.sh` in the report repo.

- [ ] **Step 2: Target-definition limitation**

In `03-graph.tex` the second paragraph already names the mixed cores and the selected cardiometabolic risk set. Add one sentence at its end in the instructor's terms: the cores are network-derived and clinically mixed, the cardiometabolic risk set is highly selected (\testFemalePctCM\% female, \testOldPctCM\% aged 65 or over, median age \testAgeMedianCM), so the null results below may partly reflect the target definition rather than only the limits of the GNNs. In `07-conclusion.tex` Limitations, open with the same point in one sentence before "Power first" (the paragraph now starts "Target definition first:").

- [ ] **Step 3: Fairness caveats**

In Limitations, replace "The GNN search was two learning rates at one weight decay, narrower than pre-registered, with short refits" with a sentence that states the asymmetry as numbers (two grid points against three to twelve for the baselines) and that the conclusions above are scaled to it; delete "and GAT had no edgeless control" in Key findings and "GAT was not given an edgeless control" at the end of paragraph D, replacing both with a forward reference to the post hoc paragraph (Task 9 fills the numbers).

- [ ] **Step 4: De-emphasise the mental-health core**

Move the mental-health clauses of paragraphs A, B and D in `06-experiments.tex` (every `\pd{...}{...}{mental_health}` clause and the "recovery from the failed reference" remarks) into a short new paragraph at the end of `s9-ablations.tex` ("Mental-health ablations"), keeping in the main text one sentence: the GraphSAGE reference is below chance on that core, so its ablations are not interpretable and are given in the supplement. Keep the table column.

- [ ] **Step 5: Build and check**

Run: `make && make check`
Expected: `main.pdf: 8 pages` or fewer, "no undefined citations or references", "no three-decimal literals". Record the free space (lines left on page 8) for Task 9.

- [ ] **Step 6: Commit (report repo)**

`git commit -am "Revision: target-definition limitation stated, grid asymmetry quantified, mental-health ablations moved to the supplement"`

---

### Task 9: Post hoc paragraph and supplement section

**Files (report repo):**
- Modify: `sections/06-experiments.tex` (new paragraph "Post hoc: target proximity"), `sections/07-conclusion.tex` (one or two sentences), `sections/01-introduction.tex` or abstract only if an expectation is met
- Create: `sections/s10-posthoc.tex`; Modify: `supplement.tex` (input before `s5-checklist`)
- Test: `make check`

**Interfaces:**
- Consumes: macros `\pd`, `\pair{..}{q_bh}` (prints `n/a` for post hoc), `\pairs`, `\res`; `paired.csv` rows for the eleven new ids; dev out-of-fold AUPRC values recorded in Task 6 Step 7 (available as `\res{B7-*}{target}{...}`? no: `runs_agg` has no dev column, so quote them from `results/gnn.csv` through two new scalar macros `devAuprcB7Winner<Core>` added in `report_macros.py`, or state the winner by name without the number).

- [ ] **Step 1: Supplement section `s10-posthoc.tex`**

Contents, in order: the pre-registration (design Section 5 condensed: list of runs, selection rule, deciding metric, multiplicity rule, the three expectations verbatim); Table S15 "Post hoc pairings" with one row per pairing in the design table, columns CM / Heme / MH as `\pd{run}{ref}{core}`; Table S16 "Within-stratum paired differences" with rows (run, reference) for the four GNN runs against the three references and columns `lt10`, `ge10`, `rare`, `none` per core (three sub-tables or a long table with `\pairs{...}{d_auroc}` and `[lo, hi]`), n and positives per stratum in the header; one paragraph per expectation stating met or not met by the pre-registered metric; the B6c sentence (test 0.651 against 0.614 but dev out-of-fold AUPRC 0.195 against 0.267, so the development rule would not have selected it). Add `\input{sections/s10-posthoc}` before `\input{sections/s5-checklist}`.

- [ ] **Step 2: Main-text paragraph**

In `06-experiments.tex` after paragraph E: `\paragraph{Post hoc: target proximity (exploratory, second touch of the test set).}` with, in this order and each as one sentence: what was pre-registered and where; covariates+proximity minus covariates `\pd{B-cov_prox_lr}{B-cov_lr}{...}` on the three cores; the anchored GNN development winner and its paired difference against its counterpart; edgeless GAT and GCN against their counterparts; the sparse-history contrast for the best GNN against the covariates LR; the verdict on each expectation in the pre-registered metric. In `07-conclusion.tex`, one sentence in Key findings and one in Future directions, matched to the verdicts. If and only if an expectation is met, one clause in the abstract and one in the conclusion's first paragraph.

- [ ] **Step 3: Page budget**

Run: `make && make check`. If `main.pdf` exceeds eight pages: first shorten the new paragraph to its numbers, then move the sex-gap sentence of Section 5 to the supplement (it is already duplicated in S4), then tighten paragraph C1. Never drop a pre-registered result from the supplement.

- [ ] **Step 4: Light review and tag**

Two fresh readers (subagents) read only the diff since `submission-2026-11-20` plus `s10-posthoc.tex`, checking: every number is a macro, every post hoc claim carries the exploratory label, the expectations' verdicts match the macros' signs and intervals, the B6c sentence is present. Fix, rebuild, `git tag submission-2026-12-03`.

---

### Task 10: Submission package and reply to the instructor

**Files:**
- Modify: `../Project2_submission_2026-11-20/` is kept; create `../Project2_submission_2026-12-03/`
- Create: `../Project2_submission_2026-12-03/EMAIL-REPLY-TO-DR-KIM.txt`

- [ ] **Step 1: Package**

Copy `main.pdf` as `Project2_report_Palyam_Girrens.pdf`, `supplement.pdf` as `Project2_supplement_Palyam_Girrens.pdf`, `REVIEW-PANEL-2026-11-20.md`, `docs/REVISION-DESIGN.md`; `git archive` of pipeline `main` at the Task 7 commit as `project2-bridge-gnn_code_and_artifacts_<sha>.zip`; `COMMITS.txt` with pipeline and report commit hashes and tags. Verify the zip contains `outputs/artifacts/REPRODUCTION.md` and no parquet: `unzip -l <zip> | grep -c parquet` prints `0`.

- [ ] **Step 2: Reply draft**

Plain text, normal register: thanks; the three wording changes made; the pre-registered list and the development-set rule; the B6c development-set caveat; the verdicts in one line each; the revised PDF attached; the question whether to send the Canvas version or wait for his comments (deadline Dec 4). Nithin sends it and uploads to Canvas.

- [ ] **Step 3: Close out**

Update `docs/plans/plan8-revision.md` checkboxes, note the final tags in `docs/REVISION-DESIGN.md` Status line, commit `docs: plan 8 closed; revision tags recorded`.
