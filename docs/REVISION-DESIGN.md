# Revision design: instructor feedback of 2026-12-01

Status: approved by Nithin 2026-12-01 (scope: everything below; items marked P1 first, P2 second, P3 only if time).
Deadline: Canvas submission 2026-12-04. Companion plan: `docs/plans/plan8-revision.md`.

## 1. Intent

Dr. Kim reviewed the 2026-11-20 submission candidate (tag `submission-2026-11-20` in the report repo, pipeline
`5d3ecc5`). He asked for three wording revisions and suggested four targeted experiments to test whether the graph can
help once the model can see a patient's proximity to the target core. His diagnosis: the static node features and the
code embedding already encode each node's network position, and the induced subgraphs exclude the target core, so
message passing never sees how close a patient is to the target.

This revision (a) makes the three wording changes, (b) runs a pre-registered family of post hoc experiments under the
existing development-set protocol, and (c) reports them as exploratory, because the test set has already been touched
once. The frozen main results (every run and table in the 2026-11-20 artifacts) do not change.

## 2. Goals, non-goals, anti-goals

Goals
- Report states the target-definition limitation, the fairness caveats on the GNN search, and de-emphasises the
  mental-health core, in Dr. Kim's terms.
- A covariates-only logistic regression gains network proximity features (personalised PageRank first), paired against
  the plain covariates model: the most direct test of whether the network carries information beyond age, sex and
  utilisation.
- GAT and GCN get edgeless controls, closing the gap the report already names.
- Within-stratum paired comparisons (sparse histories, rare codes) from the existing predictions.
- A target-anchored GNN variant: the core's nodes join every patient subgraph as anchors.
- Every post hoc variant is listed here before it runs; every listed variant's test result is reported.

Non-goals
- No change to any frozen run, table or number of the main comparison or the ablation grid.
- No widening of the GNN learning-rate grid and no rerun of G-*: the wording covers the asymmetry.
- No new targets, horizons or cohorts.

Anti-goals (would make this a failure even if it builds)
- Selecting among post hoc variants on test performance, or dropping a listed variant after seeing its test number.
- Letting a post hoc result be read as a confirmatory one: every post hoc number is labelled as a second test touch.
- Breaking the single-command reproduction (`scripts/run_all.sh`) or the bit-for-bit record in `REPRODUCTION.md`.
- Pushing the main PDF past eight pages.

## 3. Constraints

- Time: three working days (Dec 1 to Dec 3), Dec 4 buffer. Compute is not the constraint: one GNN run is about 15 s
  including five-fold selection, step 08 about 23 minutes (REPRODUCTION.md, passes 2), the full grid about eight hours
  (not rerun).
- Execution tree: the sibling clone `../project2-bridge-gnn-rerun` (at `20f7c94`, one docs-only commit behind main) is
  the only tree that holds the pass-2 predictions, results and subsamples (760 prediction files, including B-cov_lr,
  D1-empty and B2; its `outputs/eval/tables/paired.csv` equals the committed artifacts). The working repo's `outputs/`
  predates the panel fixes and must not be used for evaluation. Code is written and committed in the working repo,
  pulled into the clone, and run there; artifacts are collected from the clone into the working repo's
  `outputs/artifacts/` as in passes 1 and 2.
- Protocol: selection on the development set only (five-fold GroupKFold, selection seed 0, dev out-of-fold AUPRC, as
  in step 06 and `tabular.select`), refit per seed, test once per listed variant.
- Report: main PDF at most eight pages including references; supplement separate; `make check` green (no undefined
  references, no literal metrics; numbers through `macros.tex`).
- Repo conventions: no tooling markers in docs; patient-level files never committed; `contract.write/read` for every
  table; every parameter in `config/p2.yaml` or `config/experiments.yaml`, never in code.

## 4. Approaches considered

Scope
1. Wording and the GAT edgeless control only (half a day).
2. Wording, edgeless controls, proximity features in the flat models, within-stratum paired deltas (about 1.5 days).
3. All of 2 plus the target-anchored GNN (2.5 to 3 days).
Chosen: 3, with the items of 2 built and run first (P1), the anchored GNN second (P2), extras last (P3).

Proximity feature
- (a) Personalised PageRank mass on the core only, as suggested.
- (b) PageRank plus two cheap proximity measures, so the result does not hinge on one restart parameter.
Chosen: (b). Four columns in one feature group; the logistic regression's L2 penalty handles four correlated columns.

Target-anchored GNN readout
- (a) Append the core's nodes as anchors and pool all nodes together.
- (b) Append anchors but pool patient nodes and anchor nodes separately and concatenate.
Chosen: (b). Under (a) a row with no code-to-core edge contributes constant anchor states to the mean and dilutes it;
under (b) the anchor block carries "how much patient signal reached the core" on its own.

Reporting place
- (a) New main-text section.
- (b) One main-text paragraph plus limitation sentences, tables in a new supplement section.
Chosen: (b), paid for by moving the mental-health ablation sentences to the supplement.

Why the 1-hop expansion (B6c) is not pursued as the anchor's starting point: its cardiometabolic test AUROC (0.651 vs
0.614 for GraphSAGE) is a test-only observation. Its development out-of-fold AUPRC is 0.195 against 0.267 for
GraphSAGE, so the development rule would not have selected it. The report says so in one sentence.

## 5. Pre-registration of the post hoc family

Everything below is fixed before any new run. Selection metric everywhere: development out-of-fold AUPRC on selection
seed 0, exactly as the pipeline already does. Each listed run goes to test once, on all five seeds, and is reported.

Run ids and family `P` (post hoc) in `config/experiments.yaml`:

| id | base | what | reported pairings (seed-mean paired bootstrap) |
|----|------|------|-------------------------------------------------|
| B-cov_prox_lr | baseline | DEMO + UTIL + PROX | vs B-cov_lr; vs G-gat, G-sage, G-gcn |
| B-bridge_prox_lr | baseline | BRIDGE + DEMO + UTIL + PROX | vs B-bridge_lr |
| D1-empty-gat | gnn | GAT, layer N, null-graph empty | vs G-gat |
| D1-empty-gcn | gnn | GCN, layer N, null-graph empty | vs G-gcn |
| B7-sage | gnn | GraphSAGE, `--anchor core` | vs G-sage; vs B-cov_prox_lr; vs B-cov_lr |
| B7-gat | gnn | GAT, `--anchor core` | vs G-gat; vs B-cov_prox_lr; vs B-cov_lr |
| B7-gcn | gnn | GCN, `--anchor core` | vs G-gcn; vs B-cov_prox_lr; vs B-cov_lr |

Targets: the three primary cores. The metastatic-associated core is not run (underpowered, never tuned on).

Metric for every expectation below: the seed-mean paired bootstrap of test AUROC (`d_auroc`, `d_auroc_lo`,
`d_auroc_hi` in `paired.csv`), the report's convention; AUPRC deltas are reported alongside but decide nothing.
"Beats on the development set" means a higher development out-of-fold AUPRC on selection seed 0, the pipeline's
selection score, with no margin.

Multiplicity: the post hoc pairings do not join the frozen Benjamini-Hochberg family. The runs listed in a new
`eval.post_hoc_runs` list in `p2.yaml` are excluded from the q-value computation in `report_macros.py` and
`08_report_baselines.py`, so every frozen `q_bh`, `\nPairings` and `\nPairingsBH` value is unchanged; post hoc rows
are reported interval-only with q = n/a and the word "exploratory". Correcting over the union would move frozen
numbers; a second family of seven pairings would add a correction that the exploratory label already supplies.

Stated expectations (written before running, quoted in the supplement):
- If the network carries information beyond the covariates, B-cov_prox_lr minus B-cov_lr is positive with an interval
  excluding zero on the hematology or cardiometabolic core.
- If message passing needs the target in view, at least one B7 run beats its G-* counterpart on the development set
  and the paired test interval excludes zero on the same core.
- Edgeless GAT and GCN are expected to match their real-graph counterparts within 0.02 AUROC, as GraphSAGE did.

Within-stratum analysis (no new training): seed-mean paired deltas of G-gcn, G-sage, G-gat and B2 against B-cov_lr,
B-bridge_lr and B-hgb_all, inside two binary strata defined on the rows, not on the predictions:
- sparse history: fewer than 10 unmasked graph codes in the 1,095-day window (the existing `<3` and `3-9` bins merged;
  42, 41 and 45 test positives on the cardiometabolic, hematology and mental-health cores) versus 10 or more;
- rare code: the row carries at least one unmasked in-window code whose development prevalence is below 2%
  (`outputs/artifacts/nodes.csv`, column `prevalence`, patients with the code over the 2,787 development patients;
  strictly below 0.02; 172 of 496 nodes) versus none.
Strata with fewer than `eval.min_stratum_pos` positives are reported as n/a, as today.

## 6. Design of each part

### 6.1 Proximity features (P1)

New step `scripts/02b_proximity.py` (library code in `src/bridgegnn/proximity.py`), label `02b` in `run_all.sh` after
`02`. Inputs: `rows.parquet`, `row_codes.parquet`, Layer U (`graph_main.graphml`), Layer D
(`outputs/layers/graph_directed.graphml`), core members per target (`target_definitions.csv`, `in_core`). Output:
`outputs/features/proximity_{target}.parquet`, contract `proximity` with columns `person_id`, `index_date`, `target`,
and four `prox_` columns:

- `prox_ppr_u`: personalised PageRank on weighted Layer U (damping 0.85, i.e. restart 0.15). The step computes one
  PageRank vector per node once (496 runs, personalisation on that node alone); a row's score is the mean over its seed
  codes of that code's mass on the target's core members. On Layer U this equals personalising uniformly on the seed
  set (PageRank is linear in the personalisation vector when no mass is lost). Corrected after the final review: the
  original text claimed the equality in general; it fails on Layer D (next item).
- `prox_ppr_d`: the same mean-of-single-seed definition on Layer D (directed precedence edges, A before B), so the mass
  is "how often the patient's codes precede the core". 379 of 496 nodes are dangling there and networkx returns each
  run's dangling mass to its own personalisation vector, so this is NOT equal to a uniform-personalisation run; the
  mean-of-single-seed quantity is what was computed, reported and pinned by a test.
- `prox_adj_share`: share of seed codes with at least one Layer U edge to a core member.
- `prox_min_dist`: minimum unweighted Layer U hop distance from any seed code to any core member, capped at 5 for
  unreachable; rows with no seed codes get the cap.

Seed codes = the row's codes in the 1,095-day window that are main-graph nodes and not masked for the target
(`in_main_graph & ~masked_{target} & in_lb1095`), identical to the tabular feature window. Core members are never
seeds (they are masked). Rows with no seed code get zero mass, zero share and the distance cap.

`contract.FEATURE_PREFIXES` gains `prox_`. `tabular.GROUPS` gains `cov_prox_lr: (DEMO, UTIL, PROX)` and
`bridge_prox_lr: (BRIDGE, DEMO, UTIL, PROX)`, `PREFIX["PROX"] = "prox_"`, both in `LRS` (same C grid as the other
logistic models). Step 05 joins the proximity table onto each split's tabular table on `(person_id, index_date,
target)` when the model's groups include PROX, and fails loudly if any row is missing. Scaling stays inside the
pipeline's `StandardScaler`, fitted on development rows only.

Leakage statement for the report: the proximity scores use only the graph and the core definitions, both built on
development patients; they inherit the same time-level contamination as every other graph feature (design 5a), which
the pre-2020 rebuild bounded. A pre-2020-graph variant of the proximity features is P3.

### 6.2 Edgeless GAT and GCN (P1)

Two lines in `config/experiments.yaml` (family D) and two `eval.paired_runs` entries. Nothing else.

### 6.3 Within-stratum paired deltas (P1)

New step `scripts/08_strata_paired.py`, label `08s` after `08`, so the nine-minute step 08 is untouched. It loads the
predictions, joins the two strata flags from `rows.parquet` and `row_codes.parquet` (sparse history from
`n_codes_lb1095`; rare code computed from `row_codes` and `nodes.csv`), and for each (run, reference, target,
stratum, level) calls `metrics.paired_delta_seeds` on the stratum's rows. Output `outputs/eval/tables/paired_strata.csv`
with `run_id, baseline, target, stratum, level, n, pos, d_auroc, d_auroc_lo, d_auroc_hi, d_auprc, d_auprc_lo,
d_auprc_hi, seed` (seed -1 = seed-mean). `report_macros.py` gains `\pairs{run}{ref}{target}{stratum}{level}{col}`.
Runs and references come from a new `eval.strata_pairs` block in `p2.yaml`. About 144 seed-mean bootstraps;
budget 10 to 15 minutes.

### 6.4 Target-anchored GNN (P2)

Step 06 gains `--anchor {none,core}` (default none; recorded in flags). In `data.build_examples`, when anchors are on,
every row's node list becomes `codes + context + anchors`, where anchors are the target's core members (all members,
including those inside the chapter block; cardiometabolic 53, hematology 21, mental health 10) in `node_index` order,
minus any that are already present (none can be: they are masked). A third node flag `is_anchor` is appended only when
anchors are on (`N_FLAGS` stays 2 otherwise, so `in_dim` and the bit-for-bit reproduction of every existing run are
untouched). Anchor rows get their static columns and their own id embedding, zero TEMP
columns, `is_context = 0`. Edges are the induced subgraph on the chosen layer over the full node list, so code-anchor
and anchor-anchor edges are included. The virtual-node case keeps its virtual node and still appends the anchors.

`SubgraphGNN` pools patient nodes (codes + context + virtual) and anchor nodes separately: mean and max over each
block, concatenated (4 x hidden + cov) when anchors are present, with the existing 2 x hidden + cov head otherwise.
The mask comes from the `is_anchor` column of `x` (its index is passed to the model as `anchor_col`, or -1). An empty
anchor block cannot occur when `--anchor core` is on. `--arch hetero` rejects `--anchor core` with the same style of
error as `--expand`.

Experiments `B7-sage`, `B7-gat`, `B7-gcn` (family P, `overrides: {anchor: core, arch: ...}`). The report names the
development winner among the three by dev out-of-fold AUPRC and reports all three test results.

Leakage check: anchors are the same nodes for every row of a target and carry no row-specific information; what differs
between rows is only which edges connect the patient's codes to them. The target's own codes never enter as patient
nodes (masking unchanged).

### 6.5 Report changes (P1 for wording, P2 for post hoc text)

State of the report repo (`../project2-bridge-gnn-report`, tag `submission-2026-11-20`): `main.pdf` is exactly eight
pages, so there is no slack; every added line must be paid for. `supplement.pdf` is seven pages; the new section goes
before the checklist (`s5-checklist.tex`) and its tables continue the S numbering after S14. `make check` fails on
page counts outside 6 to 8, undefined references, and three-decimal literals in `sections/*.tex` (percentages and
two-decimal bounds pass). The median age needs a new scalar macro; `testFemalePct*` and `testOldPct*` exist.

Wording (Dr. Kim's three points), in the report repo:
1. Section 3 or 7: the cores are network-derived and clinically mixed (cardiometabolic includes dental caries, gout,
   COPD; hematology is mostly cytopenia and treatment-toxicity codes); the cardiometabolic risk set is highly selected
   (73% female, 6% aged 65 or over, median age 48, from `cohort.csv`); the null results may partly reflect the target
   definition, not only the limits of the GNNs. Numbers through macros where they exist.
2. Section 7 limitations: the GNN search was narrower than the baselines' (two learning rates against three to twelve
   grid points); conclusions scaled accordingly. The "GAT has no edgeless control" caveat is replaced by the new result.
3. Mental-health core de-emphasised: its ablation sentences move from Section 6 to the supplement; the main text keeps
   the headline (GNNs lose there) and states once that the GraphSAGE reference is below chance so its ablations are not
   interpretable.

Post hoc text: one Section 6 paragraph "Post hoc: target proximity (exploratory, second test touch)" with the
cov+prox vs cov delta, the best B7 vs its G-* counterpart, the edgeless GAT/GCN bounds, and the B6c dev-OOF sentence;
one or two sentences in Section 7 on what the stratified deltas showed. Supplement S15 "Post hoc analyses" with the
pre-registration (Section 5 above, condensed), the full table of listed runs and pairings, and the stratum table.
Abstract and conclusion change only if a pre-registered expectation is met (then one clause each).

### 6.6 Reproduction and packaging (P1, last)

- `run_all.sh` labels gain `02b` and `08s`; `collect_artifacts.py` collects `proximity_*.parquet` summary statistics
  (not the row-level files) and `paired_strata.csv`.
- Procedure per batch: commit in the working repo, `git pull` in the rerun clone, run `02b` (once), `07 --ids <new
  ids>`, then `run_all.sh --from 08` (08, 08f, 08b, 08s, collect, macros) in the clone; copy `outputs/artifacts/` to
  the working repo; `compare_runs.py` old = pass-2 artifacts, new = clone artifacts (expected: zero diffs on existing
  rows, new rows added); `REPRODUCTION.md` records pass 3 as "new steps and the 08 chain only; frozen rows unchanged"
  with that output and the clone commit.
- Submission folder refreshed: both PDFs, git archive of pipeline main, `COMMITS.txt`, panel synthesis, this design.
- Reply to Dr. Kim after the plan exists: thanks, the B6c development-set caveat, the pre-registered list, and when he
  can expect the revised PDF.

## 7. What is left to the builder

- Exact PageRank call parameters beyond damping (tolerance, max iterations) and the networkx weight attribute name.
- Test fixtures: extend `synth.py` so the synthetic graph has core members for anchors and proximity; unit tests for
  `proximity.py` (linearity check: averaged per-node vectors equal a direct personalised run), `data.build_examples`
  with anchors (node order, flags, edge inclusion, virtual case), the model's split pooling shapes, the tabular join
  failure on a missing row, the strata step's output schema.
- Order of the P1 items on Dec 1 (edgeless first, since it is a config change and smoke-tests the 07 -> 08 path).
- Supplement table layout and macro names.

## 8. Timeline

- Dec 1: this design, plan, edgeless controls run, proximity step and models built and run, strata step built and run.
- Dec 2: 08 chain re-evaluated in the clone (about 45 minutes with 08s), macros rebuilt, wording revisions and post
  hoc paragraph drafted, anchored GNN built, unit tests, development runs.
- Dec 3: anchored test runs, 08 chain again, report integrated, page check, light two-reader review of the new text,
  REPRODUCTION.md pass 3, submission folder, Canvas upload, reply to Dr. Kim with the PDF.
- Dec 4: buffer.

## 9. Calls made after the builder check (2026-12-01)

A fresh reader planned from this document and asked five questions. Answers, all the author's calls:

1. Execution tree: the rerun clone (Section 3). Resolved from the repos.
2. Multiplicity: post hoc pairings excluded from the frozen Benjamini-Hochberg family via `eval.post_hoc_runs`;
   interval-only, labelled exploratory (Section 5).
3. Deciding metric: test AUROC seed-mean paired interval for every expectation; development comparison by out-of-fold
   AUPRC on selection seed 0, no margin (Section 5).
4. Report state: eight pages, no slack; supplement numbering continues after S14 (Section 6.5).
5. Rare-code stratum: 172 of 496 nodes below 2% development prevalence in `outputs/artifacts/nodes.csv` (Section 5).

Also adopted from the check: the `is_anchor` flag is conditional on `--anchor core`; `B-cov_prox_lr` vs the GNNs go
through explicit `eval.paired_runs` entries, not `baselines_for_pairing`; step 08 is budgeted at 23 minutes.
