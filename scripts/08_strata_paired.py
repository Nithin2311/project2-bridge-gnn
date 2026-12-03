"""Step 08s: within-stratum seed-mean paired deltas (sparse histories, rare codes) from the existing predictions.
Post hoc family (docs/REVISION-DESIGN.md 6.3). Writes outputs/eval/tables/paired_strata.csv; aggregate rows only."""
from __future__ import annotations

import time

import polars as pl

from bridgegnn import config, contract
from bridgegnn.eval import report, strata


def main() -> None:
    """Write paired_strata.csv: seed-mean paired deltas within the sparse-history and rare-code strata for each eval.strata
    run against each reference, from the step 05 and step 06 predictions (seed == -1 pooled rows only)."""
    t0 = time.time()
    # 1. Settings: the eval block (bootstrap count and seed, minimum positives per level) and its strata sub-block.
    cfg = config.load()
    E, S = cfg["eval"], cfg["eval"]["strata"]
    out = config.outputs_dir(cfg)
    # 2. Inputs: step 02's node table (development prevalence, for the rare-code flag), the predictions, rows and row codes.
    nodes_f = out / "artifacts" / "nodes.csv"
    if not nodes_f.exists():
        raise SystemExit(f"{nodes_f} missing: step 02 writes it; run 02 (or collect) first")
    preds = report.load_predictions(out / "predictions")
    rows = contract.read(out / "rows.parquet", "rows")
    rc = contract.read(out / "row_codes.parquet", "row_codes")
    nodes = pl.read_csv(nodes_f)
    # 3. Flag each row as sparse-history or not and as carrying a rare unmasked graph code or not, then bootstrap every (run,
    #    reference) pair within each level; a level with fewer than min_stratum_pos positives keeps its counts but no delta.
    flags = strata.row_flags(rows, rc, nodes, int(S["sparse_max_codes"]), float(S["rare_prevalence"]))
    pairs = [(r, b) for r in S["runs"] for b in S["references"]]   # post hoc: intervals only, no q-values here
    df = strata.paired_by_stratum(preds, flags, pairs, strata.STRATA, int(E["n_bootstrap"]), int(E["seed"]),
                                  int(E["min_stratum_pos"]), int(S["sparse_max_codes"]))
    # 4. Write the aggregate table (no patient-level rows) and print its key columns.
    (out / "eval" / "tables").mkdir(parents=True, exist_ok=True)
    path = out / "eval" / "tables" / "paired_strata.csv"
    df.write_csv(path)
    with pl.Config(tbl_rows=200, tbl_width_chars=160, float_precision=3):
        print(df.select("run_id", "baseline", "target", "stratum", "level", "n", "pos", "d_auroc", "d_auroc_lo", "d_auroc_hi"))
    print(f"wrote {path}: {df.height} rows ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
