"""Step 08s: within-stratum seed-mean paired deltas (sparse histories, rare codes) from the existing predictions.
Post hoc family (docs/REVISION-DESIGN.md 6.3). Writes outputs/eval/tables/paired_strata.csv; aggregate rows only."""
from __future__ import annotations

import time

import polars as pl

from bridgegnn import config, contract
from bridgegnn.eval import report, strata


def main() -> None:
    t0 = time.time()
    cfg = config.load()
    E, S = cfg["eval"], cfg["eval"]["strata"]
    out = config.outputs_dir(cfg)
    nodes_f = out / "artifacts" / "nodes.csv"
    if not nodes_f.exists():
        raise SystemExit(f"{nodes_f} missing: step 02 writes it; run 02 (or collect) first")
    preds = report.load_predictions(out / "predictions")
    rows = contract.read(out / "rows.parquet", "rows")
    rc = contract.read(out / "row_codes.parquet", "row_codes")
    nodes = pl.read_csv(nodes_f)
    flags = strata.row_flags(rows, rc, nodes, int(S["sparse_max_codes"]), float(S["rare_prevalence"]))
    pairs = [(r, b) for r in S["runs"] for b in S["references"]]
    df = strata.paired_by_stratum(preds, flags, pairs, strata.STRATA, int(E["n_bootstrap"]), int(E["seed"]),
                                  int(E["min_stratum_pos"]), int(S["sparse_max_codes"]))
    (out / "eval" / "tables").mkdir(parents=True, exist_ok=True)
    path = out / "eval" / "tables" / "paired_strata.csv"
    df.write_csv(path)
    with pl.Config(tbl_rows=200, tbl_width_chars=160, float_precision=3):
        print(df.select("run_id", "baseline", "target", "stratum", "level", "n", "pos", "d_auroc", "d_auroc_lo", "d_auroc_hi"))
    print(f"wrote {path}: {df.height} rows ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
