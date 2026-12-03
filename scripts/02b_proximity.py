"""Step 02b: per-row proximity of the masked code set to the target core (post hoc family; docs/REVISION-DESIGN.md 6.1).

Reads rows.parquet, row_codes.parquet, Layer U (Project 1 graph_main.graphml), Layer D (outputs/layers/graph_directed.graphml)
and the Project 1 target definitions; writes outputs/features/proximity_{target}.parquet (contract `proximity`).
Prints aggregate summaries only.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import networkx as nx
import polars as pl

from bridgegnn import config, contract, proximity


def main() -> None:
    """Step 02b entry point: proximity_{target}.parquet per target (four prox_ columns per row) and proximity_summary.csv.
    Rows come from step 01, Layer U and the core definitions from Project 1, Layer D from step 03."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p1-outputs", type=Path, help="override the read-only Project 1 handoff directory")
    parser.add_argument("--outputs", type=Path, help="override the Project 2 output directory")
    parser.add_argument("--targets", nargs="+", default=None, help="default: primary + secondary targets")
    args = parser.parse_args()
    t0 = time.time()
    cfg = config.load()
    p1 = args.p1_outputs or config.p1_outputs(cfg)
    out = args.outputs or config.outputs_dir(cfg)
    targets = args.targets or [*cfg["task"]["primary_targets"], *cfg["task"]["secondary_targets"]]
    # 1. Inputs: step 01 rows and row codes, Layer U (Project 1), Layer D (step 03) and the core definitions.
    rows = contract.read(out / "rows.parquet", "rows")
    rc = contract.read(out / "row_codes.parquet", "row_codes")
    g_u = nx.read_graphml(p1 / "graph_main.graphml")
    g_d = nx.read_graphml(out / "layers" / "graph_directed.graphml")
    # prox_ppr_d follows edge direction, so an undirected Layer D file is refused rather than scored.
    if not g_d.is_directed():
        raise ValueError("outputs/layers/graph_directed.graphml is not directed")
    target_defs = pl.read_csv(p1 / "target_definitions.csv")
    (out / "features").mkdir(parents=True, exist_ok=True)
    summaries = []
    # 2. Per target: seeds are the row's unmasked main-graph codes in the window; core members are masked, so never seeds.
    for t in targets:
        core = proximity.core_members(target_defs, t)
        if not core:
            raise ValueError(f"no core members for {t}")
        rows_t = rows.filter(pl.col("target") == t)
        df = proximity.row_features(rows_t, rc, t, g_u, g_d, core, cfg)
        path = contract.write(df, out / "features" / f"proximity_{t}.parquet", "proximity")
        summaries.append(proximity.summary(df, t, len(core)))
        r = summaries[-1].row(0, named=True)
        print(f"{t}: {r['n_rows']:,} rows, {r['n_core_members']} core members, share with no seed code {r['share_no_seed']:.3f}, "
              f"means ppr_u {r['mean_prox_ppr_u']:.4f} ppr_d {r['mean_prox_ppr_d']:.4f} adj {r['mean_prox_adj_share']:.3f} dist {r['mean_prox_min_dist']:.3f} -> {path.name}", flush=True)
    # 3. Aggregate summary: one row per target, no patient-level values.
    sp = out / "features" / "proximity_summary.csv"
    pl.concat(summaries).write_csv(sp)   # aggregate only; collected into outputs/artifacts/ (artifacts.PATTERNS)
    print(f"wrote {sp}; done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
