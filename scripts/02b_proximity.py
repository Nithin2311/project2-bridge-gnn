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
    rows = contract.read(out / "rows.parquet", "rows")
    rc = contract.read(out / "row_codes.parquet", "row_codes")
    g_u = nx.read_graphml(p1 / "graph_main.graphml")
    g_d = nx.read_graphml(out / "layers" / "graph_directed.graphml")
    if not g_d.is_directed():
        raise ValueError("outputs/layers/graph_directed.graphml is not directed")
    target_defs = pl.read_csv(p1 / "target_definitions.csv")
    (out / "features").mkdir(parents=True, exist_ok=True)
    for t in targets:
        core = proximity.core_members(target_defs, t)
        if not core:
            raise ValueError(f"no core members for {t}")
        rows_t = rows.filter(pl.col("target") == t)
        df = proximity.row_features(rows_t, rc, t, g_u, g_d, core, cfg)
        path = contract.write(df, out / "features" / f"proximity_{t}.parquet", "proximity")
        zero = float((df["prox_ppr_u"] == 0).mean())
        means = {c: round(float(df[c].mean()), 4) for c in proximity.PROX_COLS}
        print(f"{t}: {df.height:,} rows, {len(core)} core members, share with no seed code {zero:.3f}, means {means} -> {path.name}", flush=True)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
