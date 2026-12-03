"""Proximity of a row's masked code set to the target core (step 02b; docs/REVISION-DESIGN.md 6.1).

Four row-level features, all computed from the graph layers and the core definitions alone (no labels):
personalised PageRank mass on the core on Layer U and on Layer D, the share of the row's codes adjacent to a core
member on Layer U, and the minimum hop distance to the core on Layer U. One PageRank vector per node is computed once
(personalisation on that node alone) and a row's PageRank score is the MEAN over its seed codes of that code's mass on
the core. On Layer U this equals personalising uniformly on the seed set (PageRank is linear in the personalisation
vector when no mass is lost); on Layer D, where most nodes are dangling and networkx returns dangling mass to each
run's own personalisation vector, the two differ, and the mean-of-single-seed definition is the one used.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import polars as pl

from . import contract

PROX_COLS = ["prox_ppr_u", "prox_ppr_d", "prox_adj_share", "prox_min_dist"]
KEYS = ["person_id", "index_date"]
WINDOW_COL = {365: "in_lb365", 1095: "in_lb1095", 0: None}


def core_members(target_defs: pl.DataFrame, target: str) -> list[str]:
    """Categories with in_core for `target`, sorted."""
    return sorted(target_defs.filter((pl.col("target") == target) & pl.col("in_core"))["category"].to_list())


def ppr_matrix(g: nx.Graph | nx.DiGraph, order: list[str], damping: float, weight: str = "weight") -> np.ndarray:
    """Row i = PageRank vector personalised on order[i], columns in `order`; a node absent from g gives a zero row."""
    pos = {n: i for i, n in enumerate(order)}
    P = np.zeros((len(order), len(order)), dtype=np.float64)
    for i, node in enumerate(order):
        if node not in g:
            continue
        pr = nx.pagerank(g, alpha=damping, personalization={node: 1.0}, weight=weight, tol=1e-10, max_iter=500)
        for n, v in pr.items():
            j = pos.get(n)
            if j is not None:
                P[i, j] = v
    return P


def core_mass(P: np.ndarray, seeds: list[int], core: list[int]) -> float:
    """Mean over seed rows of that seed's single-seed PageRank mass on the core columns; 0.0 without seeds."""
    if not seeds or not core:
        return 0.0
    return float(P[np.ix_(seeds, core)].sum(axis=1).mean())


def adjacent_share(g: nx.Graph, seeds: list[str], core: set[str]) -> float:
    """Share of the seed codes with at least one Layer U neighbour in the core; 0.0 without seeds."""
    if not seeds:
        return 0.0
    hit = sum(1 for s in seeds if s in g and any(n in core for n in g.neighbors(s)))
    return hit / len(seeds)


def min_distance(g: nx.Graph, seeds: list[str], core: set[str], cap: int) -> int:
    """Minimum unweighted hop distance from any seed to any core member on Layer U, capped at `cap` (no seed, or no path)."""
    best = cap
    for s in seeds:
        if s not in g:
            continue
        lengths = nx.single_source_shortest_path_length(g, s, cutoff=best)   # the search radius shrinks to the best so far
        for c in core:
            d = lengths.get(c)
            if d is not None and d < best:
                best = d
    return int(best)


def row_features(rows_t: pl.DataFrame, row_codes: pl.DataFrame, target: str, g_u: nx.Graph, g_d: nx.DiGraph,
                 core: list[str], cfg: dict) -> pl.DataFrame:
    """One row per row of `rows_t` (person_id, index_date, target, PROX_COLS). Seeds = the row's codes that are main-graph
    nodes, not masked for the target and inside the configured window. Core members are masked, so never seeds."""
    pc = cfg["proximity"]
    damping, cap = float(pc["damping"]), int(pc["dist_cap"])
    window = WINDOW_COL[int(pc["lookback"])]
    order = sorted(set(g_u.nodes) | set(g_d.nodes))   # one node order shared by both PageRank matrices
    idx = {n: i for i, n in enumerate(order)}
    core_set = set(core)
    core_idx = [idx[c] for c in core if c in idx]
    # one single-seed PageRank vector per node and layer, computed once and reused for every row
    P_u = ppr_matrix(g_u, order, damping)
    P_d = ppr_matrix(g_d, order, damping)
    # seed codes: unmasked main-graph codes in the configured window, the same codes the tabular features see
    cond = pl.col("in_main_graph") & ~pl.col(f"masked_{target}")
    if window:
        cond = cond & pl.col(window)
    seeds_by_row = {k: grp["category"].to_list() for k, grp in
                    row_codes.filter(cond).select(*KEYS, "category").group_by(KEYS)}
    out = {"person_id": [], "index_date": [], "target": [], **{c: [] for c in PROX_COLS}}
    for r in rows_t.select(*KEYS).iter_rows(named=True):   # a row without seed codes gets zero mass, zero share and the cap
        seeds = sorted(c for c in seeds_by_row.get((r["person_id"], r["index_date"]), []) if c in idx)
        si = [idx[c] for c in seeds]
        out["person_id"].append(r["person_id"]); out["index_date"].append(r["index_date"]); out["target"].append(target)
        out["prox_ppr_u"].append(core_mass(P_u, si, core_idx))
        out["prox_ppr_d"].append(core_mass(P_d, si, core_idx))
        out["prox_adj_share"].append(adjacent_share(g_u, seeds, core_set))
        out["prox_min_dist"].append(float(min_distance(g_u, seeds, core_set, cap)))
    df = pl.DataFrame(out, schema=contract.SCHEMAS["proximity"])
    return contract.validate(df, "proximity")


def attach(tables: dict[str, pl.DataFrame], prox: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Left-join the proximity columns onto each split's tabular table on (person_id, index_date, target); any row
    without a proximity record is a contract error (never a silent null feature)."""
    contract.validate(prox, "proximity")
    out = {}
    for split, table in tables.items():
        joined = table.join(prox.select(*KEYS, "target", *PROX_COLS), on=[*KEYS, "target"], how="left")
        missing = int(joined[PROX_COLS[0]].null_count())
        if missing:
            raise contract.ContractError(f"{missing} rows of the {split} table have no proximity record")
        out[split] = joined
    return out


SUMMARY_COLS = ["target", "n_rows", "n_core_members", "share_no_seed", "mean_prox_ppr_u", "mean_prox_ppr_d", "mean_prox_adj_share", "mean_prox_min_dist"]


def summary(df: pl.DataFrame, target: str, n_core: int) -> pl.DataFrame:
    """One aggregate row per target for the artifact tree (no patient-level values)."""
    row = {"target": target, "n_rows": df.height, "n_core_members": int(n_core),
           "share_no_seed": float((df["prox_ppr_u"] == 0).mean()) if df.height else float("nan")}
    for c in PROX_COLS:
        row[f"mean_{c}"] = float(df[c].mean()) if df.height else float("nan")
    return pl.DataFrame([row]).select(SUMMARY_COLS)
