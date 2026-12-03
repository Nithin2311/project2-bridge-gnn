"""Within-stratum seed-mean paired deltas from existing predictions (step 08s; docs/REVISION-DESIGN.md 6.3).

Two binary strata defined on the rows, never on the predictions: sparse history (few unmasked graph codes in the
window) and rare code (the row carries a code of low development prevalence). For every (run, reference, target,
stratum, level) the seed-mean paired bootstrap of `metrics.paired_delta_seeds` runs on that stratum's test rows;
strata with too few positives keep their counts and get null deltas.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from . import metrics

KEYS = ["person_id", "index_date"]
STRATA = ["sparse_history", "rare_code"]
POOLED_SEED = -1
COLUMNS = ["run_id", "baseline", "target", "stratum", "level", "seed", "n", "pos", "n_seeds_a", "n_seeds_b",
           "d_auroc", "d_auroc_lo", "d_auroc_hi", "d_auprc", "d_auprc_lo", "d_auprc_hi"]
SCHEMA = {"run_id": pl.Utf8, "baseline": pl.Utf8, "target": pl.Utf8, "stratum": pl.Utf8, "level": pl.Utf8, "seed": pl.Int64,
          "n": pl.Int64, "pos": pl.Int64, "n_seeds_a": pl.Int64, "n_seeds_b": pl.Int64,
          "d_auroc": pl.Float64, "d_auroc_lo": pl.Float64, "d_auroc_hi": pl.Float64,
          "d_auprc": pl.Float64, "d_auprc_lo": pl.Float64, "d_auprc_hi": pl.Float64}


def levels(stratum: str, sparse_max_codes: int = 9) -> tuple[str, str]:
    """Level labels of `stratum`: lt10/ge10 for sparse_history (default sparse_max_codes = 9) or rare/none for rare_code."""
    if stratum == "sparse_history":
        return f"lt{sparse_max_codes + 1}", f"ge{sparse_max_codes + 1}"
    if stratum == "rare_code":
        return "rare", "none"
    raise ValueError(f"unknown stratum {stratum!r}")


def row_flags(rows: pl.DataFrame, row_codes: pl.DataFrame, nodes: pl.DataFrame, sparse_max_codes: int, rare_prevalence: float,
              window_col: str = "in_lb1095") -> pl.DataFrame:
    """person_id, index_date, target, sparse_history, rare_code for every row of `rows`."""
    # Rare codes: development prevalence below rare_prevalence in nodes.csv (eval.strata in config/p2.yaml).
    rare = nodes.filter(pl.col("prevalence") < rare_prevalence)["category"].to_list()
    lo, hi = levels("sparse_history", sparse_max_codes)
    out = []
    for t in sorted(rows["target"].unique().to_list()):
        r = rows.filter(pl.col("target") == t).select(*KEYS, "target", "n_codes_lb1095")
        # A rare code counts only where this target's model could see it: main graph, unmasked, inside the window.
        carriers = (row_codes.filter(pl.col("in_main_graph") & ~pl.col(f"masked_{t}") & pl.col(window_col) & pl.col("category").is_in(rare))
                    .select(*KEYS).unique().with_columns(pl.lit(True).alias("_rare")))
        # Sparse history: at most sparse_max_codes unmasked graph codes in the 1,095-day window (n_codes_lb1095).
        r = r.join(carriers, on=KEYS, how="left").with_columns(
            pl.when(pl.col("n_codes_lb1095") <= sparse_max_codes).then(pl.lit(lo)).otherwise(pl.lit(hi)).alias("sparse_history"),
            pl.when(pl.col("_rare").fill_null(False)).then(pl.lit("rare")).otherwise(pl.lit("none")).alias("rare_code"))
        out.append(r.select(*KEYS, "target", "sparse_history", "rare_code"))
    return pl.concat(out) if out else pl.DataFrame(schema={"person_id": pl.Int64, "index_date": pl.Date, "target": pl.Utf8,
                                                           "sparse_history": pl.Utf8, "rare_code": pl.Utf8})


def _pooled(test: pl.DataFrame, run_id: str, target: str, extra: list[str]) -> pl.DataFrame:
    """One row per test row with the per-seed probabilities as a list (sorted by seed), the label and the stratum columns."""
    sub = test.filter((pl.col("run_id") == run_id) & (pl.col("target") == target))
    return sub.sort("seed").group_by(KEYS).agg(pl.col("p").alias("ps"), pl.col("y").first(), *[pl.col(c).first() for c in extra])


def paired_by_stratum(preds: pl.DataFrame, flags: pl.DataFrame, pairs: list[tuple[str, str]], strata: list[str],
                      n_bootstrap: int, seed: int, min_pos: int, sparse_max_codes: int = 9) -> pl.DataFrame:
    """Seed-mean paired deltas per (run, reference, target, stratum, level) on test rows labelled by row_flags. Every row
    is a seed == -1 pooled row; a level with fewer than min_pos positives or no negatives keeps n and pos, deltas null."""
    # Test rows only, each with its sparse_history and rare_code level.
    test = preds.filter(pl.col("split") == "test").join(flags, on=[*KEYS, "target"], how="inner")
    present = set(test["run_id"].unique().to_list())
    rows_out = []
    for run_id, ref in pairs:
        if run_id not in present or ref not in present:   # a pairing is skipped while either run has no predictions
            continue
        for target in sorted(test.filter(pl.col("run_id") == run_id)["target"].unique().to_list()):
            # The stratum columns travel with the run's frame; the reference adds its per-seed probabilities and label.
            a = _pooled(test, run_id, target, strata)
            b = _pooled(test, ref, target, [])
            if a.height == 0 or b.height == 0:
                continue
            m = a.join(b.select(*KEYS, pl.col("ps").alias("ps_b"), pl.col("y").alias("y_b")), on=KEYS, how="inner")
            if m.height == 0:
                continue
            if (m["y"] != m["y_b"]).any():
                raise ValueError(f"labels differ between {run_id} and {ref} on shared rows ({target})")
            for s in strata:
                for level in levels(s, sparse_max_codes):   # every level gets a row, even an empty one
                    sub = m.filter(pl.col(s) == level)
                    y = sub["y"].to_numpy().astype(int)
                    n, pos = len(y), int(y.sum())
                    row = {"run_id": run_id, "baseline": ref, "target": target, "stratum": s, "level": level, "seed": POOLED_SEED,
                           "n": n, "pos": pos, "n_seeds_a": None, "n_seeds_b": None,
                           "d_auroc": None, "d_auroc_lo": None, "d_auroc_hi": None, "d_auprc": None, "d_auprc_lo": None, "d_auprc_hi": None}
                    if n > 0:
                        PA = np.array(sub["ps"].to_list(), dtype=float)   # rows x seeds
                        PB = np.array(sub["ps_b"].to_list(), dtype=float)
                        row["n_seeds_a"], row["n_seeds_b"] = int(PA.shape[1]), int(PB.shape[1])
                        if pos >= min_pos and n - pos >= 1:   # eval.min_stratum_pos guard: otherwise counts only
                            row.update(metrics.paired_delta_seeds(y, PA, PB, sub["person_id"].to_numpy(), n_bootstrap, seed))
                    rows_out.append(row)
    return pl.DataFrame(rows_out, schema=SCHEMA) if rows_out else pl.DataFrame(schema=SCHEMA)
