import numpy as np
import polars as pl
import pytest

from bridgegnn import inputs, rows
from bridgegnn.eval import strata
from tests.test_eval_report import make_preds, make_rows

CFG = {"task": {"definition": "core", "horizon_months": 12, "exclude_censored": True},
       "windows": {"lookback_days": [365, 1095, 0], "primary_lookback": 1095, "era_start": "2015-10-01",
                   "recent_days": 90, "visit_window_days": 365},
       "masking": {"input_exclusion": ["core", "chapter_block"]}}
COLUMNS = ["run_id", "baseline", "target", "stratum", "level", "seed", "n", "pos", "n_seeds_a", "n_seeds_b",
           "d_auroc", "d_auroc_lo", "d_auroc_hi", "d_auprc", "d_auprc_lo", "d_auprc_hi"]


@pytest.fixture(scope="module")
def built(synth):
    labels = inputs.task_labels(synth.labels, CFG)
    idx_rows = labels.select("person_id", "index_date").unique()
    masks = rows.mask_sets(synth.target_defs, CFG)
    rc = rows.build_row_codes(idx_rows, synth.codes_long, synth.nodes, masks, CFG)
    r = rows.build_rows(labels, rc, synth.visits, synth.demo, synth.codes_long, CFG)
    rng = np.random.default_rng(5)
    nodes = synth.nodes.select("category").with_columns(pl.Series("prevalence", rng.uniform(0.005, 0.3, size=synth.nodes.height)))
    return {"rows": r, "rc": rc, "nodes": nodes}


def test_row_flags_levels_and_thresholds(built):
    f = strata.row_flags(built["rows"], built["rc"], built["nodes"], sparse_max_codes=9, rare_prevalence=0.05)
    assert f.columns == ["person_id", "index_date", "target", "sparse_history", "rare_code"]
    assert f.height == built["rows"].height
    assert set(f["sparse_history"].unique()) <= {"lt10", "ge10"} and set(f["rare_code"].unique()) <= {"rare", "none"}
    joined = built["rows"].join(f, on=["person_id", "index_date", "target"])
    assert ((joined["n_codes_lb1095"] <= 9) == (joined["sparse_history"] == "lt10")).all()
    everything_rare = strata.row_flags(built["rows"], built["rc"], built["nodes"], 9, 1.01).join(built["rows"], on=["person_id", "index_date", "target"])
    assert (everything_rare.filter(pl.col("n_codes_lb1095") > 0)["rare_code"] == "rare").all()
    assert (everything_rare.filter(pl.col("n_codes_lb1095") == 0)["rare_code"] == "none").all()
    nothing_rare = strata.row_flags(built["rows"], built["rc"], built["nodes"], 9, 0.0)
    assert (nothing_rare["rare_code"] == "none").all()


def test_paired_by_stratum_schema_and_small_stratum_is_null():
    preds = pl.concat([make_preds("G-sage", "sage", [0, 1], seed=0), make_preds("B-cov_lr", "cov_lr", [0], seed=1)])
    flags = make_rows(preds).select("person_id", "index_date", "target").with_columns(
        pl.lit("lt10").alias("sparse_history"), pl.lit("none").alias("rare_code"))
    out = strata.paired_by_stratum(preds, flags, [("G-sage", "B-cov_lr")], ["sparse_history", "rare_code"], 20, 0, min_pos=3)
    assert out.columns == COLUMNS
    assert (out["seed"] == -1).all()
    # every level is emitted so the LaTeX keys always exist; a level absent from the rows has n = 0 and null deltas
    assert out.select("stratum", "level").rows() == [("sparse_history", "lt10"), ("sparse_history", "ge10"), ("rare_code", "rare"), ("rare_code", "none")]
    filled = out.filter(pl.col("n") > 0)
    assert filled["level"].to_list() == ["lt10", "none"]
    assert filled["n_seeds_a"].to_list() == [2, 2] and filled["n_seeds_b"].to_list() == [1, 1]
    assert filled["d_auroc"].is_finite().all() and (filled["d_auroc_lo"] <= filled["d_auroc_hi"]).all()
    absent = out.filter(pl.col("n") == 0)
    assert absent["level"].to_list() == ["ge10", "rare"] and absent["d_auroc"].is_null().all() and absent["n_seeds_a"].is_null().all()
    big = strata.paired_by_stratum(preds, flags, [("G-sage", "B-cov_lr")], ["sparse_history"], 20, 0, min_pos=10_000)
    assert big.columns == COLUMNS and big["d_auroc"].is_null().all() and big["n"][0] > 0 and big["pos"][0] > 0


def test_paired_by_stratum_skips_pairs_without_predictions():
    preds = make_preds("G-sage", "sage", [0], seed=0)
    flags = make_rows(preds).select("person_id", "index_date", "target").with_columns(
        pl.lit("ge10").alias("sparse_history"), pl.lit("rare").alias("rare_code"))
    out = strata.paired_by_stratum(preds, flags, [("G-sage", "B-missing")], ["sparse_history"], 20, 0, min_pos=1)
    assert out.height == 0 and out.columns == COLUMNS
