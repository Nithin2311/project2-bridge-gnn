from datetime import date

import networkx as nx
import numpy as np
import polars as pl
import pytest

from bridgegnn import contract, inputs, proximity, rows
from bridgegnn.contract import TARGETS

CFG = {"task": {"definition": "core", "horizon_months": 12, "exclude_censored": True},
       "windows": {"lookback_days": [365, 1095, 0], "primary_lookback": 1095, "era_start": "2015-10-01",
                   "recent_days": 90, "visit_window_days": 365},
       "masking": {"input_exclusion": ["core", "chapter_block"]},
       "proximity": {"damping": 0.85, "dist_cap": 5, "lookback": 1095}}


def path_graph():
    g = nx.path_graph(["a", "b", "c", "d"])
    nx.set_edge_attributes(g, 1.0, "weight")
    return g


def test_ppr_matrix_is_linear_in_personalisation():
    g = path_graph()
    order = list(g)
    P = proximity.ppr_matrix(g, order, damping=0.85)
    direct = nx.pagerank(g, alpha=0.85, personalization={"a": 0.5, "c": 0.5}, weight="weight")
    expected = np.array([direct[n] for n in order])
    assert np.allclose(P[[0, 2]].mean(axis=0), expected, atol=1e-6)
    assert P.shape == (4, 4) and np.allclose(P.sum(axis=1), 1.0, atol=1e-6)


def test_ppr_matrix_zero_row_for_node_absent_from_graph():
    P = proximity.ppr_matrix(path_graph(), ["a", "zz"], damping=0.85)
    assert P.shape == (2, 2) and P[1].sum() == 0.0


def test_core_mass_adjacent_share_min_distance():
    g = path_graph()
    core = {"d"}
    P = proximity.ppr_matrix(g, list(g), 0.85)
    assert proximity.core_mass(P, [0], [3]) == pytest.approx(P[0, 3])
    assert proximity.core_mass(P, [], [3]) == 0.0
    assert proximity.adjacent_share(g, ["a", "c"], core) == 0.5
    assert proximity.adjacent_share(g, [], core) == 0.0
    assert proximity.min_distance(g, ["a", "c"], core, cap=5) == 1
    assert proximity.min_distance(g, [], core, cap=5) == 5
    g.remove_edge("c", "d")
    assert proximity.min_distance(g, ["a"], core, cap=5) == 5


@pytest.fixture(scope="module")
def built(synth):
    labels = inputs.task_labels(synth.labels, CFG)
    idx_rows = labels.select("person_id", "index_date").unique()
    masks = rows.mask_sets(synth.target_defs, CFG)
    rc = rows.build_row_codes(idx_rows, synth.codes_long, synth.nodes, masks, CFG)
    r = rows.build_rows(labels, rc, synth.visits, synth.demo, synth.codes_long, CFG)
    return {"rows": r, "rc": rc, "g_u": synth.graph, "g_d": synth.graph.to_directed()}


def test_row_features_shape_and_ranges(built, synth):
    t = "mental_health"
    core = proximity.core_members(synth.target_defs, t)
    assert set(core) == synth.targets["core"][t]
    rows_t = built["rows"].filter(pl.col("target") == t)
    df = proximity.row_features(rows_t, built["rc"], t, built["g_u"], built["g_d"], core, CFG)
    contract.validate(df, "proximity")
    assert df.height == rows_t.height and df.columns[3:] == proximity.PROX_COLS
    assert (df["target"] == t).all()
    assert df["prox_min_dist"].max() <= 5 and (df["prox_ppr_u"] >= 0).all() and (df["prox_adj_share"] <= 1).all()
    assert (df["prox_ppr_u"] > 0).any()


def test_row_features_empty_row_gets_zero_mass_and_cap():
    g = path_graph()
    rows_t = pl.DataFrame({"person_id": pl.Series([1, 2], dtype=pl.Int64), "index_date": [date(2018, 1, 1)] * 2, "target": ["t"] * 2})
    rc = pl.DataFrame({"person_id": pl.Series([2], dtype=pl.Int64), "index_date": [date(2018, 1, 1)], "category": ["a"],
                       "in_main_graph": [True], "masked_t": [False], "in_lb1095": [True]})
    df = proximity.row_features(rows_t, rc, "t", g, g.to_directed(), ["d"], CFG).sort("person_id")
    assert df.height == 2
    empty = df.row(0, named=True)
    assert empty["prox_ppr_u"] == 0.0 and empty["prox_ppr_d"] == 0.0 and empty["prox_adj_share"] == 0.0 and empty["prox_min_dist"] == 5.0
    seeded = df.row(1, named=True)
    assert seeded["prox_ppr_u"] > 0 and seeded["prox_min_dist"] == 3.0 and seeded["prox_adj_share"] == 0.0


def test_core_codes_are_never_seeds():
    g = path_graph()
    rows_t = pl.DataFrame({"person_id": pl.Series([1], dtype=pl.Int64), "index_date": [date(2018, 1, 1)], "target": ["t"]})
    rc = pl.DataFrame({"person_id": pl.Series([1, 1], dtype=pl.Int64), "index_date": [date(2018, 1, 1)] * 2, "category": ["d", "c"],
                       "in_main_graph": [True, True], "masked_t": [True, False], "in_lb1095": [True, False]})
    # d is a masked core member and c is outside the window: no seed survives
    df = proximity.row_features(rows_t, rc, "t", g, g.to_directed(), ["d"], CFG)
    assert df["prox_ppr_u"][0] == 0.0 and df["prox_min_dist"][0] == 5.0


def test_contract_prefix_accepts_prox():
    assert "prox_" in contract.FEATURE_PREFIXES


def test_attach_joins_and_raises_on_missing_row():
    tables = {"train": pl.DataFrame({"person_id": pl.Series([1, 2], dtype=pl.Int64), "index_date": [date(2018, 1, 1)] * 2,
                                     "target": ["mental_health"] * 2, "split": ["train"] * 2, "positive": [False, True]})}
    prox = pl.DataFrame({"person_id": pl.Series([1], dtype=pl.Int64), "index_date": [date(2018, 1, 1)], "target": ["mental_health"],
                         "prox_ppr_u": [0.1], "prox_ppr_d": [0.0], "prox_adj_share": [1.0], "prox_min_dist": [1.0]})
    with pytest.raises(contract.ContractError, match="train"):
        proximity.attach(tables, prox)
    full = pl.concat([prox, prox.with_columns(pl.lit(2, dtype=pl.Int64).alias("person_id"))])
    out = proximity.attach(tables, full)
    assert out["train"].columns[-4:] == proximity.PROX_COLS and out["train"].height == 2
    assert out["train"].sort("person_id")["prox_ppr_u"].to_list() == [0.1, 0.1]


def test_directed_ppr_with_dangling_nodes_is_mean_of_single_seed_masses_not_uniform_personalisation():
    """On a digraph with dangling nodes networkx returns each run's dangling mass to its own personalisation vector, so the
    mean of single-seed vectors is NOT the uniform-personalisation run. The feature is defined as that mean (docstring)."""
    g = nx.DiGraph([("a", "b"), ("b", "c"), ("c", "d")])
    nx.set_edge_attributes(g, 1.0, "weight")
    order = ["a", "b", "c", "d"]
    P = proximity.ppr_matrix(g, order, damping=0.85)
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-6)
    mean_of_single = np.mean([P[0, 3], P[2, 3]])
    assert proximity.core_mass(P, [0, 2], [3]) == pytest.approx(mean_of_single)
    uniform = nx.pagerank(g, alpha=0.85, personalization={"a": 0.5, "c": 0.5}, weight="weight")["d"]
    assert abs(uniform - mean_of_single) > 1e-4      # the two definitions differ here; the code uses the mean


def test_summary_table_aggregates_only():
    df = pl.DataFrame({"person_id": pl.Series([1, 2, 3], dtype=pl.Int64), "index_date": [date(2018, 1, 1)] * 3, "target": ["t"] * 3,
                       "prox_ppr_u": [0.0, 0.2, 0.4], "prox_ppr_d": [0.0, 0.1, 0.1], "prox_adj_share": [0.0, 1.0, 0.5], "prox_min_dist": [5.0, 1.0, 2.0]})
    s = proximity.summary(df, "t", n_core=7)
    assert s.columns == ["target", "n_rows", "n_core_members", "share_no_seed", "mean_prox_ppr_u", "mean_prox_ppr_d", "mean_prox_adj_share", "mean_prox_min_dist"]
    r = s.row(0, named=True)
    assert r["n_rows"] == 3 and r["n_core_members"] == 7 and r["share_no_seed"] == pytest.approx(1 / 3)
    assert r["mean_prox_ppr_u"] == pytest.approx(0.2) and r["mean_prox_min_dist"] == pytest.approx(8 / 3)
    assert "person_id" not in s.columns
