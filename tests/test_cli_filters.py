from datetime import date

import polars as pl

from bridgegnn.gnn import data


def _rows():
    return pl.DataFrame({"person_id": pl.Series([1, 2, 3, 4, 5, 6], dtype=pl.Int64),
                         "index_date": [date(2018, 4, 1), date(2019, 12, 31), date(2020, 1, 1), date(2020, 6, 30), date(2020, 7, 1), date(2021, 3, 1)],
                         "split": ["train", "val", "train", "test", "test", "test"]})


def test_index_window_filters_dev_and_test_rows():
    out = data.filter_rows(_rows(), index_from="2020-01-01", index_to=None, test_index_from=None)
    assert out["person_id"].to_list() == [3, 4, 5, 6]
    out = data.filter_rows(_rows(), index_from=None, index_to="2019-12-31", test_index_from=None)
    assert out["person_id"].to_list() == [1, 2]


def test_backtest_windows_leave_no_early_test_row():
    out = data.filter_rows(_rows(), index_from=None, index_to="2019-12-31", test_index_from="2020-07-01")
    dev = out.filter(pl.col("split") != "test"); test = out.filter(pl.col("split") == "test")
    assert dev["person_id"].to_list() == [1, 2]
    assert test["person_id"].to_list() == [5, 6] and (test["index_date"] >= date(2020, 7, 1)).all()


def test_no_filters_is_identity():
    assert data.filter_rows(_rows(), None, None, None).height == 6


def _dry_run(argv):
    """scripts/06_gnn.py --dry-run against the configured Project 1 tree; skipped when that tree is absent."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    import pytest

    from bridgegnn import config

    cfg = config.load()
    if not (config.p1_outputs(cfg) / "graph_main.graphml").exists():
        pytest.skip("Project 1 outputs not available")
    script = Path(__file__).resolve().parents[1] / "scripts" / "06_gnn.py"
    proc = subprocess.run([sys.executable, str(script), *argv, "--dry-run"], capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def test_anchor_core_dry_run_adds_one_input_dim_and_rejects_hetero():
    import json

    base_argv = ["--run-id", "t", "--target", "mental_health", "--arch", "sage"]
    code, out, _ = _dry_run(base_argv)
    assert code == 0
    base = json.loads(out)
    code, out, _ = _dry_run([*base_argv, "--anchor", "core"])
    assert code == 0
    anc = json.loads(out)
    assert anc["model_kwargs"]["in_dim"] == base["model_kwargs"]["in_dim"] + 1
    assert anc["model_kwargs"]["anchor_col"] == base["model_kwargs"]["in_dim"]
    assert base["model_kwargs"].get("anchor_col", -1) == -1 and base["flags"].get("anchor", "none") == "none"
    assert anc["flags"]["anchor"] == "core" and anc["flags"]["n_anchors"] == 10
    code, _, err = _dry_run(["--run-id", "t", "--target", "mental_health", "--arch", "hetero", "--anchor", "core"])
    assert code != 0 and "anchor" in err
