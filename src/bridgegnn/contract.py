"""The data contract: schemas of every file that crosses between steps and people.

Validate on write and on read. See docs/DATA-CONTRACT.md for the prose version.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

TARGETS = ["cardiometabolic", "cancer_metastatic", "cancer_hematologic", "mental_health"]

SCHEMAS: dict[str, dict[str, pl.DataType]] = {
    "rows": {   # one landmark row per (patient, index date, target); counts exclude the codes masked for the target
        "person_id": pl.Int64, "index_date": pl.Date, "target": pl.Utf8, "split": pl.Utf8,
        "positive": pl.Boolean, "days_to_event": pl.Int64,
        "age_at_index": pl.Float64, "sex": pl.Utf8, "index_year": pl.Int32, "days_since_first_dx": pl.Int32,
        "n_codes_lb365": pl.Int32, "n_codes_lb1095": pl.Int32, "n_codes_lball": pl.Int32,
        "n_rows_lb1095": pl.Int32, "n_visit_days_365": pl.Int32,
    },
    "row_codes": {   # one row per (patient, index date, category) recorded on or before the index; shared by all targets
        "person_id": pl.Int64, "index_date": pl.Date, "category": pl.Utf8,
        "first_date": pl.Date, "last_date": pl.Date,
        "days_since_first": pl.Int32, "days_since_last": pl.Int32,
        "n_rec_lb365": pl.Int32, "n_rec_lb1095": pl.Int32, "n_rec_all": pl.Int32,
        "in_lb365": pl.Boolean, "in_lb1095": pl.Boolean, "in_main_graph": pl.Boolean,
        **{f"masked_{t}": pl.Boolean for t in TARGETS},   # core or chapter-block code: excluded from that target's inputs
    },
    "node_index": {"category": pl.Utf8, "idx": pl.Int32},
    "edges_directed": {
        "src": pl.Utf8, "dst": pl.Utf8, "n_fwd": pl.Int32, "n_rev": pl.Int32, "n_tie": pl.Int32,
        "share": pl.Float64, "p_binom": pl.Float64, "q_bh": pl.Float64, "phi": pl.Float64,
    },
    "tabular": {   # base columns only; feature columns are checked by prefix (FEATURE_PREFIXES)
        "person_id": pl.Int64, "index_date": pl.Date, "target": pl.Utf8, "split": pl.Utf8, "positive": pl.Boolean,
    },
    "proximity": {   # step 02b: per-row proximity of the masked code set to the target core (docs/REVISION-DESIGN.md 6.1)
        "person_id": pl.Int64, "index_date": pl.Date, "target": pl.Utf8,
        "prox_ppr_u": pl.Float64, "prox_ppr_d": pl.Float64, "prox_adj_share": pl.Float64, "prox_min_dist": pl.Float64,
    },
    "predictions": {   # development rows carry out-of-fold predictions, test rows the refit model's
        "run_id": pl.Utf8, "model": pl.Utf8, "target": pl.Utf8, "seed": pl.Int32,
        "person_id": pl.Int64, "index_date": pl.Date, "split": pl.Utf8, "y": pl.Boolean, "p": pl.Float64,
    },
    "results": {
        "run_id": pl.Utf8, "family": pl.Utf8, "model": pl.Utf8, "target": pl.Utf8, "seed": pl.Int32,
        "layer": pl.Utf8, "features": pl.Utf8, "params_json": pl.Utf8,
        "dev_oof_auprc": pl.Float64, "test_auroc": pl.Float64, "test_auprc": pl.Float64, "test_brier": pl.Float64,
        "n_test_rows": pl.Int32, "n_test_pos": pl.Int32,
    },
}

EXTRA_COLUMNS_ALLOWED = {"tabular"}   # the only contract whose files may carry columns beyond the schema
FEATURE_PREFIXES = ("c_", "all_", "demo_", "util_", "temp_", "bridge_", "pool_mean_", "pool_max_", "prox_")


class ContractError(ValueError):
    """A frame or file that breaks the data contract (schema, split membership, or a missing joined record)."""
    pass


def validate(df: pl.DataFrame, name: str) -> pl.DataFrame:
    """Return `df` unchanged when it matches SCHEMAS[name] (every column present with its exact dtype, no extras outside
    `tabular`); otherwise raise ContractError listing every problem at once."""
    if name not in SCHEMAS:
        raise ContractError(f"unknown contract {name!r}; known: {sorted(SCHEMAS)}")
    sch = SCHEMAS[name]
    problems = []
    missing = [c for c in sch if c not in df.columns]
    if missing:
        problems.append(f"missing columns: {missing}")
    for c, t in sch.items():
        if c in df.columns and df.schema[c] != t:
            problems.append(f"column {c!r} has dtype {df.schema[c]}, expected {t}")
    extra = [c for c in df.columns if c not in sch]
    if extra and name not in EXTRA_COLUMNS_ALLOWED:
        problems.append(f"unexpected columns: {extra}")
    if extra and name == "tabular":
        bad = [c for c in extra if not c.startswith(FEATURE_PREFIXES)]
        if bad:
            problems.append(f"tabular feature columns must start with one of {FEATURE_PREFIXES}: {bad}")
    if problems:
        raise ContractError(f"{name}: " + "; ".join(problems))
    return df


def write(df: pl.DataFrame, path: Path | str, name: str) -> Path:
    """Validate `df` against contract `name`, then write it to `path` (.parquet or .csv); returns the path."""
    path = Path(path)
    validate(df, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        df.write_parquet(path)
    elif path.suffix == ".csv":
        df.write_csv(path)
    else:
        raise ContractError(f"unsupported suffix {path.suffix!r} for {path}")
    return path


def read(path: Path | str, name: str) -> pl.DataFrame:
    """Read a .parquet or .csv file written by write() and validate it against contract `name`."""
    path = Path(path)
    if path.suffix == ".parquet":
        df = pl.read_parquet(path)
    elif path.suffix == ".csv":
        # a CSV stores no dtypes, so the schema's are imposed at parse time (Int32 counts would otherwise read as Int64)
        df = pl.read_csv(path, schema_overrides=SCHEMAS[name], try_parse_dates=True)
    else:
        raise ContractError(f"unsupported suffix {path.suffix!r} for {path}")
    return validate(df, name)
