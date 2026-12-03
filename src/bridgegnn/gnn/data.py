"""Per-row patient subgraphs as plain numpy Examples (no torch here; see models.to_pyg).

A row's node set = its codes in the lookback window that are main-graph nodes, not masked for the target and
not in `drop_codes`; optionally plus 1-hop layer neighbours as context nodes. Node features = selected static
columns of the node matrix, optional per-row temporal columns, and two flags (is_virtual, is_context). Edges =
the induced subgraph on the chosen layer. A row with no nodes left gets one virtual node.

With `Options.anchors` (step 06 `--anchor core`, post hoc experiment B7) the target core's nodes are appended to
every row after the patient nodes, a third flag `is_anchor` marks them, their TEMP columns are zero, and the induced
subgraph includes code-anchor and anchor-anchor edges; the virtual row keeps its virtual node before the anchors.
Without anchors nothing changes: two flags, same arrays as before.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, replace

import networkx as nx
import numpy as np
import polars as pl

FEATURE_GROUPS = ["CODE", "DEMO", "UTIL", "TEMP", "STRUCT", "BRIDGE"]
STATIC_FOR = {"STRUCT": ["STRUCT", "CHAPTER", "COMMUNITY"], "BRIDGE": ["BRIDGE"]}
DEMO_NAMES = ["demo_age", "demo_female"]
UTIL_NAMES = ["util_n_codes", "util_n_rows", "util_n_visit_days", "util_days_since_first_dx", "util_index_year"]
# util_n_codes = unmasked main-graph codes in the ACTIVE lookback window; util_n_rows = records in the 1,095-day window
# (the contract's single utilisation proxy); both exclude dropped codes.
UNSCALED = {"demo_female"}
N_TEMP = 3
N_FLAGS = 2
ANCHOR_FLAG = "is_anchor"


@dataclass
class Options:
    layer: str
    features: list[str]
    lookback: int
    expand: bool
    weighted: bool
    drop_codes: set[str]
    directed: bool
    symmetrise: bool
    anchors: tuple[str, ...] = ()


@dataclass
class Example:
    x: np.ndarray
    edge_index: np.ndarray
    edge_weight: np.ndarray
    node_ids: np.ndarray
    cov: np.ndarray
    y: int
    person_id: int
    index_date: dt.date
    split: str


def covariate_names(features: list[str]) -> list[str]:
    """Names of the row covariates for the readout head, in the order build_examples fills them: DEMO (age, sex), then
    UTIL (five utilisation measures); empty when neither group is selected."""
    names: list[str] = []
    if "DEMO" in features:
        names += DEMO_NAMES
    if "UTIL" in features:
        names += UTIL_NAMES
    return names


def static_columns(groups: dict[str, list[str]], features: list[str]) -> list[int]:
    """Indices into X selected BY NAME through groups['node_columns'] (never by position)."""
    cols = groups["node_columns"]
    pos = {c: i for i, c in enumerate(cols)}
    wanted = []
    # Only STRUCT and BRIDGE own static node columns; CODE, TEMP, DEMO and UTIL enter the model elsewhere.
    for f in features:
        for gname in STATIC_FOR.get(f, []):
            for c in groups.get(gname, []):
                wanted.append(pos[c])
    return wanted


def feature_columns(groups: dict, features: list[str], anchors: bool = False) -> dict:
    """Column layout of the node input x for the selected feature groups: static column indices, whether TEMP is on, the
    flag names and the widths step 06 sums into in_dim; `groups` is the column-group map nodefeat returns with X."""
    static = static_columns(groups, features)
    # is_anchor is appended last, so its column is in_dim - 1 (the model's anchor_col in step 06).
    flags = ["is_virtual", "is_context"] + ([ANCHOR_FLAG] if anchors else [])
    return {"static_cols": static, "temp": "TEMP" in features, "flags": flags,
            "n_static": len(static), "n_temp": N_TEMP if "TEMP" in features else 0}


def _window_filter(lookback: int) -> pl.Expr:
    """Polars predicate on row_codes for the active lookback: the 365- or 1,095-day window flag, or every code when 0."""
    if lookback == 365:
        return pl.col("in_lb365")
    if lookback == 1095:
        return pl.col("in_lb1095")
    return pl.lit(True)


def build_examples(rows_t: pl.DataFrame, row_codes: pl.DataFrame, target: str, node_index: pl.DataFrame,
                   X: np.ndarray, groups: dict, g_layer: nx.Graph | nx.DiGraph, opts: Options, cfg: dict) -> list[Example]:
    """One Example per row of `rows_t`: node matrix x, induced edges on `g_layer`, node ids for the embedding, covariates and label.
    Every mask and window decision for the GNN inputs happens here; models.to_pyg only converts the arrays to tensors."""
    cat2idx = dict(zip(node_index["category"].to_list(), node_index["idx"].to_list()))   # category -> row of X
    fc = feature_columns(groups, opts.features, anchors=bool(opts.anchors))
    n_flags = len(fc["flags"])
    Xs = X[:, fc["static_cols"]].astype(np.float32) if fc["static_cols"] else np.zeros((X.shape[0], 0), np.float32)
    use_temp = fc["temp"]
    recent = int(cfg["windows"]["recent_days"])
    cov_names = covariate_names(opts.features)
    drop = set(opts.drop_codes)

    # Input masking: a row never sees the target's core codes or its chapter block (masked_<target>), nor codes outside
    # the 496-node main graph. The lookback window is applied afterwards so the dropped-code counts stay window-independent.
    masked_set = set(row_codes.filter(pl.col(f"masked_{target}"))["category"].to_list())
    eligible = row_codes.filter(pl.col("in_main_graph") & ~pl.col(f"masked_{target}")).select(
        "person_id", "index_date", "category", "days_since_last", "days_since_first", "in_lb365", "in_lb1095", "n_rec_lb1095")
    dropped_counts = {}
    if drop:
        # counted BEFORE the window filter so every UTIL count can be corrected whatever the active lookback
        d = eligible.filter(pl.col("category").is_in(list(drop)))
        dc = d.group_by("person_id", "index_date").agg(pl.col("in_lb365").sum().alias("d365"), pl.col("in_lb1095").sum().alias("d1095"),
                                                       pl.len().alias("dall"), pl.col("n_rec_lb1095").sum().alias("drows"))
        dropped_counts = {(r["person_id"], r["index_date"]): r for r in dc.iter_rows(named=True)}
        eligible = eligible.filter(~pl.col("category").is_in(list(drop)))
    rc = eligible.filter(_window_filter(opts.lookback))
    per_row = {(k[0], k[1]): grp for k, grp in rc.group_by("person_id", "index_date")}
    excluded_from_context = masked_set | drop
    n_codes_col = {365: "n_codes_lb365", 1095: "n_codes_lb1095", 0: "n_codes_lball"}[opts.lookback]
    d_col = {365: "d365", 1095: "d1095", 0: "dall"}[opts.lookback]

    def nbrs(u: str) -> set[str]:
        if opts.directed:
            return set(g_layer.successors(u)) | set(g_layer.predecessors(u))
        return set(g_layer.neighbors(u))

    def edges_for(node_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
        pos = {c: i for i, c in enumerate(node_list)}
        src, dst, w = [], [], []
        seen = set()
        for u in node_list:
            if u not in g_layer:
                continue
            outs = g_layer.successors(u) if opts.directed else g_layer.neighbors(u)
            for v in outs:
                if v not in pos or u == v:
                    continue
                wt = float(g_layer[u][v].get("weight", 1.0)) if opts.weighted else 1.0
                pairs = [(u, v)] if opts.directed else [(u, v), (v, u)]
                if opts.directed and opts.symmetrise:
                    pairs.append((v, u))
                for a, b in pairs:
                    if (a, b) in seen:
                        continue
                    seen.add((a, b))
                    src.append(pos[a]); dst.append(pos[b]); w.append(wt)
        ei = np.array([src, dst], dtype=np.int64) if src else np.zeros((2, 0), dtype=np.int64)
        return ei, np.array(w, dtype=np.float32)

    out: list[Example] = []
    for r in rows_t.iter_rows(named=True):
        key = (r["person_id"], r["index_date"])
        grp = per_row.get(key)
        codes = sorted(grp["category"].to_list(), key=lambda c: cat2idx[c]) if grp is not None else []   # patient's own codes, fixed order
        temp_by_code = {}
        if grp is not None and use_temp:
            for c, dl, df in zip(grp["category"], grp["days_since_last"], grp["days_since_first"]):
                temp_by_code[c] = (np.log1p(dl), np.log1p(df), 1.0 if dl <= recent else 0.0)
        context: list[str] = []
        if opts.expand and codes:   # B6c: add the 1-hop layer neighbours as context nodes (flagged, no temporal features)
            cs = set(codes)
            ctx = set()
            for u in codes:
                if u in g_layer:
                    ctx |= nbrs(u)
            context = sorted((c for c in ctx if c not in cs and c in cat2idx and c not in excluded_from_context), key=lambda c: cat2idx[c])
        anchors: list[str] = []
        if opts.anchors:   # B7: append the target core's nodes after the patient nodes; they are masked, so never already present
            present = set(codes) | set(context)
            anchors = sorted((a for a in opts.anchors if a in cat2idx and a not in present), key=lambda c: cat2idx[c])
        patient = codes + context
        nodes = patient + anchors   # node order: codes, context, anchors; the flags below mark each block
        virtual = 1 if not patient else 0          # a row without patient nodes gets a virtual node in position 0
        n_rows = virtual + len(nodes)
        ids = np.array(([-1] if virtual else []) + [cat2idx[c] for c in nodes], dtype=np.int64)
        static = np.zeros((n_rows, Xs.shape[1]), np.float32)   # x = [static node columns | temporal | flags]
        if nodes:
            static[virtual:] = Xs[ids[virtual:]]
        parts = [static]
        if use_temp:
            tmp = np.zeros((n_rows, N_TEMP), np.float32)
            for i, c in enumerate(codes):   # temporal columns exist for the patient's codes only; context and anchors stay zero
                tmp[i] = temp_by_code[c]
            parts.append(tmp)
        flags = np.zeros((n_rows, n_flags), np.float32)
        if virtual:
            flags[0, 0] = 1.0
        flags[virtual + len(codes):virtual + len(patient), 1] = 1.0
        if anchors:
            flags[virtual + len(patient):, 2] = 1.0
        parts.append(flags)
        x = np.concatenate(parts, axis=1).astype(np.float32)
        # edges: the chosen layer's subgraph induced on the node list (code-code, and code-anchor / anchor-anchor when anchors are on)
        ei, ew = edges_for(nodes) if nodes else (np.zeros((2, 0), dtype=np.int64), np.zeros(0, np.float32))
        if virtual and ei.size:
            ei = ei + 1   # edge positions shift by one because the virtual node occupies row 0
        cov_vals = []   # row covariates for the readout head: age, sex (DEMO) and five utilisation measures (UTIL)
        if "DEMO" in opts.features:
            cov_vals += [float(r["age_at_index"]), 1.0 if r["sex"] == "female" else 0.0]
        if "UTIL" in opts.features:
            dcnt = dropped_counts.get(key, {"d365": 0, "d1095": 0, "dall": 0, "drows": 0})
            cov_vals += [float(r[n_codes_col] - dcnt[d_col]), float(r["n_rows_lb1095"] - dcnt["drows"]),
                         float(r["n_visit_days_365"]), float(r["days_since_first_dx"]), float(r["index_year"])]
        assert len(cov_vals) == len(cov_names)
        out.append(Example(x=x, edge_index=ei, edge_weight=ew, node_ids=ids, cov=np.array(cov_vals, np.float32),
                           y=int(bool(r["positive"])), person_id=int(r["person_id"]), index_date=r["index_date"], split=r["split"]))
    return out


def fit_cov_scaler(examples: list[Example], names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per-covariate mean and SD from `examples`, which train.py passes as a fold's training rows or all development rows
    for the refit, so held-out rows never inform the scaling. Constant columns get SD 1; demo_female stays unscaled."""
    if not names:
        return np.zeros(0, np.float32), np.ones(0, np.float32)
    M = np.stack([e.cov for e in examples]).astype(np.float64)
    mean, sd = M.mean(axis=0), M.std(axis=0)
    sd[sd == 0] = 1.0
    for j, n in enumerate(names):
        if n in UNSCALED:
            mean[j], sd[j] = 0.0, 1.0
    return mean.astype(np.float32), sd.astype(np.float32)


def apply_cov_scaler(examples: list[Example], mean: np.ndarray, sd: np.ndarray, names: list[str]) -> list[Example]:
    """Copies of `examples` with covariates standardised by the fit_cov_scaler mean and SD; the inputs stay unscaled."""
    if not names:
        return examples
    return [replace(e, cov=((e.cov - mean) / sd).astype(np.float32)) for e in examples]


def filter_rows(rows_t: pl.DataFrame, index_from: str | None, index_to: str | None, test_index_from: str | None) -> pl.DataFrame:
    """Row windows for B5 and the temporal backtest (inclusive dates).
    index_from applies to every row. index_to applies to every row, EXCEPT when test_index_from is given: then
    index_to bounds the development rows and test_index_from bounds the test rows (train before, test after)."""
    out = rows_t
    is_test = pl.col("split") == "test"
    if index_from:
        out = out.filter(pl.col("index_date") >= dt.date.fromisoformat(index_from))
    if index_to:
        upper = pl.col("index_date") <= dt.date.fromisoformat(index_to)
        out = out.filter(upper | is_test) if test_index_from else out.filter(upper)
    if test_index_from:
        out = out.filter(~is_test | (pl.col("index_date") >= dt.date.fromisoformat(test_index_from)))
    return out
