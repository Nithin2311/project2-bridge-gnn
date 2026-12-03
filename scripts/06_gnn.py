"""Step 6: GCN / GraphSAGE / GAT / bipartite hetero (B2) on per-row patient subgraphs. CLI contract: docs/INTERFACES.md.

Example:
  uv run python scripts/06_gnn.py --run-id G-sage --target mental_health --arch sage
  uv run python scripts/06_gnn.py --run-id A1a --target cardiometabolic --arch sage --features CODE,DEMO,UTIL,TEMP,STRUCT
  uv run python scripts/06_gnn.py --run-id D1-rewire0 --target mental_health --arch sage --layer N --null-graph rewire0
Node features: --node-features-dir, else outputs/features/ (Dylan's step 02) if present, else built into
outputs/features_xcheck/ from Project 1 files (nodefeat.build). Selection once per (run, target) on the
selection seed; refit + test per seed. --dry-run prints the resolved configuration and exits.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import networkx as nx
import polars as pl
import yaml

from bridgegnn import config, contract, nodefeat
from bridgegnn.gnn import data

ALL_FEATURES = ["CODE", "DEMO", "UTIL", "TEMP", "STRUCT", "BRIDGE"]


def parse_args(argv=None):
    """Command line of one GNN run. Defaults come from config/p2.yaml (gnn block, windows, seeds); every flag is one
    experimental factor from the design, so the grid driver (step 07) can express an experiment as a set of overrides."""
    cfg = config.load()
    g = cfg["gnn"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--target", required=True, choices=contract.TARGETS)
    ap.add_argument("--arch", required=True, choices=["gcn", "sage", "gat", "hetero"],
                    help="hetero = bipartite patient-code variant (experiment B2): SAGE messages, readout from the patient node")
    ap.add_argument("--layer", default="U", choices=["U", "U-bb", "U-bh", "D", "N"])
    ap.add_argument("--features", default=",".join(ALL_FEATURES))
    ap.add_argument("--lookback", type=int, default=int(cfg["windows"]["primary_lookback"]), choices=[365, 1095, 0])
    ap.add_argument("--expand", type=int, default=0, choices=[0, 1])
    ap.add_argument("--anchor", default="none", choices=["none", "core"], help="core: append the target core's nodes as anchors with a separate readout (post hoc B7)")
    ap.add_argument("--weighted", type=int, default=1, choices=[0, 1])
    ap.add_argument("--depth", type=int, default=int(g["depth"]))
    ap.add_argument("--agg", default=g["agg"], choices=["mean", "max"])
    ap.add_argument("--heads", type=int, default=int(g["heads"]))
    ap.add_argument("--hidden", type=int, default=int(g["hidden"]))
    ap.add_argument("--seeds", type=int, nargs="+", default=[int(s) for s in cfg["seeds"]])
    ap.add_argument("--null-graph", default="none", choices=["none", "rewire0", "rewire1", "rewire2", "rewire3", "rewire4", "shuffle", "empty"],
                    help="empty = Layer U nodes with no edges: the same node features without any message passing")
    ap.add_argument("--drop-codes", default="none", choices=["none", "bridge"])
    ap.add_argument("--subsample-file", default=None, help="path template with {seed}; one development person_id per line")
    ap.add_argument("--node-features-dir", default=None)
    ap.add_argument("--layer-file", default=None, help="graphml path; overrides --layer (recorded as file:<name>)")
    ap.add_argument("--index-from", default=None, help="YYYY-MM-DD, inclusive; applies to every row")
    ap.add_argument("--index-to", default=None, help="YYYY-MM-DD, inclusive; every row, or development rows only when --test-index-from is set")
    ap.add_argument("--test-index-from", default=None, help="YYYY-MM-DD, inclusive; test rows only (backtest window)")
    ap.add_argument("--quick", action="store_true", help="smoke run: cfg.gnn.quick epochs/patience")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv), cfg


def load_layer(args, cfg) -> tuple[nx.Graph | nx.DiGraph, bool]:
    """Edge layer for the run and whether it is directed: Layer U (Project 1 main graph), its backbone or BH variants,
    Layer D (directed precedence), an explicit graphml file, or one of the null graphs (rewired, shuffled, or edgeless)."""
    p1 = config.p1_outputs(cfg)
    out = config.outputs_dir(cfg)
    if args.layer_file:
        g = nx.read_graphml(args.layer_file)
        return g, g.is_directed()
    if args.layer == "U":
        return nx.read_graphml(p1 / "graph_main.graphml"), False
    if args.layer == "U-bb":
        return nx.read_graphml(p1 / "p2" / "graph_backbone_topk.graphml"), False
    if args.layer == "U-bh":
        return nx.read_graphml(out / "layers" / "graph_bh.graphml"), False
    if args.layer == "D":
        return nx.read_graphml(out / "layers" / "graph_directed.graphml"), True
    if args.null_graph == "none":
        sys.exit("--layer N needs --null-graph")
    if args.null_graph == "empty":
        g = nx.read_graphml(p1 / "graph_main.graphml")
        g.remove_edges_from(list(g.edges()))
        return g, False
    return nx.read_graphml(out / "layers" / "null" / f"{args.null_graph}.graphml"), False


def resolve_node_features(args, cfg, dry_run: bool = False) -> tuple[Path, pl.DataFrame, object, dict]:
    """--node-features-dir, else outputs/features/ (step 02) if present, else outputs/features_xcheck/ (built here).
    A dry run never writes."""
    out = config.outputs_dir(cfg)
    p1 = config.p1_outputs(cfg)
    if args.node_features_dir:
        d = Path(args.node_features_dir)
    elif (out / "features" / "node_x.npy").exists():
        d = out / "features"
    else:
        d = out / "features_xcheck"
    if (d / "node_x.npy").exists():
        idx, X, groups = nodefeat.read(d)   # validates node_columns against the matrix
    else:
        idx, X, groups = nodefeat.build(pl.read_csv(p1 / "p2" / "node_features.csv"), pl.read_csv(p1 / "bridges.csv"), contract.TARGETS)
        if not dry_run:
            nodefeat.write(idx, X, groups, d)
    return d, idx, X, groups


def family_for(run_id: str) -> str:
    """Experiment family recorded in the results row (looked up in config/experiments.yaml; "gnn" when the id is not listed)."""
    p = config.REPO_ROOT / "config" / "experiments.yaml"
    if p.exists():
        for e in yaml.safe_load(p.read_text()).get("experiments", []):
            if e["id"] == run_id:
                return str(e["family"])
    return "gnn"


def main(argv=None):
    t0 = time.time()
    args, cfg = parse_args(argv)
    # 1. Resolve and validate the configuration: feature groups, layer/null-graph combinations, architecture limits.
    if args.quick:
        cfg["gnn"] = {**cfg["gnn"], **cfg["gnn"]["quick"]}
    features = [f for f in args.features.split(",") if f]
    bad = set(features) - set(ALL_FEATURES)
    if bad:
        sys.exit(f"unknown feature groups {sorted(bad)}")
    if (args.layer == "N") != (args.null_graph != "none"):
        sys.exit("--layer N and --null-graph must be used together")
    if args.layer_file and (args.layer != "U" or args.null_graph != "none"):
        sys.exit("--layer-file replaces the layer; do not combine it with --layer or --null-graph")
    if args.arch == "hetero" and args.expand:
        sys.exit("--arch hetero does not support --expand 1: context codes would become patient neighbours")
    if args.arch == "hetero" and args.anchor != "none":
        sys.exit("--arch hetero does not support --anchor core: the bipartite model has no anchor block")
    # GCN needs an undirected adjacency, so a directed layer is symmetrised for it only; SAGE and GAT pass messages along
    # the directed edges and ignore edge weights.
    directed = args.layer == "D"
    if args.layer_file:
        directed = nx.read_graphml(args.layer_file).is_directed()
    symmetrise = directed and args.arch == "gcn"
    weights_used = bool(args.weighted) and args.arch == "gcn"
    if args.weighted and args.arch != "gcn":
        print(f"note: --weighted 1 has no effect for {args.arch} (SAGEConv/GATConv ignore edge weights); weights_used=false", file=sys.stderr)
    # 2. Node inputs: the 496 x 59 static node matrix (step 02), the codes to drop for A1b, and the anchors for B7.
    out = config.outputs_dir(cfg)
    p1 = config.p1_outputs(cfg)
    nf_dir, node_index, X, groups = resolve_node_features(args, cfg, dry_run=args.dry_run)
    drop = set()
    if args.drop_codes == "bridge":
        drop = nodefeat.bflag_codes(pl.read_csv(p1 / "p2" / "node_features.csv"), pl.read_csv(p1 / "bridges.csv"), args.target)
    anchors: tuple[str, ...] = ()
    if args.anchor == "core":
        from bridgegnn import proximity

        anchors = tuple(proximity.core_members(pl.read_csv(p1 / "target_definitions.csv"), args.target))
        if not anchors:
            sys.exit(f"no core members for {args.target}")
    # 3. Model shape: input width = selected static columns + temporal columns + node flags; covariates (DEMO, UTIL)
    #    enter the readout head, not the graph. The hyperparameter grid is the learning-rate x weight-decay product.
    opts = data.Options(layer=args.layer, features=features, lookback=args.lookback, expand=bool(args.expand),
                        weighted=bool(args.weighted), drop_codes=drop, directed=directed, symmetrise=symmetrise, anchors=anchors)
    fc = data.feature_columns(groups, features, anchors=bool(anchors))
    cov_names = data.covariate_names(features)
    in_dim = fc["n_static"] + fc["n_temp"] + len(fc["flags"])
    model_kwargs = {"arch": args.arch, "in_dim": in_dim, "cov_dim": len(cov_names), "hidden": args.hidden, "depth": args.depth,
                        "dropout": float(cfg["gnn"]["dropout"]), "heads": args.heads, "agg": args.agg, "n_nodes": node_index.height,
                        "embedding_dim": int(cfg["gnn"]["embedding_dim"]), "use_embedding": "CODE" in features,
                        "anchor_col": in_dim - 1 if anchors else -1}   # the is_anchor flag is the last input column
    grid = [{"lr": float(lr), "weight_decay": float(wd)} for lr in cfg["gnn"]["lr_grid"] for wd in cfg["gnn"]["weight_decay_grid"]]
    flags = {k: v for k, v in vars(args).items() if k not in {"dry_run", "seeds"}}
    layer_label = f"file:{Path(args.layer_file).stem}" if args.layer_file else args.layer
    flags.update({"features": ",".join(features), "symmetrise": symmetrise, "weights_used": weights_used, "layer": layer_label,
                  "node_features_dir": str(nf_dir), "drop_codes_n": len(drop), "quick": bool(args.quick), "n_anchors": len(anchors)})
    # Everything that defines the run is recorded in the log and in params_json, so a result row can be traced to its settings.
    resolved = {"flags": flags, "model_kwargs": model_kwargs, "grid": grid, "cov_names": cov_names, "seeds": args.seeds,
                "family": family_for(args.run_id), "gnn_cfg": {k: v for k, v in cfg["gnn"].items() if k != "quick"}}
    if args.dry_run:
        print(json.dumps(resolved, indent=1, default=str))
        return 0

    from bridgegnn.gnn import train  # torch import deferred so --dry-run and --help stay instant

    # 4. Build one graph per (patient, index date) row: the induced subgraph of the row's masked codes on the chosen
    #    layer, with the row windows applied for the B5 / backtest variants; then split into development and test rows.
    rows_all = contract.read(out / "rows.parquet", "rows")
    rc = contract.read(out / "row_codes.parquet", "row_codes")
    rows_t = data.filter_rows(rows_all.filter(pl.col("target") == args.target), args.index_from, args.index_to, args.test_index_from)
    g_layer, _ = load_layer(args, cfg)
    exs = data.build_examples(rows_t, rc, args.target, node_index, X, groups, g_layer, opts, cfg)
    dev_all = [e for e in exs if e.split in cfg["split"]["dev"]]
    test = [e for e in exs if e.split in cfg["split"]["test"]]
    log = out / "logs" / f"06_{args.run_id}_{args.target}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as fh:
        fh.write(json.dumps({"started": time.strftime("%Y-%m-%d %H:%M:%S"), **resolved}, default=str) + "\n")
    print(f"{args.run_id} {args.target} {args.arch} layer {args.layer}: {len(dev_all):,} dev rows, {len(test):,} test rows, "
          f"node features {nf_dir.name} ({X.shape[1]} cols), in_dim {in_dim}, cov {len(cov_names)}, grid {len(grid)}  ({time.time()-t0:.0f}s)",
          file=sys.stderr, flush=True)

    # 5. Train: select hyperparameters and the epoch count once on the selection seed by five-fold GroupKFold inside the
    #    development rows, then refit on all development rows and score the test rows once per seed (train.run). The C1
    #    learning-curve runs subsample the development patients per seed from the driver's lists.
    def run_seeds(dev, seeds):
        return train.run(args.run_id, args.target, dev, test, grid, seeds, cfg, model_kwargs, flags, out, cov_names, family=resolved["family"])

    results = []
    if args.subsample_file:
        for s in args.seeds:
            ids = {int(x) for x in Path(args.subsample_file.format(seed=s)).read_text().split()}
            dev = [e for e in dev_all if e.person_id in ids]
            results += run_seeds(dev, [s])
    else:
        results = run_seeds(dev_all, args.seeds)
    # 6. Report: one summary line per seed on stdout and the full result rows in the step log (predictions and the
    #    results table are written by train.run).
    for r in results:
        line = {k: r[k] for k in ["run_id", "target", "seed", "dev_oof_auprc", "test_auroc", "test_auprc", "test_brier", "n_test_pos"]}
        print(json.dumps(line, default=float), flush=True)
        with open(log, "a") as fh:
            fh.write(json.dumps(r, default=str) + "\n")
    print(f"done in {time.time()-t0:.0f}s", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
