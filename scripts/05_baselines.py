"""Fit and score one baseline and target on the canonical patient split (step 05)."""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import tempfile
from pathlib import Path

import polars as pl
import yaml

from bridgegnn import config, contract, proximity, tabular

LOGGER = logging.getLogger(__name__)


def upsert_result(path: Path, result: dict) -> None:
    """Insert or replace one row of outputs/results/baselines.csv, keyed by (run_id, target, seed). `result` is the dict
    tabular.run returns, so rerunning a seed replaces its earlier row instead of adding a duplicate."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Separate CLI invocations can finish at the same time. Serialize the CSV read/replace.
    with path.with_suffix(".lock").open("a+b") as lock:
        lock.seek(0)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        row = pl.DataFrame([result], schema=contract.SCHEMAS["results"])
        if path.exists():
            row = pl.concat([contract.read(path, "results"), row]).unique(
                ["run_id", "target", "seed"], keep="last", maintain_order=True)   # the newest row wins for a repeated key
        # Write a side file and rename it over the table, so a concurrent reader never sees a half-written CSV.
        pending = path.with_suffix(".pending.csv")
        contract.write(row, pending, "results")
        pending.replace(path)


def run(args, cfg: dict, out: Path) -> None:
    """Fit and score `args.model` on `args.target` for each seed in `args.seeds`, reading the step 02 tabular tables in
    `out`/features; writes one predictions file per seed and upserts the seed's row in `out`/results/baselines.csv."""
    # 1. Inputs: one step 02 tabular table per development and test split and the feature-group map (with --synthetic the
    #    same files are first built from synth.make(0)); the PROX models also join the step 02b proximity table.
    features = out / "features"
    if args.synthetic:
        from bridgegnn.features import build_synthetic

        build_synthetic(cfg, features, verbose=False)
    tables = {split: contract.read(features / f"tabular_{args.target}_{split}.parquet", "tabular")
              for split in (*cfg["split"]["dev"], *cfg["split"]["test"])}
    groups = json.loads((features / "feature_groups.json").read_text(encoding="utf-8"))
    if "PROX" in tabular.GROUPS[args.model]:   # step 02b table joined on the row keys; every row must be present
        prox = contract.read(features / f"proximity_{args.target}.parquet", "proximity")
        tables = proximity.attach(tables, prox)
        groups = {**groups, "PROX": proximity.PROX_COLS}
    # 2. Bookkeeping: the experiment family for the results row ("baseline" when the id is not in config/experiments.yaml),
    #    the per-model log and the shared results table.
    experiments = yaml.safe_load((config.REPO_ROOT / "config" / "experiments.yaml").read_text(encoding="utf-8"))
    family = next((e["family"] for e in experiments["experiments"] if e["id"] == args.run_id), "baseline")
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=logs / f"05_{args.target}_{args.model}.log", level=logging.INFO, encoding="utf-8")
    path = out / "results" / "baselines.csv"
    # 3. Seed-invariant fits (prevalence, the logistic regressions, boosting up to 200,000 development rows) run once and their
    #    predictions are reused for every seed; C1 subsample runs always refit because each seed has its own patients.
    cached = None
    n_dev = sum(tables[split].height for split in cfg["split"]["dev"])
    reusable = not args.subsample_file and tabular.seed_invariant(args.model, n_dev)
    # 4. Per seed: select, refit and score the test rows (tabular.run) or reuse the cached fit, then write the outputs.
    for seed in args.seeds:
        subset = None
        if args.subsample_file:   # C1: this seed's development patients, listed by the step 07 driver
            subset = set(map(int, Path(args.subsample_file.format(seed=seed)).read_text().split()))
        if cached is None:
            preds, result = tabular.run(args.model, args.target, tables, cfg, seed, run_id=args.run_id,
                                        family=family, subset=subset, feature_groups=groups)
            if reusable:
                cached = (preds, result)
        else:
            preds, original = cached   # same probabilities and selected configuration, relabelled with this seed
            preds = preds.with_columns(pl.lit(seed, dtype=pl.Int32).alias("seed"))
            result = {**original, "seed": seed}
            LOGGER.info("seed %s reuses deterministic fit from seed %s", seed, original["seed"])
        contract.write(preds, out / "predictions" / f"{args.run_id}_{args.target}_seed{seed}.parquet",
                       "predictions")
        upsert_result(path, result)
        LOGGER.info("%s", json.dumps(result, allow_nan=False))
        print(json.dumps(result, allow_nan=False), flush=True)   # stdout carries only these JSON lines


def main() -> None:
    """Command line of step 05 (contract in docs/INTERFACES.md). With --synthetic and no --outputs the run happens in a
    temporary directory that is removed afterwards; otherwise it writes under --outputs or the configured outputs directory."""
    cfg = config.load()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", help="defaults to B-<model>")
    parser.add_argument("--target", required=True, choices=contract.TARGETS)
    parser.add_argument("--model", required=True, choices=tabular.MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=cfg["seeds"])
    parser.add_argument("--subsample-file", help="path template with {seed}; one development patient per line")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--outputs", type=Path, help="override the Project 2 output directory")
    args = parser.parse_args()
    args.run_id = args.run_id or f"B-{args.model}"
    # The run id becomes part of every predictions file name, so it is limited to characters that are safe in a path.
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("--run-id must contain only letters, numbers, hyphens or underscores")
    if args.synthetic and not args.outputs:
        with tempfile.TemporaryDirectory(prefix="bridgegnn-baselines-") as tmp:
            try:
                run(args, cfg, Path(tmp))
            finally:
                logging.shutdown()   # close the log file before the temporary directory is deleted
    else:
        run(args, cfg, args.outputs or config.outputs_dir(cfg))


if __name__ == "__main__":
    main()
