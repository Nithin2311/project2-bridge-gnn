"""Run the configured GNN ablations and tabular baselines (step 07)."""
from __future__ import annotations

import argparse

import yaml

from bridgegnn import config, contract, driver


def main() -> int:
    """Expand config/experiments.yaml into one job per (experiment, target) and run each as a step 05 or step 06 subprocess.
    Returns 1 when any job failed and 0 otherwise; run_all.sh calls it for labels 05, 06 and 07."""
    # 1. Command line: a subset of experiment ids, a dry run that only prints the commands, or the baseline jobs only.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="+", help="run just these experiment IDs")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only-baselines", action="store_true")
    args = parser.parse_args()
    # 2. Expand the grid into jobs carrying each step's command-line flags; an unknown experiment id is a usage error.
    cfg = config.load()
    grid_path = config.REPO_ROOT / "config" / "experiments.yaml"
    grid = yaml.safe_load(grid_path.read_text(encoding="utf-8"))
    try:
        jobs = driver.expand(grid, cfg, args.ids)
    except ValueError as exc:
        parser.error(str(exc))
    # 3. Narrow the jobs: --only-baselines keeps the step 05 jobs. Requested ids that produced no job (base: script entries such
    #    as B5 and BT, which step 09 runs, or GNN ids under --only-baselines) are reported as skipped.
    if args.only_baselines:
        jobs = [j for j in jobs if j["script"] == driver.SCRIPTS["baseline"]]
    if args.ids:
        skipped = set(args.ids) - {j["run_id"] for j in jobs}
        if skipped:
            print(f"Skipped by driver: {', '.join(sorted(skipped))}")
    out = config.REPO_ROOT / cfg["paths"]["outputs"]
    # 4. Write the per-seed development patient lists for the C1 subsample jobs before any job starts, so step 05 and step 06
    #    train on identical subsets; an existing list is never overwritten.
    if not args.dry_run and any(job["subsample_file"] for job in jobs):
        rows = contract.read(out / "rows.parquet", "rows")
        driver.write_subsamples(jobs, rows, cfg)
    # 5. Run the jobs in order, one log per job in outputs/logs/07_<id>_<target>.log; a failed job does not stop the others.
    codes = driver.run(jobs, args.dry_run, out / "logs")
    failures = sum(code != 0 for code in codes)
    print(f"{len(codes)} jobs, {failures} failed")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
