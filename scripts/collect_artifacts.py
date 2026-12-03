"""Copy the aggregate outputs into outputs/artifacts/ (see bridgegnn.artifacts.PATTERNS). Never patient-level files."""
from __future__ import annotations

import argparse
from pathlib import Path

from bridgegnn import artifacts, config


def main() -> None:
    """Copy the aggregate files under --out into --dest (outputs/artifacts/ by default) and print how many were copied."""
    # 1. Source and destination; run_all.sh runs this as label collect, after the 08 steps and before the report macros.
    cfg = config.load()
    out_default = config.outputs_dir(cfg)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=out_default)
    ap.add_argument("--dest", type=Path, default=out_default / "artifacts")
    args = ap.parse_args()
    # 2. Copy by bridgegnn.artifacts.PATTERNS: .parquet and .txt files are refused, the collected subdirectories are emptied
    #    first so stale files cannot survive, and two sources mapping to one destination are an error.
    copied = artifacts.collect(args.out, args.dest)
    print(f"collected {len(copied)} aggregate files into {args.dest}")


if __name__ == "__main__":
    main()
