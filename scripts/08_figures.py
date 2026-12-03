"""Step 8f: the report's main figure per primary target (curated models, three panels). Cheap: no bootstraps.
Rerunnable: `uv run python scripts/08_figures.py [--runs G-gat G-sage B-cov_lr B-hgb_all B-prevalence]`.
"""
from __future__ import annotations

import argparse

from bridgegnn import config
from bridgegnn.eval import figures, report


def main() -> None:
    """Draw outputs/eval/figures/fig_main_<target>.pdf for each requested target and print which runs each figure shows.
    Runs default to figures.REPORT_RUNS and targets to the primary then the secondary targets of config/p2.yaml."""
    # 1. Configuration first, because the --targets default comes from its task block; then the command line.
    cfg = config.load()
    out = config.outputs_dir(cfg)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", default=figures.REPORT_RUNS)
    ap.add_argument("--targets", nargs="+", default=list(cfg["task"]["primary_targets"]) + list(cfg["task"]["secondary_targets"]))
    args = ap.parse_args()
    # 2. Every predictions file, read once; each figure uses only the first-seed test rows of its runs.
    preds = report.load_predictions(out / "predictions")
    # 3. One three-panel figure (ROC, PR, reliability) per target; runs without test predictions for that target are left out.
    for target in args.targets:
        path = out / "eval" / "figures" / f"fig_main_{target}.pdf"
        drawn = figures.main_figure(preds, target, args.runs, path)
        print(f"{path.name}: {', '.join(drawn) if drawn else 'nothing drawn'}")


if __name__ == "__main__":
    main()
