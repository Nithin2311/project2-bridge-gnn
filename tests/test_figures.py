import polars as pl

from bridgegnn.eval import figures
from tests.test_eval_report import make_preds


def test_main_figure_draws_three_panels_for_the_curated_runs(tmp_path):
    preds = pl.concat([make_preds("G-gat", "gat", [0, 1], seed=0), make_preds("B-cov_lr", "cov_lr", [0], seed=1),
                       make_preds("B-prevalence", "prevalence", [0], seed=2).with_columns(pl.lit(0.2).alias("p"))])
    out = tmp_path / "fig_main_mental_health.pdf"
    drawn = figures.main_figure(preds, "mental_health", ["G-gat", "G-sage", "B-cov_lr", "B-prevalence"], out)
    assert out.exists() and out.stat().st_size > 1000
    assert drawn == ["G-gat", "B-cov_lr", "B-prevalence"]   # G-sage absent from the predictions is skipped, not an error


def test_main_figure_is_sized_for_a_two_column_page():
    """Included at full text width (7.1 in) the figure must not be scaled down, or its 8-point labels become unreadable."""
    w, h = figures.MAIN_FIGSIZE
    assert w <= 7.3 and 2.2 <= h <= 2.8
    assert figures.MAIN_FONT["legend.fontsize"] >= 7 and figures.MAIN_FONT["font.size"] >= 8
