"""Pure metric functions for step 08: patient-level bootstrap, calibration, F1 threshold, strata, paired deltas."""
from __future__ import annotations

import numpy as np
import polars as pl
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

EPS = 1e-6


def auroc(y: np.ndarray, p: np.ndarray) -> float | None:
    """AUROC of `p` against `y`, or None when `y` holds a single class (resamples and strata skip such cases)."""
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None


def auprc(y: np.ndarray, p: np.ndarray) -> float | None:
    """AUPRC (average precision) of `p` against `y`, or None when `y` holds a single class."""
    return float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None


def _patient_resamples(person_id: np.ndarray, n: int, seed: int):
    """Yield index arrays: each resample draws unique patients with replacement and takes all their rows."""
    uniq, inv = np.unique(person_id, return_inverse=True)
    rows_of = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    rng = np.random.default_rng(seed)   # a fixed seed (eval.seed) gives the same resamples on every call
    for _ in range(n):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        yield np.concatenate([rows_of[k] for k in draw])


def bootstrap_ci(y: np.ndarray, p: np.ndarray, person_id: np.ndarray, stat, n: int, seed: int) -> tuple[float, float, float]:
    """Point estimate of `stat` on all rows and its 95% percentile interval over `n` patient-level resamples (step 08
    passes eval.n_bootstrap and eval.seed); resamples where `stat` is None are skipped."""
    y, p, person_id = np.asarray(y), np.asarray(p), np.asarray(person_id)
    point = stat(y, p)
    vals = []
    for idx in _patient_resamples(person_id, n, seed):
        v = stat(y[idx], p[idx])
        if v is not None:
            vals.append(v)
    if not vals or point is None:   # no interval when all rows or every resample hold a single class
        return (float("nan") if point is None else float(point), float("nan"), float("nan"))
    lo, hi = np.percentile(vals, [2.5, 97.5])   # percentile method over the scored resamples
    return float(point), float(lo), float(hi)


def calibration(y: np.ndarray, p: np.ndarray) -> dict:
    """brier; slope and intercept_joint from y ~ a + b*logit(p); citl = calibration-in-the-large, the intercept
    of y ~ a + offset(logit(p)) with the slope fixed at 1 (Van Calster / Steyerberg)."""
    y, p = np.asarray(y, dtype=int), np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)   # clipping keeps logit(p) finite
    out = {"brier": float(brier_score_loss(y, p)), "slope": float("nan"), "intercept_joint": float("nan"), "citl": float("nan")}
    if len(np.unique(y)) == 2:
        logit = np.log(p / (1 - p))
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit.reshape(-1, 1), y)   # C=1e6: effectively unpenalised
        out["slope"], out["intercept_joint"] = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        out["citl"] = float(brentq(lambda a: float((y - expit(a + logit)).sum()), -20, 20))
    return out


def reliability(y: np.ndarray, p: np.ndarray, bins: int) -> pl.DataFrame:
    """Reliability table: `bins` equal-count bins of the rows sorted by `p`, each with its mean predicted probability,
    observed rate and size (step 08's reliability table and the report figure)."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    order = np.argsort(p)
    chunks = np.array_split(order, bins)
    return pl.DataFrame({"bin": list(range(1, bins + 1)),
                         "p_mean": [float(p[c].mean()) if len(c) else float("nan") for c in chunks],
                         "y_rate": [float(y[c].mean()) if len(c) else float("nan") for c in chunks],
                         "n": [len(c) for c in chunks]})


def f1_threshold(y_dev: np.ndarray, p_dev: np.ndarray) -> float:
    """F1-maximising threshold over the distinct development out-of-fold probabilities; raises ValueError without both
    classes (report.summarise then falls back to 0.5)."""
    y_dev, p_dev = np.asarray(y_dev, dtype=int), np.asarray(p_dev, dtype=float)
    if len(y_dev) == 0 or len(np.unique(y_dev)) < 2:
        raise ValueError("F1 threshold needs development out-of-fold rows with both classes")
    cands = np.unique(p_dev)
    best_t, best_f1 = cands[0], -1.0
    for t in cands:
        pred = p_dev >= t
        tp = int((pred & (y_dev == 1)).sum()); fp = int((pred & (y_dev == 0)).sum()); fn = int((~pred & (y_dev == 1)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f1 > best_f1:   # strict, so ties keep the lowest threshold
            best_t, best_f1 = float(t), f1
    return best_t


def confusion(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    """Confusion counts, precision, recall and F1 at `thr` (positive when p >= thr); an empty denominator gives 0."""
    y, pred = np.asarray(y, dtype=int), np.asarray(p, dtype=float) >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec, "f1": f1, "threshold": float(thr)}


def stratified(df: pl.DataFrame, strata: list[str], min_pos: int) -> pl.DataFrame:
    """AUROC and AUPRC per level of each stratum column of `df` (report.STRATA on one run's test rows); a level with fewer
    than `min_pos` positives or no negatives keeps its counts and gets null metrics."""
    rows = []
    for s in strata:
        for level, sub in df.group_by(s, maintain_order=True):
            lv = level[0] if isinstance(level, tuple) else level
            y, p = sub["y"].to_numpy().astype(int), sub["p"].to_numpy()
            pos = int(y.sum())
            ok = pos >= min_pos and (len(y) - pos) >= 1   # eval.min_stratum_pos guard
            rows.append({"stratum": s, "level": str(lv), "n": len(y), "pos": pos,
                         "auroc": auroc(y, p) if ok else None, "auprc": auprc(y, p) if ok else None})
    return pl.DataFrame(rows, schema={"stratum": pl.Utf8, "level": pl.Utf8, "n": pl.Int64, "pos": pl.Int64,
                                      "auroc": pl.Float64, "auprc": pl.Float64})


def paired_delta(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, person_id: np.ndarray, n: int, seed: int) -> dict:
    """Bootstrap (same patient resamples for both runs) of AUROC(a) - AUROC(b) and AUPRC(a) - AUPRC(b)."""
    y, p_a, p_b = np.asarray(y), np.asarray(p_a), np.asarray(p_b)
    out = {}
    for name, fn in [("auroc", auroc), ("auprc", auprc)]:
        pa, pb = fn(y, p_a), fn(y, p_b)   # point estimate on all shared test rows
        point = (pa - pb) if pa is not None and pb is not None else float("nan")
        ds = []
        for idx in _patient_resamples(person_id, n, seed):
            a, b = fn(y[idx], p_a[idx]), fn(y[idx], p_b[idx])   # both runs on the same resample: the paired part
            if a is not None and b is not None:
                ds.append(a - b)
        lo, hi = (np.percentile(ds, [2.5, 97.5]) if ds else (float("nan"), float("nan")))
        out.update({f"d_{name}": float(point), f"d_{name}_lo": float(lo), f"d_{name}_hi": float(hi)})
    return out


def paired_delta_seeds(y: np.ndarray, PA: np.ndarray, PB: np.ndarray, person_id: np.ndarray, n: int, seed: int) -> dict:
    """Seed-mean paired bootstrap: on each shared patient resample, mean over seeds of AUROC(A_s) minus mean over seeds of
    AUROC(B_s) (likewise AUPRC). PA and PB are (rows x seeds) matrices aligned on the same rows; a deterministic model has
    one column. The point estimate equals the mean per-seed difference (Table 3's difference of means), unlike the AUROC
    of seed-averaged probabilities, which scores a seed ensemble and favours stochastic models."""
    y, PA, PB = np.asarray(y), np.asarray(PA), np.asarray(PB)
    PA = PA.reshape(len(y), -1)   # a 1-D vector becomes a single seed column
    PB = PB.reshape(len(y), -1)
    out = {"n_seeds_a": int(PA.shape[1]), "n_seeds_b": int(PB.shape[1])}

    def seed_mean(fn, yy, P):
        """Mean over the seed columns of P of fn(yy, P[:, s]); None when `yy` holds a single class."""
        vals = [fn(yy, P[:, s]) for s in range(P.shape[1])]
        return None if any(v is None for v in vals) else float(np.mean(vals))

    for name, fn in [("auroc", auroc), ("auprc", auprc)]:
        pa, pb = seed_mean(fn, y, PA), seed_mean(fn, y, PB)   # point estimate: difference of the seed means on all shared rows
        point = (pa - pb) if pa is not None and pb is not None else float("nan")
        ds = []
        for idx in _patient_resamples(person_id, n, seed):
            a, b = seed_mean(fn, y[idx], PA[idx]), seed_mean(fn, y[idx], PB[idx])   # every seed of both runs on one resample
            if a is not None and b is not None:
                ds.append(a - b)
        lo, hi = (np.percentile(ds, [2.5, 97.5]) if ds else (float("nan"), float("nan")))
        out.update({f"d_{name}": float(point), f"d_{name}_lo": float(lo), f"d_{name}_hi": float(hi)})
    return out


def sex_gap(df: pl.DataFrame, n: int, seed: int) -> dict:
    """Female-minus-male AUROC on seed-pooled test predictions with a patient-level percentile bootstrap of the gap.
    `df` has person_id, y, p, sex (one row per patient-landmark)."""
    y, p = df["y"].to_numpy().astype(int), df["p"].to_numpy()
    sex = df["sex"].to_numpy()
    if not set(np.unique(sex.astype(str))) <= {"female", "male"}:
        raise ValueError(f"sex_gap expects female/male only, got {sorted(set(sex.astype(str)))}")
    fem = sex == "female"
    pid = df["person_id"].to_numpy()
    af, am = both_idx(y, p, fem), both_idx(y, p, ~fem)
    gaps = []
    for idx in _patient_resamples(pid, n, seed):   # both sexes scored on the same resample
        m = fem[idx]
        a, b = both_idx(y[idx], p[idx], m), both_idx(y[idx], p[idx], ~m)
        if a is not None and b is not None:
            gaps.append(a - b)
    lo, hi = (np.percentile(gaps, [2.5, 97.5]) if gaps else (float("nan"), float("nan")))
    return {"n_female": int(fem.sum()), "n_male": int((~fem).sum()), "pos_female": int(y[fem].sum()), "pos_male": int(y[~fem].sum()),
            "auroc_female": af, "auroc_male": am, "gap": (af - am) if af is not None and am is not None else None,
            "gap_lo": float(lo), "gap_hi": float(hi), "n_boot": len(gaps)}


def both_idx(y, p, mask):
    """AUROC on the rows selected by `mask`, or None when that subset is empty or holds a single class (sex_gap)."""
    yy, pp = y[mask], p[mask]
    return auroc(yy, pp) if len(yy) and 0 < yy.sum() < len(yy) else None


def interval_pvalue(d: float, lo: float, hi: float) -> float:
    """Two-sided p-value from a 95% percentile interval under a normal approximation (se = width / 3.92).
    Reported as an approximation beside the interval, never instead of it."""
    from scipy.stats import norm

    if any(v is None or np.isnan(v) for v in (d, lo, hi)) or hi <= lo:
        return float("nan")
    se = (hi - lo) / 3.92
    return float(2 * (1 - norm.cdf(abs(d) / se))) if se > 0 else float("nan")


def bh_qvalues(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg step-up q-values; NaN p-values stay NaN and do not count toward the family size."""
    p = np.asarray(p, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = pv.size
    if m == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]   # step-up: running minimum from the largest p-value down
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)   # capped at 1, back in the input order
    q[ok] = out
    return q
