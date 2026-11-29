"""Forecast metrics: RMSE in vol points overall, per cell and per bucket, arbitrage
violation rates, and a Diebold-Mariano test against persistence."""

from __future__ import annotations

import numpy as np
from scipy import stats

from .arbitrage import violation_rate
from .grid import MATURITY_BUCKETS, MONEYNESS_BUCKETS


def rmse_volpts(pred: np.ndarray, actual: np.ndarray, axis=None) -> np.ndarray:
    return np.sqrt(np.mean((pred - actual) ** 2, axis=axis)) * 100.0


def bucket_rmse(
    pred: np.ndarray, actual: np.ndarray, k: np.ndarray, t: np.ndarray
) -> dict[str, float]:
    out = {}
    sq = (pred - actual) ** 2
    for tname, (tlo, thi) in MATURITY_BUCKETS.items():
        tm = (t >= tlo) & (t <= thi)
        for kname, (klo, khi) in MONEYNESS_BUCKETS.items():
            km = (k >= klo) & (k <= khi)
            cells = sq[:, tm][:, :, km]
            if cells.size:
                out[f"{tname} | {kname}"] = float(np.sqrt(cells.mean()) * 100)
    return out


def diebold_mariano(
    err_model: np.ndarray, err_base: np.ndarray, lag: int = 5
) -> tuple[float, float]:
    """DM test on daily mean squared error, Newey-West variance. Negative t = model better."""
    d = err_model - err_base
    n = len(d)
    dc = d - d.mean()
    var = dc @ dc / n
    for h in range(1, lag + 1):
        var += 2 * (1 - h / (lag + 1)) * (dc[h:] @ dc[:-h]) / n
    t_stat = d.mean() / np.sqrt(max(var, 1e-20) / n)
    return float(t_stat), float(2 * stats.norm.sf(abs(t_stat)))


def evaluate_predictions(
    preds: dict[str, np.ndarray],
    actual: np.ndarray,
    k: np.ndarray,
    t: np.ndarray,
    clean: np.ndarray | None = None,
    baseline: str = "persistence",
) -> dict:
    daily = {m: np.mean((p - actual) ** 2, axis=(1, 2)) for m, p in preds.items()}
    results = {}
    for m, p in preds.items():
        r = {
            "rmse_volpts": float(rmse_volpts(p, actual)),
            "mae_volpts": float(np.mean(np.abs(p - actual)) * 100),
            "rmse_by_bucket": bucket_rmse(p, actual, k, t),
            "rmse_by_cell": rmse_volpts(p, actual, axis=0).tolist(),
            "arbitrage": violation_rate(p, k, t),
        }
        if clean is not None:
            r["rmse_vs_clean_volpts"] = float(rmse_volpts(p, clean))
        if baseline in daily and m != baseline:
            tstat, pval = diebold_mariano(daily[m], daily[baseline])
            r["dm_vs_persistence"] = {
                "t": tstat,
                "p": pval,
                "share_days_better": float(np.mean(daily[m] < daily[baseline])),
            }
        results[m] = r
    results["_actual_arbitrage"] = violation_rate(actual, k, t)
    return results
