"""Turn a raw option-chain snapshot into a surface on the standard grid.

Steps per expiry:
1. Mid prices from bid/ask (falls back to last trade when the book is empty, flagged).
2. Discount D = exp(-r T) from a flat rate (default 4%, set with --rate), then the forward
   F from put-call parity C - P = D (F - K) on strikes near the money. The dividend
   yield is never needed: it is implied by F.
3. Implied vols of out-of-the-money options from undiscounted prices (price / D).
4. Raw SVI fit of total variance w(k) per expiry, weighted toward the money.
Then the grid: for each grid maturity, total variance at each grid k is linearly
interpolated in T between fitted slices (flat-vol extrapolation outside the range).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from .arbitrage import svi_density_g
from .bs import implied_vol
from .grid import DEFAULT_GRID, Grid
from .svi import RawSVI, fit_raw_svi


@dataclass
class SliceFit:
    expiry: str
    t: float
    forward: float
    discount: float
    parity_slope_discount: float
    n_quotes: int
    svi: RawSVI
    rmse_vol: float
    butterfly_ok: bool
    used_last_price: bool
    points: tuple[np.ndarray, np.ndarray] | None = None  # (k, iv) used in the fit


def _mid(df: pd.DataFrame) -> tuple[pd.Series, bool]:
    bid = df["bid"].fillna(0)
    ask = df["ask"].fillna(0)
    good = (bid > 0) & (ask > 0) & (ask >= bid)
    if good.sum() >= 0.3 * len(df):
        mid = ((bid + ask) / 2).where(good)
        rel_spread = ((ask - bid) / mid).where(good)
        return mid.where(rel_spread < 0.5), False
    return df["lastPrice"].where(df["lastPrice"] > 0), True


def parity_forward(
    calls: pd.DataFrame, puts: pd.DataFrame, spot: float, t: float, rate: float = 0.04
) -> tuple[float, float, float]:
    """Forward from put-call parity C - P = D * (F - K) with D = exp(-rate * T).

    F is the median of K + (C - P) / D over strikes within 5% of spot. Listed ETF options
    are American, so the slope of C - P against K is biased by early-exercise premia and is
    returned only as a diagnostic (third value) rather than used as the discount factor.
    """
    disc = float(np.exp(-rate * t))
    m = calls.merge(puts, on="strike", suffixes=("_c", "_p")).dropna(subset=["mid_c", "mid_p"])
    near = m[(m["strike"] > 0.95 * spot) & (m["strike"] < 1.05 * spot)]
    if len(near) < 2:
        return spot * np.exp(rate * t), disc, float("nan")
    slope = (
        float(np.polyfit(near["strike"], near["mid_c"] - near["mid_p"], 1)[0])
        if len(near) >= 3
        else float("nan")
    )
    fwd = float(np.median(near["strike"] + (near["mid_c"] - near["mid_p"]) / disc))
    return fwd, disc, -slope


def fit_snapshot(
    chain: pd.DataFrame,
    spot: float,
    asof: str,
    min_days: int = 7,
    max_abs_k: float = 0.5,
    rate: float = 0.04,
    grid_k: np.ndarray = DEFAULT_GRID.k,
) -> list[SliceFit]:
    asof_d = date.fromisoformat(asof)
    fits: list[SliceFit] = []
    for expiry, df in chain.groupby("expiry"):
        days = (date.fromisoformat(str(expiry)) - asof_d).days
        if days < min_days:
            continue
        t = days / 365.0
        df = df.copy()
        df["mid"], used_last = _mid(df)
        calls = df[df["type"] == "C"][["strike", "mid"]]
        puts = df[df["type"] == "P"][["strike", "mid"]]
        fwd, disc, parity_d = parity_forward(calls, puts, spot, t, rate)
        otm = pd.concat(
            [
                calls[calls["strike"] >= fwd].assign(is_call=True),
                puts[puts["strike"] < fwd].assign(is_call=False),
            ]
        ).dropna()
        if len(otm) < 6:
            continue
        iv = implied_vol(
            otm["mid"].to_numpy() / disc,
            fwd,
            otm["strike"].to_numpy(),
            t,
            otm["is_call"].to_numpy(),
        )
        k = np.log(otm["strike"].to_numpy() / fwd)
        ok = np.isfinite(iv) & (np.abs(k) < max_abs_k) & (iv > 0.01) & (iv < 3.0)
        if ok.sum() < 6:
            continue
        k, iv = k[ok], iv[ok]
        w = iv**2 * t
        weights = np.exp(-0.5 * (k / 0.15) ** 2) + 0.2
        # Arbitrage is checked where the slice is used: the quotes plus the model grid.
        k_check = (min(k.min(), grid_k[0] - 0.05), max(k.max(), grid_k[-1] + 0.05))
        svi = fit_raw_svi(k, w, weights, no_butterfly=True, k_check=k_check)
        model_vol = np.sqrt(np.maximum(svi.w(k), 1e-12) / t)
        kk = np.linspace(*k_check, 201)
        fits.append(
            SliceFit(
                expiry=str(expiry),
                t=t,
                forward=fwd,
                discount=disc,
                parity_slope_discount=parity_d,
                n_quotes=int(ok.sum()),
                svi=svi,
                rmse_vol=float(np.sqrt(np.mean((model_vol - iv) ** 2))),
                butterfly_ok=bool(np.all(svi_density_g(svi, kk) >= -1e-9)),
                used_last_price=used_last,
                points=(k, iv),
            )
        )
    return sorted(fits, key=lambda f: f.t)


def slices_to_grid(fits: list[SliceFit], grid: Grid = DEFAULT_GRID) -> np.ndarray:
    """Interpolate total variance linearly in T at fixed k; returns vols (n_t, n_k)."""
    if len(fits) < 2:
        raise ValueError("need at least two fitted expiries to build a surface")
    ts = np.array([f.t for f in fits])
    w = np.stack([f.svi.w(grid.k) for f in fits])  # (n_slices, n_k)
    w = np.maximum.accumulate(np.maximum(w, 1e-8), axis=0)  # enforce calendar monotonicity
    out = np.empty(grid.shape)
    for j, t in enumerate(grid.t):
        if t <= ts[0]:
            out[j] = w[0] / ts[0] * t  # flat vol below the first expiry
        elif t >= ts[-1]:
            out[j] = w[-1] / ts[-1] * t  # flat vol beyond the last expiry
        else:
            i = np.searchsorted(ts, t)
            a = (t - ts[i - 1]) / (ts[i] - ts[i - 1])
            out[j] = (1 - a) * w[i - 1] + a * w[i]
    return np.sqrt(out / grid.t[:, None])
