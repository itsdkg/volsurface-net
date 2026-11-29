"""Synthetic daily implied-vol surfaces with SSVI shape and stochastic factor dynamics.

Each day the surface is SSVI with
    theta(T) = L*T + (v - L) * tau * (1 - exp(-T / tau))
so v is the short-end ATM variance and L the long-end ATM variance. Because both are
positive, d theta / dT = L + (v - L) exp(-T / tau) > 0: no calendar arbitrage. The
skew rho and curvature eta move day to day, and eta is capped so that
eta * (1 + |rho|) <= 2, the Gatheral-Jacquier condition for no butterfly arbitrage.

Factor dynamics (daily step dt = 1/252):
    v    CIR variance with jumps (vol spikes), mean reversion kappa_v
    L    slower mean-reverting long variance, shocks correlated with v
    r    rho = tanh(r), OU, shocks correlated with v
    log eta  OU
Observed surfaces add small heteroscedastic quote noise (larger in the wings).
All parameter choices are assumptions meant to look like index options, not a
calibration to any real market.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .grid import DEFAULT_GRID, Grid
from .svi import ssvi_surface


@dataclass
class SynthConfig:
    n_days: int = 2520
    seed: int = 7
    start: str = "2015-01-02"
    tau: float = 0.25
    gamma: float = 0.45
    v_bar: float = 0.035
    kappa_v: float = 5.0
    xi_v: float = 0.55
    jump_rate: float = 1.5  # jumps per year
    jump_mean: float = 0.025  # mean jump in variance
    kappa_l: float = 1.0
    xi_l: float = 0.12
    corr_vl: float = 0.7
    rho_bar: float = -0.65
    kappa_r: float = 4.0
    xi_r: float = 0.5
    corr_vr: float = 0.3
    eta_bar: float = 1.1
    kappa_e: float = 3.0
    xi_e: float = 0.35
    noise_vol: float = 0.0010  # 0.10 vol points at the money, more in the wings


def simulate(cfg: SynthConfig | None = None, grid: Grid = DEFAULT_GRID) -> dict[str, np.ndarray]:
    cfg = cfg or SynthConfig()
    rng = np.random.default_rng(cfg.seed)
    dt = 1 / 252
    n = cfg.n_days
    v = np.empty(n)
    lv = np.empty(n)
    r = np.empty(n)
    le = np.empty(n)
    v[0], lv[0], r[0], le[0] = (
        cfg.v_bar,
        cfg.v_bar * 1.1,
        np.arctanh(cfg.rho_bar),
        np.log(cfg.eta_bar),
    )
    for i in range(1, n):
        z = rng.standard_normal(4)
        z_l = cfg.corr_vl * z[0] + np.sqrt(1 - cfg.corr_vl**2) * z[1]
        z_r = cfg.corr_vr * z[0] + np.sqrt(1 - cfg.corr_vr**2) * z[2]
        jump = rng.exponential(cfg.jump_mean) if rng.random() < cfg.jump_rate * dt else 0.0
        sv = np.sqrt(max(v[i - 1], 0.0))
        v[i] = (
            v[i - 1]
            + cfg.kappa_v * (cfg.v_bar - v[i - 1]) * dt
            + cfg.xi_v * sv * np.sqrt(dt) * z[0]
            + jump
        )
        v[i] = max(v[i], 0.004)  # floor at ~6.3% vol
        sl = np.sqrt(max(lv[i - 1], 0.0))
        lv[i] = (
            lv[i - 1]
            + cfg.kappa_l * (cfg.v_bar * 1.1 - lv[i - 1]) * dt
            + cfg.xi_l * sl * np.sqrt(dt) * z_l
            + 0.3 * jump
        )
        lv[i] = max(lv[i], 0.008)
        r[i] = (
            r[i - 1]
            + cfg.kappa_r * (np.arctanh(cfg.rho_bar) - r[i - 1]) * dt
            + cfg.xi_r * np.sqrt(dt) * z_r
        )
        le[i] = (
            le[i - 1]
            + cfg.kappa_e * (np.log(cfg.eta_bar) - le[i - 1]) * dt
            + cfg.xi_e * np.sqrt(dt) * z[3]
        )

    rho = np.tanh(r)
    eta = np.minimum(np.exp(le), 1.96 / (1 + np.abs(rho)))
    t = grid.t
    theta = lv[:, None] * t[None, :] + (v - lv)[:, None] * cfg.tau * (
        1 - np.exp(-t[None, :] / cfg.tau)
    )
    clean = np.stack(
        [ssvi_surface(grid.k, t, theta[i], rho[i], eta[i], cfg.gamma) for i in range(n)]
    )
    noise_sd = cfg.noise_vol * (1 + 2 * np.abs(grid.k) / 0.3)[None, None, :]
    observed = clean + rng.standard_normal(clean.shape) * noise_sd
    dates = np.array(pd.bdate_range(cfg.start, periods=n).strftime("%Y-%m-%d"), dtype="U10")
    return {
        "dates": dates,
        "vols": observed.astype(np.float64),
        "clean": clean.astype(np.float64),
        "k": grid.k,
        "t": grid.t,
        "factors": np.stack([v, lv, rho, eta], axis=1),
        "factor_names": np.array(["v_short", "v_long", "rho", "eta"]),
        "theta": theta,
        "config": np.array([str(asdict(cfg))]),
    }


def save(data: dict[str, np.ndarray], path: str) -> None:
    np.savez_compressed(path, **data)


def load(path: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}
