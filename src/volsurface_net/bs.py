"""Black (forward) pricing and implied-vol inversion.

Prices are undiscounted and expressed on the forward: an option struck at K on a
forward F with total implied variance w = sigma^2 T. Dividing a quoted price by the
discount factor turns it into this form, so no rate or dividend model is needed.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

SQRT2PI = np.sqrt(2.0 * np.pi)


def _npdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / SQRT2PI


def black_price(
    forward: np.ndarray | float,
    strike: np.ndarray | float,
    t: np.ndarray | float,
    vol: np.ndarray | float,
    is_call: np.ndarray | bool = True,
) -> np.ndarray:
    """Undiscounted Black-76 price."""
    f, k, t, v = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (forward, strike, t, vol))
    )
    is_call = np.broadcast_to(np.asarray(is_call, dtype=bool), f.shape)
    sd = v * np.sqrt(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(f / k) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    call = f * ndtr(d1) - k * ndtr(d2)
    intrinsic_call = np.maximum(f - k, 0.0)
    call = np.where(sd > 0, call, intrinsic_call)
    put = call - (f - k)
    return np.where(is_call, call, put)


def black_vega(forward, strike, t, vol) -> np.ndarray:
    f, k, t, v = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (forward, strike, t, vol))
    )
    sd = v * np.sqrt(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(f / k) + 0.5 * sd * sd) / sd
    return f * _npdf(d1) * np.sqrt(t)


def implied_vol(
    price: np.ndarray | float,
    forward: np.ndarray | float,
    strike: np.ndarray | float,
    t: np.ndarray | float,
    is_call: np.ndarray | bool = True,
    lo: float = 1e-4,
    hi: float = 5.0,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> np.ndarray:
    """Vectorised implied vol by safeguarded Newton (falls back to bisection).

    Returns NaN where the price is outside the no-arbitrage bounds.
    """
    p, f, k, t = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (price, forward, strike, t))
    )
    is_call = np.broadcast_to(np.asarray(is_call, dtype=bool), p.shape)
    # Work with OTM-equivalent call prices for numerical stability.
    call = np.where(is_call, p, p + (f - k))
    lower = np.maximum(f - k, 0.0)
    upper = f
    valid = (call > lower + 1e-14) & (call < upper) & (t > 0)

    a = np.full(p.shape, lo)
    b = np.full(p.shape, hi)
    x = np.full(p.shape, 0.3)
    for _ in range(max_iter):
        price_x = black_price(f, k, t, x, True)
        diff = price_x - call
        # Maintain the bracket: the call price is increasing in vol.
        a = np.where(diff < 0, x, a)
        b = np.where(diff > 0, x, b)
        vega = black_vega(f, k, t, x)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = diff / vega
        newton = x - step
        use_newton = np.isfinite(newton) & (newton > a) & (newton < b)
        x_new = np.where(use_newton, newton, 0.5 * (a + b))
        if np.all(np.abs(x_new - x)[valid] < tol):
            x = x_new
            break
        x = x_new
    return np.where(valid, x, np.nan)
