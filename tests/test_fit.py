from datetime import date

import numpy as np
import pandas as pd

from volsurface_net.bs import black_price
from volsurface_net.collect import pick_expiries
from volsurface_net.fit import fit_snapshot, slices_to_grid
from volsurface_net.grid import DEFAULT_GRID
from volsurface_net.svi import ssvi_w


def synthetic_chain(spot=500.0, rate=0.04, carry=0.03, asof="2026-01-05"):
    """A fake option chain priced from a known SSVI surface (offline fixture)."""
    rows = []
    d0 = date.fromisoformat(asof)
    for days in (14, 30, 61, 122, 245, 400):
        t = days / 365
        fwd = spot * np.exp(carry * t)
        disc = np.exp(-rate * t)
        expiry = date.fromordinal(d0.toordinal() + days).isoformat()
        strikes = np.arange(0.6 * spot, 1.3 * spot, 5.0)
        k = np.log(strikes / fwd)
        theta = 0.035 * t
        vol = np.sqrt(ssvi_w(k, theta, -0.6, 1.0, 0.45) / t)
        for typ, is_call in (("C", True), ("P", False)):
            px = disc * black_price(fwd, strikes, t, vol, is_call)
            for kk, p in zip(strikes, px, strict=True):
                rows.append(
                    {
                        "expiry": expiry,
                        "type": typ,
                        "strike": kk,
                        "bid": p * 0.999,
                        "ask": p * 1.001 + 0.01,
                        "lastPrice": p,
                    }
                )
    return pd.DataFrame(rows), spot, asof


def test_fit_snapshot_recovers_surface():
    chain, spot, asof = synthetic_chain()
    fits = fit_snapshot(chain, spot, asof, rate=0.04)
    assert len(fits) == 6
    for f in fits:
        assert abs(f.forward / (spot * np.exp(0.03 * f.t)) - 1) < 2e-3
        assert f.rmse_vol < 0.005  # half a vol point including the bid/ask skew in the fixture
        assert f.butterfly_ok
        true_atm = np.sqrt(0.035)
        assert abs(np.sqrt(f.svi.w(0.0) / f.t) - true_atm) < 0.005


def test_slices_to_grid_shape_and_calendar():
    chain, spot, asof = synthetic_chain()
    grid = slices_to_grid(fit_snapshot(chain, spot, asof), DEFAULT_GRID)
    assert grid.shape == DEFAULT_GRID.shape
    w = grid**2 * DEFAULT_GRID.t[:, None]
    assert (np.diff(w, axis=0) >= -1e-12).all()


def test_pick_expiries_spreads_horizons():
    today = date(2026, 1, 5)
    listed = [date.fromordinal(today.toordinal() + d).isoformat() for d in range(1, 700, 3)]
    picked = pick_expiries(listed, today)
    days = [(date.fromisoformat(e) - today).days for e in picked]
    assert min(days) <= 8 and max(days) >= 540 and len(picked) == 13
