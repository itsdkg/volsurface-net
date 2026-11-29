import numpy as np

from volsurface_net.bs import black_price, black_vega, implied_vol


def test_iv_round_trip_calls_and_puts(rng):
    n = 500
    f = 100.0
    k = f * np.exp(rng.uniform(-0.6, 0.4, n))
    t = rng.uniform(0.02, 2.0, n)
    vol = rng.uniform(0.05, 1.2, n)
    is_call = rng.random(n) < 0.5
    price = black_price(f, k, t, vol, is_call)
    iv = implied_vol(price, f, k, t, is_call)
    ok = np.isfinite(iv)
    assert ok.mean() > 0.97  # a few deep OTM prices underflow to ~0 and are rejected
    # Prices always round-trip; vols are pinned down wherever vega is not negligible.
    np.testing.assert_allclose(
        black_price(f, k[ok], t[ok], iv[ok], is_call[ok]), price[ok], atol=1e-9
    )
    sensitive = ok & (black_vega(f, k, t, vol) > 1e-2)
    np.testing.assert_allclose(iv[sensitive], vol[sensitive], atol=1e-7)


def test_put_call_parity():
    c = black_price(100, 90, 0.5, 0.2, True)
    p = black_price(100, 90, 0.5, 0.2, False)
    np.testing.assert_allclose(c - p, 10.0, atol=1e-12)


def test_iv_nan_outside_bounds():
    # Below intrinsic and above the forward are both impossible prices.
    iv = implied_vol(np.array([5.0, 120.0]), 100.0, np.array([90.0, 100.0]), 1.0, True)
    assert np.isnan(iv).all()
