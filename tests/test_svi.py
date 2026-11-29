import numpy as np
import pytest

from volsurface_net.svi import RawSVI, SSVIParams, fit_raw_svi, fit_ssvi, ssvi_surface


@pytest.mark.parametrize(
    "true",
    [RawSVI(0.02, 0.10, -0.6, 0.02, 0.15), RawSVI(0.005, 0.05, -0.3, -0.05, 0.08)],
)
def test_raw_svi_fit_recovers_known_params(true):
    k = np.linspace(-0.5, 0.4, 60)
    fit = fit_raw_svi(k, true.w(k))
    np.testing.assert_allclose(fit.as_array(), true.as_array(), atol=2e-3)
    np.testing.assert_allclose(fit.w(k), true.w(k), atol=1e-7)


def test_raw_svi_fit_with_noise_is_close(rng):
    true = RawSVI(0.02, 0.10, -0.6, 0.02, 0.15)
    k = np.linspace(-0.5, 0.4, 80)
    w = true.w(k) * (1 + 0.002 * rng.standard_normal(len(k)))
    fit = fit_raw_svi(k, w, no_butterfly=True)
    assert np.max(np.abs(fit.w(k) - true.w(k))) < 1e-3


def test_ssvi_vector_round_trip():
    p = SSVIParams(np.array([0.002, 0.005, 0.01, 0.03]), -0.7, 1.2, 0.45)
    q = SSVIParams.from_vector(p.to_vector(), 0.45)
    np.testing.assert_allclose(q.theta, p.theta)
    assert abs(q.rho - p.rho) < 1e-12 and abs(q.eta - p.eta) < 1e-12


def test_fit_ssvi_recovers_surface():
    k = np.linspace(-0.3, 0.2, 11)
    t = np.array([1 / 12, 0.25, 0.5, 1.0])
    theta = 0.04 * t
    vols = ssvi_surface(k, t, theta, -0.6, 1.0, 0.45)
    p = fit_ssvi(k, t, vols, gamma=0.45)
    np.testing.assert_allclose(p.theta, theta, rtol=1e-3)
    assert abs(p.rho + 0.6) < 1e-3 and abs(p.eta - 1.0) < 1e-3
