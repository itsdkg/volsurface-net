import numpy as np
import pytest
import torch

from volsurface_net.models import (
    PCAVAR,
    SSVIMLP,
    Persistence,
    SSVIParamAR,
    SurfaceCNN,
    TrainConfig,
    fit_ssvi_series,
    torch_ssvi_surface,
)
from volsurface_net.svi import SSVIParams, ssvi_surface


@pytest.fixture(scope="module")
def split(small_synth):
    v = small_synth["vols"]
    return small_synth, v[:110], v[110:135]


def _check(pred, n):
    assert pred.shape == (n, 6, 11)
    assert np.isfinite(pred).all() and (pred > 0).all()


def test_persistence(split):
    d, tr, _ = split
    idx = np.arange(120, 150)
    np.testing.assert_array_equal(Persistence().predict_batch(d["vols"], idx), d["vols"][idx])


def test_pca_var_shapes_and_auto_components(split):
    d, tr, va = split
    m = PCAVAR(None).fit(tr, va)
    assert 2 <= m.n <= 8
    _check(m.predict_batch(d["vols"], np.arange(120, 150)), 30)
    _check(m.predict(d["vols"][:121])[None], 1)


def test_ssvi_ar_and_mlp(split):
    d, tr, va = split
    ar = SSVIParamAR(d["k"], d["t"], 0.45).fit(tr)
    idx = np.arange(120, 150)
    _check(ar.predict_batch(d["vols"], idx), 30)
    mlp = SSVIMLP(d["k"], d["t"], TrainConfig(epochs=2), 0.45, ar).fit(tr, va)
    _check(mlp.predict_batch(d["vols"], idx), 30)


def test_cnn_untrained_equals_persistence_and_trains(split):
    d, tr, va = split
    idx = np.arange(120, 150)
    m = SurfaceCNN(d["k"], d["t"], TrainConfig(epochs=0)).fit(tr, va)
    np.testing.assert_allclose(m.predict_batch(d["vols"], idx), d["vols"][idx], atol=1e-6)
    m2 = SurfaceCNN(d["k"], d["t"], TrainConfig(epochs=2, arb_weight=1.0)).fit(tr, va)
    assert m2.name == "cnn_arb"
    _check(m2.predict_batch(d["vols"], idx), 30)
    assert len(m2.history) == 2


def test_torch_ssvi_matches_numpy(small_synth):
    d = small_synth
    vec = fit_ssvi_series(d["vols"][:3], d["k"], d["t"], 0.45)
    p = SSVIParams.from_vector(vec[0], 0.45)
    ref = ssvi_surface(d["k"], d["t"], p.theta, p.rho, p.eta, 0.45)
    out = torch_ssvi_surface(
        torch.tensor(vec[:1], dtype=torch.float64), torch.tensor(d["k"]), torch.tensor(d["t"]), 0.45
    )
    np.testing.assert_allclose(out.numpy()[0], ref, atol=1e-10)
