import numpy as np

from volsurface_net.arbitrage import violation_rate
from volsurface_net.synth import SynthConfig, simulate


def test_shapes_and_ranges(small_synth):
    d = small_synth
    assert d["vols"].shape == (160, 6, 11) == d["clean"].shape
    assert d["factors"].shape == (160, 4)
    assert len(d["dates"]) == 160 and d["dates"].dtype.kind == "U"
    assert 0.02 < d["clean"].min() and d["clean"].max() < 1.5
    assert (d["factors"][:, 2] < 0).all()  # equity-style negative skew


def test_clean_surfaces_are_arbitrage_free(small_synth):
    d = small_synth
    vr = violation_rate(d["clean"], d["k"], d["t"])
    assert vr["surfaces_with_any"] == 0.0


def test_seed_determinism():
    a = simulate(SynthConfig(n_days=30, seed=11))
    b = simulate(SynthConfig(n_days=30, seed=11))
    np.testing.assert_array_equal(a["vols"], b["vols"])
