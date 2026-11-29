import numpy as np
import pytest

from volsurface_net.synth import SynthConfig, simulate


@pytest.fixture(scope="session")
def small_synth():
    return simulate(SynthConfig(n_days=160, seed=3))


@pytest.fixture
def rng():
    return np.random.default_rng(0)
