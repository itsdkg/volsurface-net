import numpy as np
import torch

from volsurface_net.arbitrage import arbitrage_penalty, check_surface, svi_density_g
from volsurface_net.grid import DEFAULT_GRID
from volsurface_net.svi import RawSVI, ssvi_surface

K, T = DEFAULT_GRID.k, DEFAULT_GRID.t


def clean_surface():
    theta = 0.03 * T + 0.01 * 0.25 * (1 - np.exp(-T / 0.25))
    return ssvi_surface(K, T, theta, -0.65, 1.0, 0.45)


def test_clean_ssvi_has_no_violations():
    r = check_surface(clean_surface(), K, T)
    assert r.calendar_violations == 0 and r.butterfly_violations == 0


def test_planted_calendar_violation_detected():
    v = clean_surface()
    v[3] = v[2] * np.sqrt(T[2] / T[3]) * 0.9  # total variance falls between maturities 2 and 3
    r = check_surface(v, K, T)
    assert r.calendar_violations >= len(K)
    assert r.butterfly_violations == 0


def test_planted_butterfly_violation_detected():
    v = clean_surface()
    v[-1, 5] += 0.03  # a bump in the middle of one smile makes calls locally concave
    r = check_surface(v, K, T)
    assert r.butterfly_violations > 0


def test_svi_density_detects_known_arbitrageable_slice():
    # A raw SVI slice widely cited in the literature as having butterfly arbitrage.
    bad = RawSVI(-0.0410, 0.1331, 0.3060, 0.3586, 0.4153)
    k = np.linspace(-1.5, 1.5, 301)
    assert svi_density_g(bad, k).min() < 0
    good = RawSVI(0.02, 0.10, -0.6, 0.02, 0.15)
    assert svi_density_g(good, k).min() > 0


def test_torch_penalty_zero_when_clean_and_positive_when_planted():
    kt, tt = torch.tensor(K, dtype=torch.float32), torch.tensor(T, dtype=torch.float32)
    v = clean_surface()
    clean = torch.tensor(v[None], dtype=torch.float32)
    assert float(arbitrage_penalty(clean, kt, tt)) < 1e-6
    bad = v.copy()
    bad[3] = bad[2] * np.sqrt(T[2] / T[3]) * 0.9
    bad[-1, 5] += 0.03
    pen = arbitrage_penalty(
        torch.tensor(bad[None], dtype=torch.float32, requires_grad=True), kt, tt
    )
    assert float(pen.detach()) > 0
