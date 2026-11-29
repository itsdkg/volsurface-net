"""Static-arbitrage checks on a grid surface.

Two discrete checks, both on the fixed log-moneyness grid with forward normalised to 1:

* Calendar: total variance w(k, T) = sigma^2 T must be non-decreasing in T at fixed k.
* Butterfly: normalised call prices c(K) must be convex in strike K = e^k, i.e. every
  discrete butterfly spread costs >= 0.

Both are implemented for numpy (evaluation) and torch (a differentiable penalty for
training). For raw SVI slices the analytic density condition g(k) >= 0 is also given.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.special import ndtr

from .svi import RawSVI


def normalised_calls(vols: np.ndarray, k: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Undiscounted calls with F = 1, strike e^k. Shape (..., n_t, n_k)."""
    sd = vols * np.sqrt(t)[:, None]
    sd = np.maximum(sd, 1e-8)
    d1 = -k / sd + 0.5 * sd
    d2 = d1 - sd
    return ndtr(d1) - np.exp(k) * ndtr(d2)


def _butterfly_spreads(c: np.ndarray, strikes: np.ndarray) -> np.ndarray:
    """Discrete convexity: slope differences of c over a non-uniform strike grid."""
    dk = np.diff(strikes)
    slope = np.diff(c, axis=-1) / dk
    return np.diff(slope, axis=-1)  # must be >= 0


@dataclass
class ArbReport:
    calendar_violations: int
    butterfly_violations: int
    calendar_checks: int
    butterfly_checks: int

    @property
    def any(self) -> bool:
        return (self.calendar_violations + self.butterfly_violations) > 0


def check_surface(
    vols: np.ndarray, k: np.ndarray, t: np.ndarray, cal_tol: float = 1e-6, fly_tol: float = 1e-7
) -> ArbReport:
    """Count discrete calendar and butterfly violations on one (n_t, n_k) surface."""
    w = vols**2 * t[:, None]
    cal = np.diff(w, axis=0)
    c = normalised_calls(vols, k, t)
    fly = _butterfly_spreads(c, np.exp(k))
    return ArbReport(
        calendar_violations=int((cal < -cal_tol).sum()),
        butterfly_violations=int((fly < -fly_tol).sum()),
        calendar_checks=int(cal.size),
        butterfly_checks=int(fly.size),
    )


def violation_rate(surfaces: np.ndarray, k: np.ndarray, t: np.ndarray) -> dict[str, float]:
    """Share of surfaces with any violation, plus share of individual checks failed."""
    reports = [check_surface(s, k, t) for s in surfaces]
    n = max(len(reports), 1)
    cal_checks = sum(r.calendar_checks for r in reports) or 1
    fly_checks = sum(r.butterfly_checks for r in reports) or 1
    return {
        "surfaces_with_any": sum(r.any for r in reports) / n,
        "calendar_cell_rate": sum(r.calendar_violations for r in reports) / cal_checks,
        "butterfly_cell_rate": sum(r.butterfly_violations for r in reports) / fly_checks,
    }


def svi_density_g(s: RawSVI, k: np.ndarray) -> np.ndarray:
    """Gatheral's g(k); a raw SVI slice is butterfly-free iff g(k) >= 0 everywhere."""
    w, w1, w2 = s.w(k), s.dw(k), s.d2w(k)
    return (1 - k * w1 / (2 * w)) ** 2 - (w1**2) / 4 * (1 / w + 0.25) + w2 / 2


# ---------------------------------------------------------------- torch penalty


def _torch_ncdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1 + torch.erf(x / np.sqrt(2.0)))


def arbitrage_penalty(vols: torch.Tensor, k: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Differentiable hinge penalty, mean over the batch. vols: (B, n_t, n_k).

    Calendar term: relu(-(w_{j+1} - w_j)); butterfly term: relu(-convexity) of the
    normalised call price. Both are scaled to comparable magnitudes.
    """
    w = vols**2 * t[None, :, None]
    cal = torch.relu(-(w[:, 1:, :] - w[:, :-1, :]))
    sd = torch.clamp(vols * torch.sqrt(t)[None, :, None], min=1e-6)
    d1 = -k[None, None, :] / sd + 0.5 * sd
    d2 = d1 - sd
    c = _torch_ncdf(d1) - torch.exp(k)[None, None, :] * _torch_ncdf(d2)
    strikes = torch.exp(k)
    slope = (c[..., 1:] - c[..., :-1]) / (strikes[1:] - strikes[:-1])
    fly = torch.relu(-(slope[..., 1:] - slope[..., :-1]))
    return cal.sum(dim=(1, 2)).mean() * 100.0 + fly.sum(dim=(1, 2)).mean() * 10.0
