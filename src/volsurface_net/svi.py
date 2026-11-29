"""SVI and SSVI parameterisations, plus fitting.

Raw SVI (one maturity slice), total variance as a function of log-moneyness k:
    w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2))

SSVI (whole surface), with theta(T) the ATM total variance:
    w(k, T) = theta / 2 * (1 + rho * phi * k + sqrt((phi * k + rho)^2 + 1 - rho^2))
    phi(theta) = eta / (theta^gamma * (1 + theta)^(1 - gamma))      (power-law)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass
class RawSVI:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def w(self, k: np.ndarray) -> np.ndarray:
        x = np.asarray(k, dtype=float) - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x * x + self.sigma**2))

    def dw(self, k: np.ndarray) -> np.ndarray:
        x = np.asarray(k, dtype=float) - self.m
        return self.b * (self.rho + x / np.sqrt(x * x + self.sigma**2))

    def d2w(self, k: np.ndarray) -> np.ndarray:
        x = np.asarray(k, dtype=float) - self.m
        return self.b * self.sigma**2 / (x * x + self.sigma**2) ** 1.5

    def as_array(self) -> np.ndarray:
        return np.array([self.a, self.b, self.rho, self.m, self.sigma])

    def to_dict(self) -> dict[str, float]:
        return {key: float(v) for key, v in asdict(self).items()}


def fit_raw_svi(
    k: np.ndarray,
    w: np.ndarray,
    weights: np.ndarray | None = None,
    n_starts: int = 6,
    seed: int = 0,
    no_butterfly: bool = False,
    k_check: tuple[float, float] | None = None,
) -> RawSVI:
    """Least-squares fit of raw SVI to total variances w(k), multi-start.

    Bounds keep the slice sane: b >= 0, |rho| < 1, sigma > 0, and the minimum of the
    slice a + b * sigma * sqrt(1 - rho^2) is pushed to stay non-negative via a penalty.
    With no_butterfly=True, negative values of Gatheral's density g(k) on k_check (default: the
    data range plus a 25% margin) are also penalised, steering the fit to an arbitrage-free slice.
    """
    k = np.asarray(k, dtype=float)
    w = np.asarray(w, dtype=float)
    wt = np.ones_like(w) if weights is None else np.sqrt(np.asarray(weights, dtype=float))
    w_atm = float(np.interp(0.0, np.sort(k), w[np.argsort(k)]))
    span = max(float(np.ptp(k)), 0.05)
    lo, hi = k_check or (k.min() - 0.25 * span, k.max() + 0.25 * span)
    k_dense = np.linspace(lo, hi, 81)

    def resid(p: np.ndarray) -> np.ndarray:
        s = RawSVI(*p)
        r = (s.w(k) - w) * wt
        wmin = p[0] + p[1] * p[4] * np.sqrt(1 - p[2] ** 2)
        pen = 10.0 * min(wmin, 0.0) * np.ones(1)
        if not no_butterfly:
            return np.concatenate([r, pen])
        g = _density_g(s, k_dense)
        return np.concatenate([r, pen, 0.05 * np.minimum(np.nan_to_num(g, nan=-1.0) - 2e-3, 0.0)])

    lb = [-1.0, 0.0, -0.999, k.min() - span, 1e-4]
    ub = [max(w.max(), 1e-3) * 2, 5.0, 0.999, k.max() + span, 5.0]
    rng = np.random.default_rng(seed)
    best = None
    for i in range(n_starts):
        if i == 0:
            x0 = [0.5 * w_atm, 0.1, -0.5, 0.0, 0.1]
        else:
            x0 = [
                rng.uniform(0, w_atm),
                rng.uniform(0.01, 0.5),
                rng.uniform(-0.9, 0.5),
                rng.uniform(k.min(), k.max()),
                rng.uniform(0.01, 0.5),
            ]
        x0 = np.clip(x0, np.array(lb) + 1e-6, np.array(ub) - 1e-6)
        sol = least_squares(resid, x0, bounds=(lb, ub), method="trf", x_scale="jac")
        if best is None or sol.cost < best.cost:
            best = sol
    assert best is not None
    return RawSVI(*best.x)


def _density_g(s: RawSVI, k: np.ndarray) -> np.ndarray:
    w = np.maximum(s.w(k), 1e-12)
    w1, w2 = s.dw(k), s.d2w(k)
    return (1 - k * w1 / (2 * w)) ** 2 - (w1**2) / 4 * (1 / w + 0.25) + w2 / 2


# ---------------------------------------------------------------- SSVI


def ssvi_phi(theta: np.ndarray, eta: float, gamma: float) -> np.ndarray:
    theta = np.asarray(theta, dtype=float)
    return eta / (theta**gamma * (1.0 + theta) ** (1.0 - gamma))


def ssvi_w(k: np.ndarray, theta: np.ndarray, rho: float, eta: float, gamma: float) -> np.ndarray:
    """SSVI total variance. k and theta broadcast against each other."""
    k = np.asarray(k, dtype=float)
    theta = np.asarray(theta, dtype=float)
    phi = ssvi_phi(theta, eta, gamma)
    pk = phi * k
    return 0.5 * theta * (1 + rho * pk + np.sqrt((pk + rho) ** 2 + 1 - rho**2))


def ssvi_surface(
    k: np.ndarray, t: np.ndarray, theta: np.ndarray, rho: float, eta: float, gamma: float
) -> np.ndarray:
    """Implied-vol surface (n_t, n_k) from SSVI parameters; theta has shape (n_t,)."""
    w = ssvi_w(np.asarray(k)[None, :], np.asarray(theta)[:, None], rho, eta, gamma)
    return np.sqrt(np.maximum(w, 1e-12) / np.asarray(t)[:, None])


def ssvi_no_butterfly_ok(theta: np.ndarray, rho: float, eta: float, gamma: float) -> bool:
    """Gatheral-Jacquier sufficient conditions for no butterfly arbitrage in SSVI."""
    phi = ssvi_phi(theta, eta, gamma)
    c1 = theta * phi * (1 + abs(rho)) < 4
    c2 = theta * phi**2 * (1 + abs(rho)) <= 4
    return bool(np.all(c1 & c2))


@dataclass
class SSVIParams:
    theta: np.ndarray  # ATM total variance per grid maturity, shape (n_t,)
    rho: float
    eta: float
    gamma: float

    def to_vector(self) -> np.ndarray:
        """Unconstrained coordinates: log(theta increments), atanh(rho), log(eta)."""
        inc = np.diff(np.concatenate([[0.0], self.theta]))
        return np.concatenate(
            [np.log(np.maximum(inc, 1e-10)), [np.arctanh(self.rho)], [np.log(self.eta)]]
        )

    @classmethod
    def from_vector(cls, v: np.ndarray, gamma: float) -> SSVIParams:
        n_t = len(v) - 2
        theta = np.cumsum(np.exp(v[:n_t]))
        return cls(
            theta=theta, rho=float(np.tanh(v[n_t])), eta=float(np.exp(v[n_t + 1])), gamma=gamma
        )


def fit_ssvi(
    k: np.ndarray, t: np.ndarray, vols: np.ndarray, gamma: float = 0.4, x0: np.ndarray | None = None
) -> SSVIParams:
    """Fit SSVI to a full grid surface (n_t, n_k) of implied vols.

    Parameterising theta through log increments keeps it increasing in T, which is the
    SSVI calendar condition; eta is capped so the butterfly condition holds.
    """
    k = np.asarray(k, dtype=float)
    t = np.asarray(t, dtype=float)
    vols = np.asarray(vols, dtype=float)
    mask = np.isfinite(vols)
    n_t = len(t)
    if x0 is None:
        atm = np.array([np.interp(0.0, k, v) if np.isfinite(v).any() else 0.2 for v in vols])
        theta0 = np.maximum.accumulate(np.nan_to_num(atm, nan=0.2) ** 2 * t)
        theta0 = theta0 + 1e-6 * np.arange(1, n_t + 1)
        x0 = SSVIParams(theta0, -0.5, 1.0, gamma).to_vector()

    def resid(x: np.ndarray) -> np.ndarray:
        p = SSVIParams.from_vector(x, gamma)
        eta = min(p.eta, 1.98 / (1 + abs(p.rho)))
        model = ssvi_surface(k, t, p.theta, p.rho, eta, gamma)
        return (model - vols)[mask]

    sol = least_squares(resid, x0, method="trf")
    p = SSVIParams.from_vector(sol.x, gamma)
    p.eta = min(p.eta, 1.98 / (1 + abs(p.rho)))
    return p
