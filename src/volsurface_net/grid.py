"""The fixed strike x maturity grid every surface in this project lives on.

Strikes are expressed as forward log-moneyness k = ln(K / F); maturities in years.
A surface is an array of implied vols with shape (n_maturities, n_strikes).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    k: np.ndarray  # log-moneyness, shape (n_k,)
    t: np.ndarray  # maturities in years, shape (n_t,)

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.t), len(self.k))

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (K, T) meshes, each shaped like a surface."""
        kk, tt = np.meshgrid(self.k, self.t)
        return kk, tt

    def maturity_labels(self) -> list[str]:
        out = []
        for t in self.t:
            months = t * 12
            out.append(f"{months:.0f}m" if months < 12 - 1e-9 else f"{t:.0f}y")
        return out


DEFAULT_GRID = Grid(
    k=np.round(np.linspace(-0.30, 0.20, 11), 4),
    t=np.array([1 / 12, 2 / 12, 3 / 12, 6 / 12, 9 / 12, 1.0]),
)

# Buckets used in evaluation tables.
MONEYNESS_BUCKETS: dict[str, tuple[float, float]] = {
    "deep OTM put (k<=-0.20)": (-np.inf, -0.20),
    "OTM put (-0.20<k<-0.05)": (-0.20 + 1e-9, -0.05 - 1e-9),
    "ATM (|k|<=0.05)": (-0.05, 0.05),
    "OTM call (k>0.05)": (0.05 + 1e-9, np.inf),
}
MATURITY_BUCKETS: dict[str, tuple[float, float]] = {
    "short (<=3m)": (0.0, 0.25 + 1e-9),
    "long (>3m)": (0.25 + 1e-9, np.inf),
}
