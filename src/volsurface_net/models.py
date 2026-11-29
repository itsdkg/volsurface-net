"""Forecasters of tomorrow's surface given the history up to today.

Every model implements
    fit(vols_train, vols_val)            # arrays (N, n_t, n_k)
    predict(history) -> (n_t, n_k)       # history: (L_needed or more, n_t, n_k)
    predict_batch(vols, idx) -> (len(idx), n_t, n_k)   # forecast vols[i+1] from vols[:i+1]

Baselines: Persistence, PCA-VAR(1), SSVI-parameter AR(1).
Neural: SurfaceCNN (grid in, grid out, optional arbitrage penalty) and SSVI-MLP
(SSVI parameters in, parameters out, surface rendered through a differentiable SSVI).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .arbitrage import arbitrage_penalty
from .svi import SSVIParams, fit_ssvi, ssvi_surface


class Forecaster:
    name = "base"
    lookback = 1

    def fit(self, train: np.ndarray, val: np.ndarray | None = None) -> Forecaster:
        return self

    def predict_batch(self, vols: np.ndarray, idx: np.ndarray) -> np.ndarray:
        return np.stack([self.predict(vols[: i + 1]) for i in idx])

    def predict(self, history: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError


class Persistence(Forecaster):
    """Random walk: tomorrow equals today."""

    name = "persistence"

    def predict(self, history: np.ndarray) -> np.ndarray:
        return history[-1].copy()

    def predict_batch(self, vols, idx):
        return vols[idx].copy()


class PCAVAR(Forecaster):
    """PCA of the flattened grid, VAR(1) with intercept on the leading scores.

    With n_components=None the count (2..8) is chosen on the validation set.
    """

    name = "pca_var"

    def __init__(self, n_components: int | None = None):
        self.n = n_components

    def fit(self, train, val=None):
        if self.n is None:
            if val is None or len(val) < 3:
                self.n = 3
            else:
                scores = {}
                for n in range(2, 9):
                    m = PCAVAR(n).fit(train)
                    p = m.predict_batch(val, np.arange(len(val) - 1))
                    scores[n] = float(np.mean((p - val[1:]) ** 2))
                self.n = min(scores, key=scores.get)
        x = train.reshape(len(train), -1)
        self.mean = x.mean(0)
        _, _, vt = np.linalg.svd(x - self.mean, full_matrices=False)
        self.comp = vt[: self.n]
        s = (x - self.mean) @ self.comp.T
        design = np.hstack([s[:-1], np.ones((len(s) - 1, 1))])
        self.coef, *_ = np.linalg.lstsq(design, s[1:], rcond=None)
        self.shape = train.shape[1:]
        return self

    def _step(self, x: np.ndarray) -> np.ndarray:
        s = (x.reshape(len(x), -1) - self.mean) @ self.comp.T
        s_next = np.hstack([s, np.ones((len(s), 1))]) @ self.coef
        return (self.mean + s_next @ self.comp).reshape(len(x), *self.shape)

    def predict(self, history):
        return self._step(history[-1:])[0]

    def predict_batch(self, vols, idx):
        return self._step(vols[idx])


def fit_ssvi_series(
    vols: np.ndarray, k: np.ndarray, t: np.ndarray, gamma: float = 0.4
) -> np.ndarray:
    """Fit SSVI day by day (warm-started); returns unconstrained vectors (N, n_t + 2)."""
    out = np.empty((len(vols), len(t) + 2))
    x0 = None
    for i, v in enumerate(vols):
        p = fit_ssvi(k, t, v, gamma=gamma, x0=x0)
        out[i] = p.to_vector()
        x0 = out[i]
    return out


class SSVIParamAR(Forecaster):
    """AR(1) per SSVI coordinate (log theta increments, atanh rho, log eta)."""

    name = "ssvi_ar"

    def __init__(self, k: np.ndarray, t: np.ndarray, gamma: float = 0.4):
        self.k, self.t, self.gamma = k, t, gamma
        self.cache: dict[int, np.ndarray] = {}

    def params_for(self, vols: np.ndarray) -> np.ndarray:
        key = hash(vols.tobytes())
        if key not in self.cache:
            self.cache[key] = fit_ssvi_series(vols, self.k, self.t, self.gamma)
        return self.cache[key]

    def fit(self, train, val=None):
        p = self.params_for(train)
        self.a = np.empty(p.shape[1])
        self.b = np.empty(p.shape[1])
        for j in range(p.shape[1]):
            x, y = p[:-1, j], p[1:, j]
            self.b[j], self.a[j] = np.polyfit(x, y, 1)
        return self

    def render(self, vec: np.ndarray) -> np.ndarray:
        p = SSVIParams.from_vector(vec, self.gamma)
        return ssvi_surface(self.k, self.t, p.theta, p.rho, p.eta, self.gamma)

    def predict(self, history):
        vec = fit_ssvi(self.k, self.t, history[-1], self.gamma).to_vector()
        return self.render(self.a + self.b * vec)

    def predict_batch(self, vols, idx, params: np.ndarray | None = None):
        params = self.params_for(vols) if params is None else params
        return np.stack([self.render(self.a + self.b * params[i]) for i in idx])


# ---------------------------------------------------------------- neural models


@dataclass
class TrainConfig:
    lookback: int = 5
    epochs: int = 80
    batch_size: int = 64
    lr: float = 2e-3
    weight_decay: float = 1e-5
    arb_weight: float = 0.0
    patience: int = 12
    seed: int = 0


def _windows(vols: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(lookback - 1, len(vols) - 1)
    x = np.stack([vols[i - lookback + 1 : i + 1] for i in idx])
    y = vols[idx + 1]
    return x, y


class _CNN(nn.Module):
    def __init__(self, lookback: int, width: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(lookback, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, 1, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


class _NeuralBase(Forecaster):
    def __init__(self, k: np.ndarray, t: np.ndarray, cfg: TrainConfig | None = None):
        self.k, self.t = k, t
        self.cfg = cfg or TrainConfig()
        self.lookback = self.cfg.lookback
        self.history: list[dict[str, float]] = []

    def _train_loop(self, model, make_pred, x_tr, y_tr, x_va, y_va):
        cfg = self.cfg
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
        kt = torch.tensor(self.k, dtype=torch.float32)
        tt = torch.tensor(self.t, dtype=torch.float32)
        best, best_state, bad = np.inf, None, 0
        gen = torch.Generator().manual_seed(cfg.seed)
        for epoch in range(cfg.epochs):
            model.train()
            perm = torch.randperm(len(x_tr), generator=gen)
            for s in range(0, len(perm), cfg.batch_size):
                b = perm[s : s + cfg.batch_size]
                pred = make_pred(model, x_tr[b])
                loss = torch.mean((pred - y_tr[b]) ** 2) * 1e4  # vol points squared
                if cfg.arb_weight > 0:
                    loss = loss + cfg.arb_weight * arbitrage_penalty(pred, kt, tt)
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                va = float(torch.sqrt(torch.mean((make_pred(model, x_va) - y_va) ** 2)) * 100)
            self.history.append({"epoch": epoch, "val_rmse_volpts": va})
            if va < best - 1e-5:
                best, bad = va, 0
                best_state = {n: p.detach().clone() for n, p in model.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        return best


class SurfaceCNN(_NeuralBase):
    """Conv net over the (maturity x strike) grid. Channels are the last L days.

    Predicts the change from today's surface (residual), so an untrained net equals
    persistence. Optional arbitrage hinge penalty in the loss.
    """

    def __init__(self, k, t, cfg=None, name: str | None = None):
        super().__init__(k, t, cfg)
        self.name = name or ("cnn_arb" if self.cfg.arb_weight > 0 else "cnn")

    def _prep(self, x: np.ndarray) -> torch.Tensor:
        return torch.tensor((x - self.mu) / self.sd, dtype=torch.float32)

    def fit(self, train, val=None):
        torch.manual_seed(self.cfg.seed)
        self.mu, self.sd = float(train.mean()), float(train.std())
        val = train[-len(train) // 5 :] if val is None else val
        xtr, ytr = _windows(train, self.lookback)
        xva, yva = _windows(val, self.lookback)
        self.model = _CNN(self.lookback)
        last_tr = torch.tensor(xtr[:, -1], dtype=torch.float32)
        last_va = torch.tensor(xva[:, -1], dtype=torch.float32)
        xtr_t = torch.cat([self._prep(xtr), last_tr.unsqueeze(1)], dim=1)
        xva_t = torch.cat([self._prep(xva), last_va.unsqueeze(1)], dim=1)

        self.best_val = self._train_loop(
            self.model,
            self._forward,
            xtr_t,
            torch.tensor(ytr, dtype=torch.float32),
            xva_t,
            torch.tensor(yva, dtype=torch.float32),
        )
        return self

    @staticmethod
    def _forward(model, xb):
        return xb[:, -1] + 0.01 * model(xb[:, :-1])

    def predict_batch(self, vols, idx):
        x = np.stack([vols[i - self.lookback + 1 : i + 1] for i in idx])
        with torch.no_grad():
            delta = self.model(self._prep(x)).numpy()
        return x[:, -1] + 0.01 * delta

    def predict(self, history):
        return self.predict_batch(history, np.array([len(history) - 1]))[0]


def torch_ssvi_surface(
    vec: torch.Tensor, k: torch.Tensor, t: torch.Tensor, gamma: float
) -> torch.Tensor:
    """Differentiable SSVI: vec (B, n_t + 2) in unconstrained coordinates -> vols (B, n_t, n_k)."""
    n_t = len(t)
    theta = torch.cumsum(torch.exp(vec[:, :n_t]), dim=1)
    rho = torch.tanh(vec[:, n_t]).unsqueeze(1).unsqueeze(2)
    eta = torch.exp(vec[:, n_t + 1]).unsqueeze(1).unsqueeze(2)
    eta = torch.minimum(eta, 1.98 / (1 + rho.abs()))
    th = theta.unsqueeze(2)
    phi = eta / (th**gamma * (1 + th) ** (1 - gamma))
    pk = phi * k[None, None, :]
    w = 0.5 * th * (1 + rho * pk + torch.sqrt((pk + rho) ** 2 + 1 - rho**2))
    return torch.sqrt(torch.clamp(w, min=1e-10) / t[None, :, None])


class SSVIMLP(_NeuralBase):
    """MLP on the last L days of SSVI parameters; outputs tomorrow's parameters.

    Trained on surface vols through a differentiable SSVI renderer, so the forecast is
    a valid SSVI surface (calendar-free and butterfly-free by construction).
    """

    name = "ssvi_mlp"

    def __init__(self, k, t, cfg=None, gamma: float = 0.4, ar: SSVIParamAR | None = None):
        super().__init__(k, t, cfg)
        self.gamma = gamma
        self.ar = ar or SSVIParamAR(k, t, gamma)

    def fit(self, train, val=None):
        torch.manual_seed(self.cfg.seed)
        val = train[-len(train) // 5 :] if val is None else val
        p_tr, p_va = self.ar.params_for(train), self.ar.params_for(val)
        self.pmu, self.psd = p_tr.mean(0), p_tr.std(0) + 1e-6
        dim = p_tr.shape[1]
        self.model = nn.Sequential(
            nn.Linear(dim * self.lookback, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, dim),
        )
        nn.init.zeros_(self.model[-1].weight)
        nn.init.zeros_(self.model[-1].bias)
        self.kt = torch.tensor(self.k, dtype=torch.float32)
        self.tt = torch.tensor(self.t, dtype=torch.float32)

        def pack(p, vols):
            xp, _ = _windows(p, self.lookback)
            _, y = _windows(vols, self.lookback)
            z = (xp - self.pmu) / self.psd
            x = np.concatenate([z.reshape(len(z), -1), xp[:, -1]], axis=1)
            return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

        xtr, ytr = pack(p_tr, train)
        xva, yva = pack(p_va, val)
        self._n_in = dim * self.lookback
        self.best_val = self._train_loop(self.model, self._forward, xtr, ytr, xva, yva)
        return self

    def _forward(self, model, xb):
        n_in = self._n_in
        scale = torch.tensor(self.psd, dtype=torch.float32)
        vec = xb[:, n_in:] + 0.1 * model(xb[:, :n_in]) * scale
        return torch_ssvi_surface(vec, self.kt, self.tt, self.gamma)

    def predict_batch(self, vols, idx, params: np.ndarray | None = None):
        p = self.ar.params_for(vols) if params is None else params
        xp = np.stack([p[i - self.lookback + 1 : i + 1] for i in idx])
        z = (xp - self.pmu) / self.psd
        x = np.concatenate([z.reshape(len(z), -1), xp[:, -1]], axis=1)
        with torch.no_grad():
            return (
                self._forward(self.model, torch.tensor(x, dtype=torch.float32))
                .numpy()
                .astype(float)
            )

    def predict(self, history):
        return self.predict_batch(history, np.array([len(history) - 1]))[0]
