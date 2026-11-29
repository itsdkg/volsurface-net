"""Charts written to docs/ (matplotlib, static PNG)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)
DIV = LinearSegmentedColormap.from_list(
    "div", ["#184f95", "#6da7ec", "#f0efec", "#ec8a89", "#b32e2d"]
)


def _style():
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK2,
            "text.color": INK,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.grid": False,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def surface_3d(vols: np.ndarray, k: np.ndarray, t: np.ndarray, title: str, path: Path) -> None:
    _style()
    fig = plt.figure(figsize=(7.5, 5.2))
    ax = fig.add_subplot(projection="3d")
    kk, tt = np.meshgrid(k, t)
    ax.plot_surface(
        kk,
        tt * 12,
        vols * 100,
        cmap=SEQ,
        edgecolor="#ffffff",
        linewidth=0.4,
        antialiased=True,
        alpha=0.95,
    )
    ax.set_xlabel("log-moneyness k = ln(K/F)")
    ax.set_ylabel("maturity (months)")
    ax.set_zlabel("implied vol (%)")
    ax.set_title(title)
    ax.view_init(elev=26, azim=-55)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.98, 0.98, 0.98, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _heat(ax, data, k, t, cmap, norm=None, title="", fmt="{:.1f}"):
    im = ax.imshow(data, cmap=cmap, norm=norm, aspect="auto", origin="lower")
    ax.set_xticks(range(len(k)), [f"{x:.2f}" for x in k], rotation=60, fontsize=7)
    ax.set_yticks(range(len(t)), [f"{x * 12:.0f}m" for x in t], fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("k")
    return im


def forecast_vs_actual(actual, preds: dict[str, np.ndarray], k, t, date: str, path: Path) -> None:
    """Row 1: actual surface and each forecast (vol %). Row 2: forecast minus actual."""
    _style()
    names = list(preds)
    n = len(names) + 1
    fig, axes = plt.subplots(2, n, figsize=(3.1 * n, 6.4), constrained_layout=True)
    vmin, vmax = actual.min() * 100, actual.max() * 100
    for m in [actual, *preds.values()]:
        vmin, vmax = min(vmin, m.min() * 100), max(vmax, m.max() * 100)
    im = _heat(axes[0, 0], actual * 100, k, t, SEQ, plt.Normalize(vmin, vmax), f"actual {date}")
    axes[1, 0].axis("off")
    errs = {m: (p - actual) * 100 for m, p in preds.items()}
    lim = max(0.05, max(np.abs(e).max() for e in errs.values()))
    norm = TwoSlopeNorm(0, -lim, lim)
    for j, m in enumerate(names, start=1):
        _heat(axes[0, j], preds[m] * 100, k, t, SEQ, plt.Normalize(vmin, vmax), f"forecast: {m}")
        e = errs[m]
        ie = _heat(
            axes[1, j], e, k, t, DIV, norm, f"error: {m}\nRMSE {np.sqrt(np.mean(e**2)):.2f} vol pts"
        )
    fig.colorbar(im, ax=axes[0, :], shrink=0.8, label="implied vol (%)")
    fig.colorbar(ie, ax=axes[1, 1:], shrink=0.8, label="forecast - actual (vol pts)")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def error_by_bucket(results: dict, path: Path, models: list[str]) -> None:
    _style()
    buckets = list(results[models[0]]["rmse_by_bucket"])
    y = np.arange(len(buckets))
    h = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    for i, m in enumerate(models):
        vals = [results[m]["rmse_by_bucket"][b] for b in buckets]
        ax.barh(
            y + (i - (len(models) - 1) / 2) * h,
            vals,
            height=h * 0.9,
            color=SERIES[i % 8],
            label=m,
            edgecolor=SURFACE,
            linewidth=1,
        )
    ax.set_yticks(y, buckets, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("RMSE (vol points), one-day-ahead, test set")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Forecast error by maturity | moneyness bucket")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def factor_paths(dates, factors, names, path: Path) -> None:
    _style()
    fig, axes = plt.subplots(len(names), 1, figsize=(9, 1.6 * len(names)), sharex=True)
    x = np.arange(len(dates))
    labels = {
        "v_short": "short ATM vol (%)",
        "v_long": "long ATM vol (%)",
        "rho": "SSVI rho (skew)",
        "eta": "SSVI eta (curvature)",
    }
    for i, (ax, nme) in enumerate(zip(axes, names, strict=True)):
        series = np.sqrt(factors[:, i]) * 100 if nme.startswith("v_") else factors[:, i]
        ax.plot(x, series, color=SERIES[0], linewidth=1.2)
        ax.set_ylabel(labels.get(nme, nme), fontsize=8)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    step = max(1, len(dates) // 8)
    axes[-1].set_xticks(x[::step], [str(d)[:7] for d in dates[::step]], fontsize=8)
    axes[0].set_title("Synthetic factor paths (one simulated history)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def smiles(fits, path: Path, title: str) -> None:
    """Observed IV points and fitted SVI smiles per expiry (real snapshot)."""
    _style()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    show = fits[:: max(1, len(fits) // 6)][:6]
    for i, f in enumerate(show):
        lo, hi = (f.points[0].min(), f.points[0].max()) if f.points is not None else (-0.4, 0.25)
        kk = np.linspace(lo, hi, 200)
        vol = np.sqrt(np.maximum(f.svi.w(kk), 1e-12) / f.t) * 100
        ax.plot(kk, vol, color=SERIES[i], linewidth=2, label=f"{f.expiry} ({f.t * 12:.1f}m)")
        if f.points is not None:
            ax.scatter(
                f.points[0],
                f.points[1] * 100,
                color=SERIES[i],
                s=10,
                alpha=0.6,
                edgecolor=SURFACE,
                linewidth=0.3,
            )
    ax.set_xlabel("log-moneyness k = ln(K/F)")
    ax.set_ylabel("implied vol (%)")
    ax.set_title(title, fontsize=10)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
