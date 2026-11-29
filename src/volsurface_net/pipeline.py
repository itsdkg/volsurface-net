"""Train / evaluate orchestration shared by the CLI."""

from __future__ import annotations

import json
import pickle
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from . import plots
from .evaluate import evaluate_predictions
from .models import (
    PCAVAR,
    SSVIMLP,
    Persistence,
    SSVIParamAR,
    SurfaceCNN,
    TrainConfig,
    fit_ssvi_series,
)

GAMMA = 0.45
MIN_REAL_DAYS = 60


def load_dataset(source: str, data_dir: str | Path = "data") -> dict[str, np.ndarray]:
    data_dir = Path(data_dir)
    path = (
        data_dir / "synthetic.npz" if source == "synth" else data_dir / "surfaces" / f"{source}.npz"
    )
    if not path.exists():
        hint = (
            "vs synth" if source == "synth" else f"vs collect {source} (daily) then vs fit {source}"
        )
        raise SystemExit(f"{path} not found. Run `{hint}` first.")
    with np.load(path, allow_pickle=False) as f:
        d = {key: f[key] for key in f.files}
    if source != "synth" and len(d["vols"]) < MIN_REAL_DAYS:
        raise SystemExit(
            f"{source}: only {len(d['vols'])} daily surfaces collected; need >= {MIN_REAL_DAYS} "
            "to train. Keep running `vs collect` each trading day."
        )
    return d


def split_indices(n: int, train: float = 0.70, val: float = 0.15) -> tuple[slice, slice, slice]:
    a, b = int(n * train), int(n * (train + val))
    return slice(0, a), slice(a, b), slice(b, n)


def build_models(k, t, epochs: int, lookback: int = 5) -> dict:
    ar = SSVIParamAR(k, t, GAMMA)
    return {
        "persistence": Persistence(),
        "pca_var": PCAVAR(None),
        "ssvi_ar": ar,
        "cnn": SurfaceCNN(k, t, TrainConfig(lookback=lookback, epochs=epochs, arb_weight=0.0)),
        "cnn_arb": SurfaceCNN(k, t, TrainConfig(lookback=lookback, epochs=epochs, arb_weight=1.0)),
        "ssvi_mlp": SSVIMLP(
            k, t, TrainConfig(lookback=lookback, epochs=epochs, lr=1e-3), GAMMA, ar
        ),
    }


def train(source: str, data_dir: str = "data", epochs: int = 80, log=print) -> Path:
    d = load_dataset(source, data_dir)
    vols, k, t = d["vols"], d["k"], d["t"]
    tr, va, _ = split_indices(len(vols))
    log(f"[train] {source}: {len(vols)} days, train {tr.stop}, val {va.stop - va.start}")
    t0 = time.time()
    params = fit_ssvi_series(vols, k, t, GAMMA)
    log(f"[train] SSVI fitted to every day in {time.time() - t0:.1f}s")
    models = build_models(k, t, epochs)
    ar: SSVIParamAR = models["ssvi_ar"]
    for seg in (tr, va, slice(0, len(vols))):
        ar.cache[hash(vols[seg].tobytes())] = params[seg]
    timings = {}
    for name, m in models.items():
        t0 = time.time()
        m.fit(vols[tr], vols[va])
        timings[name] = round(time.time() - t0, 2)
        extra = f", {m.n} components" if name == "pca_var" else ""
        extra += f", best val RMSE {m.best_val:.3f} vol pts" if hasattr(m, "best_val") else ""
        log(f"[train] {name:12s} fitted in {timings[name]:.1f}s{extra}")
    run_dir = Path(data_dir) / "runs" / source
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "models.pkl", "wb") as f:
        pickle.dump(
            {
                "models": models,
                "params": params,
                "timings": timings,
                "trained_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            },
            f,
        )
    log(f"[train] saved {run_dir / 'models.pkl'}")
    return run_dir


def evaluate(source: str, data_dir: str = "data", docs_dir: str = "docs", log=print) -> dict:
    d = load_dataset(source, data_dir)
    vols, k, t, dates = d["vols"], d["k"], d["t"], d["dates"]
    run_path = Path(data_dir) / "runs" / source / "models.pkl"
    if not run_path.exists():
        raise SystemExit(f"{run_path} not found. Run `vs train --source {source}` first.")
    with open(run_path, "rb") as f:
        run = pickle.load(f)
    models, params = run["models"], run["params"]
    _, _, te = split_indices(len(vols))
    idx = np.arange(te.start - 1, len(vols) - 1)  # forecast idx+1 from data up to idx
    actual = vols[idx + 1]
    preds = {}
    for name, m in models.items():
        if name in ("ssvi_ar", "ssvi_mlp"):
            preds[name] = m.predict_batch(vols, idx, params=params)
        else:
            preds[name] = m.predict_batch(vols, idx)
    clean = d["clean"][idx + 1] if "clean" in d else None
    res = evaluate_predictions(preds, actual, k, t, clean)
    res["_meta"] = {
        "source": source,
        "data": "synthetic SSVI factor model (vs synth)"
        if source == "synth"
        else "yfinance snapshots",
        "n_days": int(len(vols)),
        "test_days": int(len(idx)),
        "test_from": str(dates[idx[0] + 1]),
        "test_to": str(dates[idx[-1] + 1]),
        "evaluated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "trained_utc": run["trained_utc"],
        "fit_seconds": run["timings"],
    }
    docs = Path(docs_dir)
    docs.mkdir(parents=True, exist_ok=True)
    suffix = "" if source == "synth" else f"_{source}"
    (docs / f"results{suffix}.json").write_text(json.dumps(res, indent=2))
    (docs / f"results{suffix}.md").write_text(results_markdown(res))
    names = list(models)
    plots.error_by_bucket(res, docs / f"error_by_bucket{suffix}.png", names)
    # Showcase day: the largest one-day ATM move in the test set.
    atm = np.argmin(np.abs(k))
    move = np.abs(actual[:, 0, atm] - vols[idx, 0, atm])
    j = int(np.argmax(move))
    best_neural = min(("cnn", "cnn_arb", "ssvi_mlp"), key=lambda m: res[m]["rmse_volpts"])
    show = {m: preds[m][j] for m in ("persistence", "ssvi_ar", best_neural)}
    plots.forecast_vs_actual(
        actual[j], show, k, t, str(dates[idx[j] + 1]), docs / f"forecast_vs_actual{suffix}.png"
    )
    plots.surface_3d(
        actual[j],
        k,
        t,
        f"Implied-vol surface, {source}, {dates[idx[j] + 1]}",
        docs / f"surface_3d{suffix}.png",
    )
    log(results_markdown(res))
    return res


def results_markdown(res: dict) -> str:
    meta = res["_meta"]
    has_clean = any("rmse_vs_clean_volpts" in v for kk, v in res.items() if not kk.startswith("_"))
    head = "| model | RMSE (vol pts) | MAE | " + ("RMSE vs noise-free | " if has_clean else "")
    head += "DM t vs persistence | days better | surfaces with arb | butterfly cell rate |"
    lines = [
        f"Source: {meta['data']}. Test {meta['test_from']} to {meta['test_to']} "
        f"({meta['test_days']} one-day-ahead forecasts). Evaluated {meta['evaluated_utc']}.",
        "",
        head,
        "|" + "---|" * (head.count("|") - 1),
    ]
    for m, r in res.items():
        if m.startswith("_"):
            continue
        dm = r.get("dm_vs_persistence")
        row = f"| {m} | {r['rmse_volpts']:.3f} | {r['mae_volpts']:.3f} | "
        if has_clean:
            row += f"{r['rmse_vs_clean_volpts']:.3f} | "
        row += (
            f"{dm['t']:+.2f} (p={dm['p']:.3f}) | {dm['share_days_better']:.0%} | "
            if dm
            else "n/a | n/a | "
        )
        row += f"{r['arbitrage']['surfaces_with_any']:.1%} | {r['arbitrage']['butterfly_cell_rate']:.2%} |"
        lines.append(row)
    a = res["_actual_arbitrage"]
    lines += [
        "",
        f"Observed (actual) surfaces with any violation: {a['surfaces_with_any']:.1%} "
        f"(butterfly cell rate {a['butterfly_cell_rate']:.2%}, calendar {a['calendar_cell_rate']:.2%}).",
    ]
    return "\n".join(lines) + "\n"
