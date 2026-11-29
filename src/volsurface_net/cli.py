"""Command line: vs synth | collect | fit | train | evaluate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DISCLAIMER = "For research and education. Not investment advice."


def cmd_synth(a) -> None:
    from . import plots
    from .arbitrage import violation_rate
    from .synth import SynthConfig, save, simulate

    d = simulate(SynthConfig(n_days=a.days, seed=a.seed))
    out = Path(a.data_dir) / "synthetic.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    save(d, str(out))
    vr = violation_rate(d["clean"], d["k"], d["t"])
    print(f"wrote {out}: {len(d['vols'])} days on a {d['vols'].shape[1]}x{d['vols'].shape[2]} grid")
    print(f"noise-free surfaces with any static arbitrage: {vr['surfaces_with_any']:.1%}")
    if not a.no_plots:
        docs = Path(a.docs_dir)
        docs.mkdir(parents=True, exist_ok=True)
        plots.factor_paths(d["dates"], d["factors"], list(d["factor_names"]), docs / "factors.png")
        print(f"wrote {docs / 'factors.png'}")


def cmd_collect(a) -> None:
    from .collect import fetch_chain, save_snapshot

    chain, meta = fetch_chain(a.ticker, a.max_expiries)
    path = save_snapshot(chain, meta, a.data_dir)
    print(
        f"wrote {path}: {meta['n_rows']} quotes, {meta['n_expiries']} expiries, spot {meta['spot']:.2f}"
    )


def cmd_fit(a) -> None:
    from . import plots
    from .collect import list_snapshots, load_snapshot
    from .fit import fit_snapshot, slices_to_grid
    from .grid import DEFAULT_GRID

    snaps = list_snapshots(a.ticker, a.data_dir)
    if not snaps:
        raise SystemExit(
            f"no snapshots for {a.ticker} under {a.data_dir}/snapshots. Run `vs collect {a.ticker}`."
        )
    dates, grids, report = [], [], []
    fits = []
    for p in snaps:
        chain, meta = load_snapshot(p)
        asof = meta.get("spot_date") or p.name[:10]
        fits = fit_snapshot(chain, float(meta["spot"]), asof, rate=a.rate)
        if len(fits) < 2:
            print(f"skip {asof}: fewer than two usable expiries")
            continue
        grids.append(slices_to_grid(fits, DEFAULT_GRID))
        dates.append(asof)
        report.append(
            {
                "date": asof,
                "spot": meta["spot"],
                "slices": [
                    {
                        "expiry": f.expiry,
                        "t": round(f.t, 4),
                        "forward": round(f.forward, 3),
                        "discount": round(f.discount, 5),
                        "parity_slope_discount": round(f.parity_slope_discount, 5),
                        "n_quotes": f.n_quotes,
                        "rmse_vol_pts": round(f.rmse_vol * 100, 3),
                        "butterfly_ok": f.butterfly_ok,
                        "used_last_price": f.used_last_price,
                        "svi": f.svi.to_dict(),
                    }
                    for f in fits
                ],
            }
        )
        n_ok = sum(f.butterfly_ok for f in fits)
        print(
            f"{asof}: {len(fits)} expiries fitted, median SVI RMSE "
            f"{np.median([f.rmse_vol for f in fits]) * 100:.2f} vol pts, butterfly-free {n_ok}/{len(fits)}"
        )
    if not grids:
        raise SystemExit("no surfaces could be built")
    out = Path(a.data_dir) / "surfaces" / f"{a.ticker}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, dates=np.array(dates), vols=np.stack(grids), k=DEFAULT_GRID.k, t=DEFAULT_GRID.t
    )
    (out.parent / f"{a.ticker}_fits.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {out} ({len(grids)} daily surfaces)")
    if not a.no_plots:
        docs = Path(a.docs_dir)
        docs.mkdir(parents=True, exist_ok=True)
        plots.smiles(
            fits,
            docs / f"{a.ticker.lower()}_smiles.png",
            f"{a.ticker} implied vols (points) and SVI fits (lines), {dates[-1]}",
        )
        plots.surface_3d(
            grids[-1],
            DEFAULT_GRID.k,
            DEFAULT_GRID.t,
            f"{a.ticker} surface on the model grid, {dates[-1]}",
            docs / f"{a.ticker.lower()}_surface_3d.png",
        )
        print(f"wrote charts to {docs}")


def cmd_train(a) -> None:
    from .pipeline import train

    train(a.source, a.data_dir, a.epochs)


def cmd_evaluate(a) -> None:
    from .pipeline import evaluate

    evaluate(a.source, a.data_dir, a.docs_dir)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vs", description=f"volsurface-net. {DISCLAIMER}")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--docs-dir", default="docs")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="generate synthetic daily surfaces")
    s.add_argument("--days", type=int, default=2520)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--no-plots", action="store_true")
    s.set_defaults(func=cmd_synth)

    c = sub.add_parser("collect", help="save today's option chain snapshot from yfinance")
    c.add_argument("ticker")
    c.add_argument("--max-expiries", type=int, default=16)
    c.set_defaults(func=cmd_collect)

    f = sub.add_parser("fit", help="IV inversion + SVI fit of every saved snapshot")
    f.add_argument("ticker", nargs="?", default="SPY")
    f.add_argument("--rate", type=float, default=0.04, help="flat discount rate (decimal)")
    f.add_argument("--no-plots", action="store_true")
    f.set_defaults(func=cmd_fit)

    t = sub.add_parser("train", help="fit baselines and neural forecasters")
    t.add_argument("--source", default="synth", help="'synth' or a ticker with fitted surfaces")
    t.add_argument("--epochs", type=int, default=80)
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="test-set metrics and charts into docs/")
    e.add_argument("--source", default="synth")
    e.set_defaults(func=cmd_evaluate)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
