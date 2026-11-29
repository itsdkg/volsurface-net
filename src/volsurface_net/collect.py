"""Daily option-chain snapshots from yfinance (free, delayed, unofficial).

Each run writes one gzipped CSV of every listed call and put plus a JSON sidecar with
the spot price and timestamp, under data/snapshots/<TICKER>/<YYYY-MM-DD>.*. Running it
once per trading day builds a real history over time. No broker, no account, no keys.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

CHAIN_COLUMNS = [
    "expiry",
    "type",
    "strike",
    "bid",
    "ask",
    "lastPrice",
    "volume",
    "openInterest",
    "impliedVolatility",
    "lastTradeDate",
]


TARGET_DAYS = (7, 14, 21, 30, 45, 60, 91, 122, 182, 273, 365, 456, 548)


def pick_expiries(expiries: list[str], today: date, targets=TARGET_DAYS) -> list[str]:
    """One listed expiry nearest to each target horizon, so the chain spans ~1.5 years
    without downloading every daily and weekly expiry."""
    if not expiries:
        return []
    days = np.array([(date.fromisoformat(e) - today).days for e in expiries])
    picked = {expiries[int(np.argmin(np.abs(days - tgt)))] for tgt in targets}
    return sorted(picked)


def fetch_chain(ticker: str, max_expiries: int = 16) -> tuple[pd.DataFrame, dict]:
    import yfinance as yf  # imported lazily so tests never touch the network

    tk = yf.Ticker(ticker)
    expiries = pick_expiries(list(tk.options), datetime.now(UTC).date())[:max_expiries]
    if not expiries:
        raise RuntimeError(f"yfinance returned no option expiries for {ticker}")
    frames = []
    for exp in expiries:
        chain = tk.option_chain(exp)
        for kind, df in (("C", chain.calls), ("P", chain.puts)):
            df = df.copy()
            df["expiry"] = exp
            df["type"] = kind
            frames.append(df[[c for c in CHAIN_COLUMNS if c in df.columns]])
    chain_df = pd.concat(frames, ignore_index=True)
    hist = tk.history(period="5d")
    spot = float(hist["Close"].iloc[-1]) if len(hist) else float("nan")
    meta = {
        "ticker": ticker,
        "spot": spot,
        "spot_date": str(hist.index[-1].date()) if len(hist) else None,
        "collected_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_rows": int(len(chain_df)),
        "n_expiries": len(expiries),
        "source": "yfinance (Yahoo Finance, delayed, unofficial)",
    }
    return chain_df, meta


def save_snapshot(chain: pd.DataFrame, meta: dict, data_dir: str | Path = "data") -> Path:
    tag = meta.get("spot_date") or datetime.now(UTC).date().isoformat()
    out_dir = Path(data_dir) / "snapshots" / meta["ticker"]
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{tag}.csv.gz"
    chain.to_csv(csv_path, index=False, compression="gzip")
    (out_dir / f"{tag}.json").write_text(json.dumps(meta, indent=2))
    return csv_path


def list_snapshots(ticker: str, data_dir: str | Path = "data") -> list[Path]:
    return sorted((Path(data_dir) / "snapshots" / ticker).glob("*.csv.gz"))


def load_snapshot(path: str | Path) -> tuple[pd.DataFrame, dict]:
    path = Path(path)
    meta_path = path.with_name(path.name.replace(".csv.gz", ".json"))
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return pd.read_csv(path), meta
