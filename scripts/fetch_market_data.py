"""Download the real index data of the calibrated simulation (D-093) once, and freeze it.

    python scripts/fetch_market_data.py

Writes data/market/prices.parquet (columns: date, ticker, close; long format, one row per ticker and trading day) and
data/market/manifest.json (SHA-256 of the parquet file, yfinance version, download time, and per ticker the first and
last date, the number of days and how many rows the cleaning dropped). Refuses to run if the file already exists: the
data is downloaded once and every later step reads only the frozen file.

Cleaning, as fixed in D-093: duplicate dates and missing or non-positive closes are dropped, nothing else. The risk-free
series (^IRX) is stored as downloaded (annual percent); the conversion to a daily rate happens where it is used.
No return of any series is computed or printed here.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yaml
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs" / "calibrated.yaml").read_text(encoding="utf-8"))
OUT = ROOT / "data" / "market"
PRICES, MANIFEST = OUT / "prices.parquet", OUT / "manifest.json"


def all_tickers() -> list[str]:
    return [t for group in CFG["tickers"].values() for t in group] + [CFG["risk_free"]]


def clean(raw: pd.DataFrame, ticker: str) -> tuple[pd.DataFrame, dict]:
    """Daily closes of one ticker, cleaned as D-093 says, and what the cleaning did."""
    n0 = len(raw)
    s = raw["Close"].copy()
    s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
    dup = int(s.index.duplicated(keep="first").sum())
    s = s[~s.index.duplicated(keep="first")]
    bad = int((s.isna() | (s <= 0)).sum())
    s = s[s.notna() & (s > 0)].sort_index()
    df = pd.DataFrame({"date": s.index, "ticker": ticker, "close": s.to_numpy(float)})
    return df, {"downloaded_rows": n0, "dropped_duplicate_dates": dup, "dropped_missing_or_nonpositive": bad,
                "days": len(df), "first": str(s.index[0].date()), "last": str(s.index[-1].date())}


def fetch(ticker: str) -> pd.DataFrame:
    end = (pd.Timestamp(CFG["end"]) + timedelta(days=1)).strftime("%Y-%m-%d")    # yfinance's end is exclusive
    raw = yf.Ticker(ticker).history(start=CFG["start"], end=end, auto_adjust=False, actions=False)
    if raw.empty:
        raise RuntimeError(f"{ticker}: no data returned")
    return raw


def main() -> None:
    if PRICES.exists() or MANIFEST.exists():
        sys.exit(f"{PRICES.relative_to(ROOT)} already exists: the data is downloaded once (D-093).")
    frames, info = [], {}
    for t in all_tickers():
        df, meta = clean(fetch(t), t)
        years = (pd.Timestamp(meta["last"]) - pd.Timestamp(meta["first"])).days / 365.25
        meta["years"] = round(years, 2)
        frames.append(df)
        info[t] = meta
        print(f"{t:>10}  {meta['first']} to {meta['last']}  {meta['days']:>6} days")
    data = pd.concat(frames, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    data.to_parquet(PRICES, index=False)
    sha = hashlib.sha256(PRICES.read_bytes()).hexdigest()
    manifest = {"decision": "D-093", "config": "configs/calibrated.yaml", "file": "data/market/prices.parquet",
                "sha256": sha, "rows": len(data), "source": "Yahoo Finance via yfinance",
                "yfinance": yf.__version__, "pandas": pd.__version__,
                "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "start": CFG["start"], "end": CFG["end"], "tickers": info}
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{len(data)} rows, sha256 {sha[:16]}..., written to {PRICES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
