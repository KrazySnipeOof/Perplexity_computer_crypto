"""
data_loader.py — Local OHLCV loader (Phase 4 REDO).

Replaces data_feed.py. Reads pre-provided 1-minute .txt files from
`data/ohlcv/`, resamples to 5m / 15m / 1h / 4h / 1d, converts timestamps
from UTC to America/New_York (Eastern Time), validates columns, handles
small gaps (forward-fill ≤3 bars, drop >3 bars), and caches parquet.

Input format (Binance-style semicolon CSV, no header):
    YYYYMMDD HHMMSS;open;high;low;close;volume

Public API (signature-compatible with data_feed for drop-in swap):
    load_ohlcv(symbol, interval, bars=None, years=None, use_cache=True)
    load_all_timeframes(symbol, years=None, days=None)
    list_available_data()
    summary_table()
"""
from __future__ import annotations
import re
from pathlib import Path
from typing import Iterable
import numpy as np
import pandas as pd

import config as C

# ------------------------------------------------------------------ paths
RAW_DIR = C.DATA_DIR / "ohlcv"
CACHE_DIR = C.DATA_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

REQUIRED_COLS = ["open", "high", "low", "close", "volume"]
REQUIRED_GAPS_FFILL_LIMIT = 3  # bars

# Normalize symbol form: "BTC/USDT" -> "BTCUSDT"
def _to_flat(sym: str) -> str:
    return sym.replace("/", "").replace("-", "").upper()

def _to_slash(sym: str) -> str:
    s = _to_flat(sym)
    for base in ("BTC","ETH","SOL","XRP"):
        if s.startswith(base):
            return f"{base}/USDT"
    return sym


# ------------------------------------------------------------------ parse
_FNAME_RE = re.compile(r"^([A-Z]+USDT)_(\d{4})_(?:minute|1m)\.txt$", re.IGNORECASE)

def _parse_raw_file(path: Path) -> pd.DataFrame:
    """Parse a Binance-style minute .txt into a 1m OHLCV DataFrame (tz-aware UTC)."""
    df = pd.read_csv(
        path,
        sep=";",
        header=None,
        names=["ts", "open", "high", "low", "close", "volume"],
        dtype={"ts": str},
        engine="c",
    )
    df["timestamp"] = pd.to_datetime(df["ts"], format="%Y%m%d %H%M%S", utc=True)
    df = df.drop(columns=["ts"]).set_index("timestamp").sort_index()
    for c in REQUIRED_COLS:
        df[c] = df[c].astype(float)
    return df[REQUIRED_COLS]


def _discover_raw() -> dict[str, dict[int, Path]]:
    """Return {symbol_flat: {year: path}} for all raw 1m files."""
    out: dict[str, dict[int, Path]] = {}
    if not RAW_DIR.exists():
        return out
    for p in RAW_DIR.iterdir():
        m = _FNAME_RE.match(p.name)
        if not m:
            continue
        sym = m.group(1).upper()
        year = int(m.group(2))
        out.setdefault(sym, {})[year] = p
    return out


# ------------------------------------------------------------------ pipeline
def _validate_and_clean(df: pd.DataFrame, interval: str) -> tuple[pd.DataFrame, dict]:
    """Validate columns, reindex to regular grid, forward-fill small gaps."""
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df.empty:
        return df, {"rows": 0, "gaps_ffilled": 0, "gaps_dropped": 0}

    freq = {"1m":"1min","5m":"5min","15m":"15min","1h":"1h","4h":"4h","1d":"1D"}[interval]
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq=freq, tz=df.index.tz)
    missing_before = full_idx.difference(df.index)
    df = df.reindex(full_idx)

    # Forward-fill small gaps (≤ N bars)
    mask_nan = df["close"].isna()
    df[REQUIRED_COLS] = df[REQUIRED_COLS].ffill(limit=REQUIRED_GAPS_FFILL_LIMIT)
    # Drop any still-NaN rows (gaps > N)
    still_nan_count = int(df["close"].isna().sum())
    df = df.dropna(subset=["close"])

    stats = {
        "rows": len(df),
        "gaps_ffilled": int(mask_nan.sum() - still_nan_count),
        "gaps_dropped": still_nan_count,
        "missing_before_ffill": len(missing_before),
    }
    return df, stats


def _resample_1m_to(df_1m: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Resample 1m OHLCV -> target interval."""
    if interval == "1m":
        return df_1m
    freq = {"5m":"5min","15m":"15min","1h":"1h","4h":"4h","1d":"1D"}[interval]
    agg = {"open":"first","high":"max","low":"min","close":"last","volume":"sum"}
    r = df_1m.resample(freq, label="left", closed="left").agg(agg).dropna(subset=["close"])
    return r


def _cache_path(symbol: str, interval: str) -> Path:
    return CACHE_DIR / f"{_to_flat(symbol)}_{interval}.parquet"


def _build_symbol_cache(symbol: str, interval: str) -> pd.DataFrame:
    """Build cached parquet for (symbol, interval) by concatenating all yearly 1m files."""
    sym = _to_flat(symbol)
    raw = _discover_raw().get(sym, {})
    if not raw:
        raise FileNotFoundError(f"No raw 1m files for {sym} under {RAW_DIR}")
    frames = []
    for yr in sorted(raw):
        frames.append(_parse_raw_file(raw[yr]))
    df_1m_utc = pd.concat(frames).sort_index()
    df_1m_utc = df_1m_utc[~df_1m_utc.index.duplicated(keep="first")]

    df = _resample_1m_to(df_1m_utc, interval)
    # Convert UTC -> Eastern
    df = df.tz_convert("America/New_York")
    df, _ = _validate_and_clean(df, interval)
    out = _cache_path(symbol, interval)
    df.to_parquet(out)
    return df


# ------------------------------------------------------------------ public API
def load_ohlcv(symbol: str, interval: str,
               bars: int | None = None,
               start: str | None = None,
               end: str | None = None,
               use_cache: bool = True) -> pd.DataFrame:
    """
    Load OHLCV for `symbol` at `interval` (1m/5m/15m/1h/4h/1d), tz=America/New_York.

    Returns DataFrame with columns [open, high, low, close, volume] indexed by timestamp.
    """
    cache = _cache_path(symbol, interval)
    if use_cache and cache.exists():
        df = pd.read_parquet(cache)
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC").tz_convert("America/New_York")
    else:
        df = _build_symbol_cache(symbol, interval)

    if start:
        df = df[df.index >= pd.Timestamp(start, tz="America/New_York")]
    if end:
        df = df[df.index <= pd.Timestamp(end, tz="America/New_York")]
    if bars and len(df) > bars:
        df = df.tail(bars)
    return df


def load_all_timeframes(symbol: str,
                        years: Iterable[int] | None = None,
                        days: int | None = None,
                        start: str | None = None,
                        end: str | None = None) -> dict[str, pd.DataFrame]:
    """Return {tf: DataFrame} for all timeframes needed by the strategy."""
    tfs = ["5m", "15m", "1h", "4h", "1d"]
    out = {}
    # compute start from days or years if given
    if start is None and days is not None:
        end_ts = pd.Timestamp.now(tz="America/New_York") if end is None else pd.Timestamp(end, tz="America/New_York")
        start = (end_ts - pd.Timedelta(days=days)).isoformat()
    for tf in tfs:
        out[tf] = load_ohlcv(symbol, tf, start=start, end=end)
    return out


def list_available_data() -> pd.DataFrame:
    """Return a manifest of discovered raw files."""
    raw = _discover_raw()
    rows = []
    for sym, years in raw.items():
        for yr, p in sorted(years.items()):
            rows.append({"symbol": sym, "year": yr, "file": p.name,
                         "size_mb": round(p.stat().st_size/1024/1024, 1)})
    return pd.DataFrame(rows)


def summary_table() -> pd.DataFrame:
    """Summary of each symbol's date range, bars per TF, quality flags."""
    rows = []
    raw = _discover_raw()
    for sym in sorted(raw):
        slash = _to_slash(sym)
        try:
            df = load_ohlcv(slash, "1m")
        except Exception as e:
            rows.append({"symbol": sym, "error": str(e)})
            continue
        rows.append({
            "symbol": sym,
            "years": sorted(raw[sym].keys()),
            "start": df.index.min(),
            "end": df.index.max(),
            "bars_1m": len(df),
            "bars_5m": len(load_ohlcv(slash, "5m")),
            "bars_15m": len(load_ohlcv(slash, "15m")),
            "bars_1d": len(load_ohlcv(slash, "1d")),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("[discover]")
    print(list_available_data().to_string(index=False))
    print()
    print("[build cache + summary] ...")
    print(summary_table().to_string(index=False))
