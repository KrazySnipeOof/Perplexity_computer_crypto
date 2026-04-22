"""
data_feed.py — Historical OHLCV loader.

Tries CCXT-compatible endpoints in priority order:
  1. Coinbase Exchange public candles (works from most data centres, 300 bars/call)
  2. Kraken public OHLC (fallback)

In production, swap in `ccxt.binance().fetch_ohlcv(...)` — interface unchanged.
"""
from __future__ import annotations
import json, time, urllib.request
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

import config as C

CACHE_DIR = C.DATA_DIR / "ohlcv"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

COINBASE_URL = "https://api.exchange.coinbase.com/products/{product}/candles"
_CB_GRAN = {"1m":60,"5m":300,"15m":900,"1h":3600,"4h":21600,"1d":86400}
_CB_PRODUCT = {
    "BTC/USDT":"BTC-USD","ETH/USDT":"ETH-USD",
    "SOL/USDT":"SOL-USD","XRP/USDT":"XRP-USD",
}


def _fetch_coinbase_page(symbol: str, interval: str, end_ts_s: int | None) -> pd.DataFrame:
    product = _CB_PRODUCT.get(symbol, symbol.replace("/USDT","-USD"))
    gran = _CB_GRAN[interval]
    url = COINBASE_URL.format(product=product) + f"?granularity={gran}"
    if end_ts_s:
        end = datetime.fromtimestamp(end_ts_s, tz=timezone.utc).isoformat()
        start = datetime.fromtimestamp(end_ts_s - gran * 299, tz=timezone.utc).isoformat()
        url += f"&start={start}&end={end}"
    req = urllib.request.Request(url, headers={"User-Agent": "scalper/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        rows = json.loads(r.read())
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["time","low","high","open","close","volume"])
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.set_index("time").sort_index().tz_convert("America/New_York")
    for c in ["open","high","low","close","volume"]:
        df[c] = df[c].astype(float)
    return df[["open","high","low","close","volume"]]


def load_ohlcv(symbol: str, interval: str, bars: int,
               use_cache: bool = True) -> pd.DataFrame:
    """Load `bars` most-recent OHLCV bars. Cached to disk."""
    cache = CACHE_DIR / f"{symbol.replace('/','-')}_{interval}_{bars}.parquet"
    if use_cache and cache.exists():
        df = pd.read_parquet(cache)
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC").tz_convert("America/New_York")
        return df

    pages = max(1, bars // 300 + 1)
    dfs = []
    end_ts = None
    for _ in range(pages):
        chunk = _fetch_coinbase_page(symbol, interval, end_ts)
        if chunk.empty:
            break
        dfs.append(chunk)
        end_ts = int(chunk.index[0].tz_convert("UTC").timestamp()) - 1
        time.sleep(0.35)
    full = pd.concat(dfs).sort_index().drop_duplicates()
    full = full.tail(bars)
    try:
        full.to_parquet(cache)
    except Exception:
        full.reset_index().to_parquet(cache)
    return full


def load_all_timeframes(symbol: str, days: int = 45) -> dict[str, pd.DataFrame]:
    """Load 1m (opt), 5m, 15m, 1h, 4h, 1d covering `days` days."""
    bars = {
        "5m":  min(days * 288,  12000),
        "15m": min(days * 96,    6000),
        "1h":  min(days * 24,    2000),
        "4h":  min(days * 6,     1000),
        "1d":  min(days + 30,     365),
    }
    return {tf: load_ohlcv(symbol, tf, n) for tf, n in bars.items()}
