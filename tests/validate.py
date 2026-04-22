"""
validate.py — Smoke-tests every indicator on real Binance BTC/USDT data.

Fetches ~30 days of 5m and 15m OHLCV via Binance public REST (no key),
runs every signal, and prints a summary table of event counts so the user
can spot-check vs. their TradingView chart.
"""
from __future__ import annotations
import sys
from pathlib import Path
import json
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import indicators as ind
import cisd_engine as cisd_mod
import liquidity_lines as liq_mod
import htf_poi_mapper as htf_mod


# Binance / Bybit are geo-restricted from this sandbox. We fall back to
# Coinbase Exchange's public candles API (300 bars/call, free).
COINBASE_URL = "https://api.exchange.coinbase.com/products/{product}/candles"
_CB_GRAN = {
    "1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 21600, "1d": 86400,
}
_CB_PRODUCT = {
    "BTCUSDT": "BTC-USD", "BTCUSD": "BTC-USD",
    "ETHUSDT": "ETH-USD", "SOLUSDT": "SOL-USD", "XRPUSDT": "XRP-USD",
}


def fetch_binance(symbol: str = "BTCUSDT", interval: str = "5m",
                  limit: int = 300, end_ts_s: int | None = None) -> pd.DataFrame:
    """Fetch OHLCV from Coinbase Exchange (fallback — 300 bars max per call)."""
    product = _CB_PRODUCT.get(symbol, symbol.replace("USDT", "-USD"))
    gran = _CB_GRAN[interval]
    url = COINBASE_URL.format(product=product) + f"?granularity={gran}"
    if end_ts_s:
        end = datetime.fromtimestamp(end_ts_s, tz=timezone.utc).isoformat()
        start = datetime.fromtimestamp(end_ts_s - gran * 300, tz=timezone.utc).isoformat()
        url += f"&start={start}&end={end}"
    req = urllib.request.Request(url, headers={"User-Agent": "scalper/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        rows = json.loads(r.read())
    # Coinbase returns [time, low, high, open, close, volume] — newest first
    df = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"])
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.set_index("time").sort_index().tz_convert("America/New_York")
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    return df[["open", "high", "low", "close", "volume"]]


def fetch_range(symbol: str, interval: str, bars_needed: int) -> pd.DataFrame:
    import time
    gran = _CB_GRAN[interval]
    dfs = []
    end_ts = None
    target_pages = max(1, bars_needed // 300 + 1)
    for _ in range(target_pages):
        chunk = fetch_binance(symbol, interval, 300, end_ts)
        if chunk.empty:
            break
        dfs.append(chunk)
        end_ts = int(chunk.index[0].tz_convert("UTC").timestamp()) - 1
        time.sleep(0.35)   # avoid 10-req/sec limit
    full = pd.concat(dfs).sort_index().drop_duplicates()
    return full.tail(bars_needed)


def summarize(name: str, df: pd.DataFrame | pd.Series, filter_col=None):
    if isinstance(df, pd.Series):
        n = int((df != 0).sum())
        first = df[df != 0].index.min() if n else None
        last = df[df != 0].index.max() if n else None
        print(f"  {name:30s} n={n:4d}   first={first}   last={last}")
        return
    n = len(df) if filter_col is None else int(df[filter_col].sum())
    first = df.index.min() if len(df) else None
    last = df.index.max() if len(df) else None
    print(f"  {name:30s} n={n:4d}   first={first}   last={last}")


def run():
    print("=" * 74)
    print("FETCHING — BTCUSDT 5m (≈30 days = ~8640 bars)")
    print("=" * 74)
    df_5m  = fetch_range("BTCUSDT", "5m",  8640)
    print(f"  got {len(df_5m)} bars  |  {df_5m.index.min()} → {df_5m.index.max()}")

    print("\nFETCHING — BTCUSDT 15m (≈60 days = ~5760 bars)")
    df_15m = fetch_range("BTCUSDT", "15m", 5760)
    print(f"  got {len(df_15m)} bars")

    print("\nFETCHING — BTCUSDT 1h, 4h, 1d")
    df_1h  = fetch_range("BTCUSDT", "1h",  2000)
    df_4h  = fetch_range("BTCUSDT", "4h",  1000)
    df_1d  = fetch_range("BTCUSDT", "1d",  500)
    print(f"  1h={len(df_1h)} 4h={len(df_4h)} 1d={len(df_1d)}")

    print("\n" + "=" * 74)
    print("INDICATOR SIGNAL COUNTS")
    print("=" * 74)

    # ---- Swing points
    sp = ind.swing_points(df_5m, n=2)
    summarize("swing_high  (5m, n=2)", sp, "swing_high")
    summarize("swing_low   (5m, n=2)", sp, "swing_low")

    # ---- BOS / CHoCH
    bc = ind.detect_bos_choch(df_5m, size=5)
    print(f"  bos_bullish                    n={(bc['bos']==+1).sum():4d}")
    print(f"  bos_bearish                    n={(bc['bos']==-1).sum():4d}")
    print(f"  choch_bullish                  n={(bc['choch']==+1).sum():4d}")
    print(f"  choch_bearish                  n={(bc['choch']==-1).sum():4d}")

    # ---- Order blocks
    ob_status, blocks = ind.calculate_orderblock(df_5m)
    bull_obs = [b for b in blocks if b.bias == +1]
    bear_obs = [b for b in blocks if b.bias == -1]
    print(f"  order_blocks_bullish           n={len(bull_obs):4d}   "
          f"mitigated={sum(1 for b in bull_obs if b.mitigated)}")
    print(f"  order_blocks_bearish           n={len(bear_obs):4d}   "
          f"mitigated={sum(1 for b in bear_obs if b.mitigated)}")

    # ---- FVG
    fvg = ind.detect_fvg(df_5m)
    summarize("fvg_bullish", fvg, "fvg_bull")
    summarize("fvg_bearish", fvg, "fvg_bear")

    # ---- Equal H/L
    eq = ind.detect_equal_hl(df_5m)
    summarize("equal_highs (EQH)", eq, "eqh")
    summarize("equal_lows  (EQL)", eq, "eql")

    # ---- CISD
    c5  = ind.detect_cisd(df_5m,  timeframe="5m")
    c15 = ind.detect_cisd(df_15m, timeframe="15m")
    summarize("cisd_5m_signals", c5)
    summarize("cisd_15m_signals", c15)

    # ---- Liquidity lines + sweeps
    lines = liq_mod.build_lines(df_5m)
    print(f"  liquidity_lines_built          n={len(lines):4d}")
    sweeps = liq_mod.detect_sweeps(df_5m, lines, symbol="BTCUSDT")
    print(f"  liquidity_sweeps (5m)          n={len(sweeps):4d}")
    if len(sweeps):
        print(f"    by type: {sweeps['sweep_type'].value_counts().to_dict()}")

    # ---- HTF POI
    poi = htf_mod.build_poi_map(df_1d, df_4h, df_1h)
    print(f"  htf_poi_zones                  n={len(poi):4d}")
    if len(poi):
        print(f"    by type: {poi['poi_type'].value_counts().to_dict()}")
    poi_sweeps = htf_mod.detect_poi_sweeps(df_5m, poi.head(200), symbol="BTCUSDT")
    print(f"  htf_poi_sweeps                 n={len(poi_sweeps):4d}")

    # ---- Daily bias
    bias = ind.daily_bias(df_1d)
    print(f"  daily_bias_total_days          n={len(bias):4d}")
    print(f"    scenarios: {bias['scenario_id'].value_counts().sort_index().to_dict()}")
    print(f"    bias:      {bias['bias'].value_counts().to_dict()}")

    print("\n" + "=" * 74)
    print("ALL INDICATORS EXECUTED SUCCESSFULLY — signal generation is live.")
    print("=" * 74)

    # Spot-check: dump a few CISD signals with context
    print("\nCISD 5m signal preview (first 5):")
    fires = c5[c5 != 0].head(5)
    for ts, val in fires.items():
        direction = "bullish" if val == 1 else "bearish"
        price = df_5m.loc[ts, "close"]
        print(f"  {ts}  {direction:8s}  close={price:,.2f}")

    print("\nSweep preview (first 5):")
    if len(sweeps):
        print(sweeps.head(5).to_string(index=False))


if __name__ == "__main__":
    run()
