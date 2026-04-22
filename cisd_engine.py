"""
cisd_engine.py — CISD signal engine on 5m and 15m timeframes.

Thin wrapper around indicators.detect_cisd for live use + logging.
"""
from __future__ import annotations
from pathlib import Path
from datetime import datetime
from typing import Iterable
import pandas as pd

from indicators import detect_cisd
import config as C


def run_cisd(df: pd.DataFrame, timeframe: str = "5m", symbol: str = "") -> pd.DataFrame:
    """Run CISD detector and return event log rows."""
    series = detect_cisd(df, timeframe=timeframe)
    events = series[series != 0]
    rows = []
    for ts, val in events.items():
        rows.append({
            "timestamp": ts,
            "symbol": symbol,
            "timeframe": timeframe,
            "direction": int(val),
            "price": float(df.loc[ts, "close"]),
            "bar_index": int(df.index.get_loc(ts)),
        })
    return pd.DataFrame(rows)


def run_cisd_multi(df_5m: pd.DataFrame, df_15m: pd.DataFrame,
                   symbol: str) -> pd.DataFrame:
    """Run CISD on 5m and 15m independently and concatenate."""
    a = run_cisd(df_5m, timeframe="5m", symbol=symbol)
    b = run_cisd(df_15m, timeframe="15m", symbol=symbol)
    return pd.concat([a, b], ignore_index=True).sort_values("timestamp")


def append_to_log(events: pd.DataFrame,
                  path: Path = C.CISD_SIGNALS_CSV) -> None:
    header = not path.exists()
    events.to_csv(path, mode="a", header=header, index=False)
