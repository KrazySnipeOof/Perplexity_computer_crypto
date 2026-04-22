"""
liquidity_lines.py — Session H/L and PDH/PDL/PWH/PWL tracker + sweep detector.

Thin wrapper around indicators.build_liquidity_lines and
indicators.detect_liquidity_sweep. Provides a streaming-update helper for the
live trader so session highs/lows advance bar-by-bar without rebuilding the
full history.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import pandas as pd

from indicators import build_liquidity_lines, detect_liquidity_sweep, _in_session_et
import config as C


@dataclass
class SessionTracker:
    """Updates session high/low in real time for the live trader."""
    label: str
    start_hhmm: str
    end_hhmm: str
    current_high: float | None = None
    current_low:  float | None = None
    in_session:  bool = False

    def update(self, ts: pd.Timestamp, high: float, low: float) -> None:
        inside = _in_session_et(ts, self.start_hhmm, self.end_hhmm)
        if inside and not self.in_session:
            self.current_high = high
            self.current_low  = low
            self.in_session = True
        elif inside:
            self.current_high = max(self.current_high or high, high)
            self.current_low  = min(self.current_low  or low,  low)
        elif not inside and self.in_session:
            self.in_session = False  # session closed — levels frozen until reset


def build_lines(df: pd.DataFrame) -> pd.DataFrame:
    return build_liquidity_lines(df)


def detect_sweeps(df: pd.DataFrame, lines_df: pd.DataFrame, *,
                  symbol: str = "") -> pd.DataFrame:
    return detect_liquidity_sweep(df, lines_df, symbol=symbol)


def append_sweeps_to_log(events: pd.DataFrame,
                         path: Path = C.SWEEP_EVENTS_CSV) -> None:
    header = not path.exists()
    events.to_csv(path, mode="a", header=header, index=False)
