"""
indicators.py — Exclusive signal engine for the scalping system.

All strategies (A–G), the backtester, and the live trader import from here so
backtest / live signal consistency is guaranteed.

Ports the attached PineScript indicators to vectorized pandas/numpy:

    1.  swing_points          (Williams-fractal; Swing-pts.txt)
    2.  pivot_high / pivot_low
    3.  leg / structure_trend  (LuxAlgo leg() + getCurrentStructure)
    4.  detect_bos_choch       (Smart-Money-OB.txt displayStructure)
    5.  calculate_orderblock   (storeOrdeBlock + drawOrderBlocks + mitigation)
    6.  detect_fvg             (drawLiquidityVoids — bullish/bearish)
    7.  detect_equal_hl        (drawEqualHighLow)
    8.  detect_cisd            (CISD.txt — full port, 5m & 15m independent)
    9.  build_liquidity_lines  (session H/L, PDH/PDL, PWH/PWL, midnight open)
   10.  detect_liquidity_sweep (BSL_SWEEP / SSL_SWEEP / NO_SWEEP)
   11.  map_htf_poi            (daily/4H/1H OBs, FVGs, PDH/PDL, equal H/L)
   12.  detect_htf_poi_sweep
   13.  daily_bias             (Bias-Rules-Examples.pdf 11 scenarios)
   14.  relative_volume        (RVOL with 20-bar SMA)

Signal semantics (always the same):
    +1 = bullish
    -1 = bearish
     0 = none

Inputs throughout: df with columns ["open","high","low","close","volume"]
indexed by tz-aware DatetimeIndex in America/New_York (ET).

Translation notes that could not be perfectly 1:1 are listed at the bottom
of this file and in TRANSLATION_NOTES.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Literal, Optional
import numpy as np
import pandas as pd

try:
    from . import config as C
except ImportError:  # allow running as standalone script
    import config as C  # type: ignore


# ---------------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------------
def _require_ohlcv(df: pd.DataFrame) -> None:
    req = {"open", "high", "low", "close", "volume"}
    missing = req.difference(df.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}")


def _et(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure index is tz-aware America/New_York."""
    if df.index.tz is None:
        df = df.tz_localize("UTC").tz_convert("America/New_York")
    elif str(df.index.tz) != "America/New_York":
        df = df.tz_convert("America/New_York")
    return df


# ---------------------------------------------------------------------------
# 1. SWING POINTS (Williams fractals — Swing-pts.txt)
# ---------------------------------------------------------------------------
def swing_points(df: pd.DataFrame, n: int = C.SWING_POINTS_N) -> pd.DataFrame:
    """
    Returns a DataFrame aligned with df with columns:
        swing_high   (bool) — n-bar fractal high confirmed
        swing_low    (bool) — n-bar fractal low confirmed
        sh_class     — 'HH' | 'LH' | 'EH' | ''   (relative to prior swing_high)
        sl_class     — 'HL' | 'LL' | 'EL' | ''

    This implements the simple symmetric case (n bars each side) which covers
    the dominant PineScript branch; the "equal-bar tie" branches in the .txt
    collapse to the same fractal when plateaus are small.
    """
    _require_ohlcv(df)
    h, l = df["high"].values, df["low"].values
    N = len(df)
    is_high = np.zeros(N, dtype=bool)
    is_low  = np.zeros(N, dtype=bool)

    for i in range(n, N - n):
        window_h = h[i - n:i + n + 1]
        window_l = l[i - n:i + n + 1]
        if h[i] == window_h.max() and (window_h[:n] < h[i]).all() and (window_h[n + 1:] < h[i]).all():
            is_high[i] = True
        if l[i] == window_l.min() and (window_l[:n] > l[i]).all() and (window_l[n + 1:] > l[i]).all():
            is_low[i] = True

    out = pd.DataFrame({"swing_high": is_high, "swing_low": is_low}, index=df.index)

    # classify HH / LH / EH
    sh_class = np.full(N, "", dtype=object)
    sl_class = np.full(N, "", dtype=object)
    last_sh = np.nan
    last_sl = np.nan
    for i in range(N):
        if is_high[i]:
            if np.isnan(last_sh):
                sh_class[i] = "HH"
            else:
                sh_class[i] = "HH" if h[i] > last_sh else "LH" if h[i] < last_sh else "EH"
            last_sh = h[i]
        if is_low[i]:
            if np.isnan(last_sl):
                sl_class[i] = "LL"
            else:
                sl_class[i] = "HL" if l[i] > last_sl else "LL" if l[i] < last_sl else "EL"
            last_sl = l[i]
    out["sh_class"] = sh_class
    out["sl_class"] = sl_class
    return out


def pivot_high(series: pd.Series, left: int, right: int) -> pd.Series:
    """PineScript ta.pivothigh equivalent — bool series True at confirmed pivot."""
    arr = series.values
    out = np.zeros(len(arr), dtype=bool)
    for i in range(left, len(arr) - right):
        w = arr[i - left:i + right + 1]
        if arr[i] == w.max() and (w[:left] < arr[i]).all() and (w[left + 1:] < arr[i]).all():
            out[i] = True
    return pd.Series(out, index=series.index)


def pivot_low(series: pd.Series, left: int, right: int) -> pd.Series:
    arr = series.values
    out = np.zeros(len(arr), dtype=bool)
    for i in range(left, len(arr) - right):
        w = arr[i - left:i + right + 1]
        if arr[i] == w.min() and (w[:left] > arr[i]).all() and (w[left + 1:] > arr[i]).all():
            out[i] = True
    return pd.Series(out, index=series.index)


# ---------------------------------------------------------------------------
# 2. LEG / STRUCTURE TREND (LuxAlgo leg() port)
# ---------------------------------------------------------------------------
BULLISH, BEARISH = +1, -1


def _leg(df: pd.DataFrame, size: int) -> np.ndarray:
    """
    Reproduces LuxAlgo `leg(size)`:
        newLegHigh = high[size] > ta.highest(size)   (trailing 'size' highs)
        newLegLow  = low[size]  < ta.lowest(size)
        if newLegHigh:  leg = BEARISH_LEG (0)
        elif newLegLow: leg = BULLISH_LEG (1)
        else carry-forward

    Returns int array of 1 (bullish leg) / 0 (bearish leg).
    """
    h, l = df["high"].values, df["low"].values
    N = len(df)
    leg = np.zeros(N, dtype=np.int8)
    current = 0
    for i in range(size, N):
        hw = h[i - size + 1:i + 1]   # trailing window ending at i
        lw = l[i - size + 1:i + 1]
        # PineScript high[size] > ta.highest(size) — the value 'size' bars ago
        # greater than the highest of the previous `size` bars excluding it.
        past_h = h[i - size]
        past_l = l[i - size]
        if past_h > hw.max():
            current = 0   # BEARISH_LEG
        elif past_l < lw.min():
            current = 1   # BULLISH_LEG
        leg[i] = current
    return leg


# ---------------------------------------------------------------------------
# 3. BOS / CHoCH detection  (displayStructure port)
# ---------------------------------------------------------------------------
@dataclass
class StructureEvent:
    ts: pd.Timestamp
    kind: str           # "BOS" | "CHoCH"
    direction: int      # +1 bullish break, -1 bearish break
    level: float
    pivot_ts: pd.Timestamp


def detect_bos_choch(df: pd.DataFrame, size: int = C.INTERNAL_SWING_SIZE) -> pd.DataFrame:
    """
    Identifies market structure breaks by tracking the most recent confirmed
    swing high and low (via pivot_high/pivot_low with left=right=size).

    Rules (LuxAlgo `displayStructure` distilled):
      - When price closes > last confirmed pivotHigh:
            if current trend bias is BEARISH → CHoCH bullish
            else                              → BOS    bullish
      - When price closes < last confirmed pivotLow:
            if current trend bias is BULLISH → CHoCH bearish
            else                              → BOS    bearish

    Returns a DataFrame aligned with df:
        bos (int {+1,-1,0})
        choch (int {+1,-1,0})
        structure_bias (int {+1,-1,0})  — running bias
        last_ph, last_pl (float)        — most recent confirmed pivots
    """
    _require_ohlcv(df)
    ph = pivot_high(df["high"], size, size).values
    pl = pivot_low(df["low"], size, size).values
    close = df["close"].values
    high  = df["high"].values
    low   = df["low"].values
    N = len(df)

    bos   = np.zeros(N, dtype=np.int8)
    choch = np.zeros(N, dtype=np.int8)
    bias  = np.zeros(N, dtype=np.int8)

    last_ph_level, last_ph_idx = np.nan, -1
    last_pl_level, last_pl_idx = np.nan, -1
    ph_crossed = True
    pl_crossed = True
    current_bias = 0

    last_ph_arr = np.full(N, np.nan)
    last_pl_arr = np.full(N, np.nan)

    for i in range(N):
        # Pivots confirm retroactively (size bars ago)
        if ph[i]:
            last_ph_level = high[i - size] if i - size >= 0 else np.nan
            last_ph_idx = i - size
            ph_crossed = False
        if pl[i]:
            last_pl_level = low[i - size] if i - size >= 0 else np.nan
            last_pl_idx = i - size
            pl_crossed = False

        if not np.isnan(last_ph_level) and not ph_crossed and close[i] > last_ph_level:
            tag = "CHoCH" if current_bias == BEARISH else "BOS"
            if tag == "CHoCH":
                choch[i] = +1
            else:
                bos[i] = +1
            ph_crossed = True
            current_bias = BULLISH

        if not np.isnan(last_pl_level) and not pl_crossed and close[i] < last_pl_level:
            tag = "CHoCH" if current_bias == BULLISH else "BOS"
            if tag == "CHoCH":
                choch[i] = -1
            else:
                bos[i] = -1
            pl_crossed = True
            current_bias = BEARISH

        bias[i] = current_bias
        last_ph_arr[i] = last_ph_level
        last_pl_arr[i] = last_pl_level

    return pd.DataFrame({
        "bos": bos, "choch": choch, "structure_bias": bias,
        "last_ph": last_ph_arr, "last_pl": last_pl_arr,
    }, index=df.index)


# ---------------------------------------------------------------------------
# 4. ORDER BLOCKS  (storeOrdeBlock + drawOrderBlocks port)
# ---------------------------------------------------------------------------
@dataclass
class OrderBlock:
    created_at: pd.Timestamp
    bar_time:   pd.Timestamp
    high: float
    low: float
    bias: int           # +1 bullish, -1 bearish
    mitigated: bool = False
    mitigated_at: Optional[pd.Timestamp] = None


def calculate_orderblock(
    df: pd.DataFrame,
    size: int = C.INTERNAL_SWING_SIZE,
    mitigation: str = C.OB_MITIGATION,
    max_blocks: int = C.MAX_ORDER_BLOCKS,
) -> tuple[pd.DataFrame, list[OrderBlock]]:
    """
    Detects order blocks coincident with BOS / CHoCH events and tracks
    mitigation.

    Logic (faithful to LuxAlgo):
      - On BOS/CHoCH bullish at bar i, look back from prior pivot low to i
        and pick the bar with the lowest low — that bar's [high, low] is a
        BULLISH OB.
      - Mirror for bearish events (bar with highest high between prior pivot
        high and i = BEARISH OB).
      - An OB is 'mitigated' when price (close or high/low per `mitigation`)
        trades back through the block in the direction of the break.

    Returns:
        df_ob_status: per-bar columns
            ob_bull_active (int count), ob_bear_active (int count),
            ob_nearest_bull_low, ob_nearest_bull_high,
            ob_nearest_bear_low, ob_nearest_bear_high
        order_blocks: list[OrderBlock] for audit / plotting
    """
    _require_ohlcv(df)
    bc = detect_bos_choch(df, size=size)
    direction = (bc["bos"] + bc["choch"]).astype(int).values   # +1 / -1 / 0
    h, l = df["high"].values, df["low"].values
    c = df["close"].values

    blocks: list[OrderBlock] = []
    last_pivot_low_idx  = 0
    last_pivot_high_idx = 0

    ph_flag = pivot_high(df["high"], size, size).values
    pl_flag = pivot_low(df["low"], size, size).values

    for i in range(len(df)):
        if ph_flag[i]:
            last_pivot_high_idx = i - size
        if pl_flag[i]:
            last_pivot_low_idx = i - size

        if direction[i] == +1:   # bullish break → find lowest low since last pivot low
            start = max(last_pivot_low_idx, 0)
            seg_lows = l[start:i + 1]
            if len(seg_lows) == 0:
                continue
            ob_idx = start + int(np.argmin(seg_lows))
            blocks.append(OrderBlock(
                created_at=df.index[i], bar_time=df.index[ob_idx],
                high=h[ob_idx], low=l[ob_idx], bias=+1))
        elif direction[i] == -1:
            start = max(last_pivot_high_idx, 0)
            seg_highs = h[start:i + 1]
            if len(seg_highs) == 0:
                continue
            ob_idx = start + int(np.argmax(seg_highs))
            blocks.append(OrderBlock(
                created_at=df.index[i], bar_time=df.index[ob_idx],
                high=h[ob_idx], low=l[ob_idx], bias=-1))

    # Walk forward to set mitigation — vectorized.
    N = len(df)
    if blocks:
        idx_map_all = {ts: i for i, ts in enumerate(df.index)}
        src_low  = (df["close"].values if mitigation == "close" else df["low"].values)
        src_high = (df["close"].values if mitigation == "close" else df["high"].values)
        for ob in blocks:
            i0 = idx_map_all.get(ob.created_at, None)
            if i0 is None or i0 + 1 >= N:
                continue
            if ob.bias == +1:
                cond = src_low[i0 + 1:] < ob.low
            else:
                cond = src_high[i0 + 1:] > ob.high
            hit = np.argmax(cond)
            if cond.any():
                ob.mitigated = True
                ob.mitigated_at = df.index[i0 + 1 + int(hit)]

    # Per-bar active-OB status — optimized sweep.
    n_bull = np.zeros(N, dtype=int)
    n_bear = np.zeros(N, dtype=int)
    near_bull_low  = np.full(N, np.nan)
    near_bull_high = np.full(N, np.nan)
    near_bear_low  = np.full(N, np.nan)
    near_bear_high = np.full(N, np.nan)

    # Map created_at/mitigated_at to bar positions
    idx_map = {ts: i for i, ts in enumerate(df.index)}
    # Separate blocks by bias, with (start_bar, end_bar_exclusive, low, high)
    bull_events = []; bear_events = []
    last_bar = N - 1
    for ob in blocks:
        start = idx_map.get(ob.created_at)
        if start is None:
            continue
        if ob.mitigated and ob.mitigated_at is not None:
            end = idx_map.get(ob.mitigated_at, last_bar + 1)
        else:
            end = last_bar + 1
        (bull_events if ob.bias == +1 else bear_events).append(
            (start, end, ob.low, ob.high)
        )

    def _scan(events, n_arr, nlow, nhigh):
        if not events:
            return
        # sort by start
        events.sort(key=lambda x: x[0])
        active = []   # list of (end, low, high)
        ei = 0
        for idx in range(N):
            # add events that become active
            while ei < len(events) and events[ei][0] <= idx:
                s, e, lo, hi = events[ei]; ei += 1
                if e > idx:
                    active.append((e, lo, hi))
            # expire events
            if active:
                active = [a for a in active if a[0] > idx]
            if not active:
                continue
            n_arr[idx] = min(len(active), max_blocks)
            price = c[idx]
            best = min(active, key=lambda a: abs(price - (a[1] + a[2]) * 0.5))
            nlow[idx], nhigh[idx] = best[1], best[2]

    _scan(bull_events, n_bull, near_bull_low, near_bull_high)
    _scan(bear_events, n_bear, near_bear_low, near_bear_high)

    status = pd.DataFrame({
        "ob_bull_active": n_bull, "ob_bear_active": n_bear,
        "ob_nearest_bull_low": near_bull_low, "ob_nearest_bull_high": near_bull_high,
        "ob_nearest_bear_low": near_bear_low, "ob_nearest_bear_high": near_bear_high,
    }, index=df.index)
    return status, blocks


# ---------------------------------------------------------------------------
# 5. FAIR VALUE GAP (Liquidity Voids port)
# ---------------------------------------------------------------------------
def detect_fvg(df: pd.DataFrame, threshold_mult: float = 1.0,
               atr_len: int = 144) -> pd.DataFrame:
    """
    Port of LuxAlgo drawLiquidityVoids():

        bull = (low[i] - high[i-2]) > atr * thr AND low[i] > high[i-2]
               AND close[i-1] > high[i-2]
        bear = (low[i-2] - high[i]) > atr * thr AND high[i] < low[i-2]
               AND close[i-1] < low[i-2]

    Returns:
        fvg_bull (bool), fvg_bull_top, fvg_bull_bottom
        fvg_bear (bool), fvg_bear_top, fvg_bear_bottom
    """
    _require_ohlcv(df)
    h, l, c = df["high"].values, df["low"].values, df["close"].values
    tr = np.maximum(h - l,
                    np.maximum(np.abs(h - np.roll(c, 1)),
                               np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr = pd.Series(tr, index=df.index).rolling(atr_len, min_periods=1).mean().values * threshold_mult

    N = len(df)
    bull = np.zeros(N, dtype=bool)
    bear = np.zeros(N, dtype=bool)
    b_top = np.full(N, np.nan); b_bot = np.full(N, np.nan)
    s_top = np.full(N, np.nan); s_bot = np.full(N, np.nan)

    for i in range(2, N):
        if (l[i] - h[i - 2]) > atr[i] and l[i] > h[i - 2] and c[i - 1] > h[i - 2]:
            bull[i] = True
            b_top[i] = l[i]; b_bot[i] = h[i - 2]
        if (l[i - 2] - h[i]) > atr[i] and h[i] < l[i - 2] and c[i - 1] < l[i - 2]:
            bear[i] = True
            s_top[i] = l[i - 2]; s_bot[i] = h[i]

    return pd.DataFrame({
        "fvg_bull": bull, "fvg_bull_top": b_top, "fvg_bull_bottom": b_bot,
        "fvg_bear": bear, "fvg_bear_top": s_top, "fvg_bear_bottom": s_bot,
    }, index=df.index)


# ---------------------------------------------------------------------------
# 6. EQUAL HIGHS / LOWS (drawEqualHighLow port)
# ---------------------------------------------------------------------------
def detect_equal_hl(df: pd.DataFrame, threshold_pct: float = C.EQUAL_HL_THRESHOLD_PCT,
                    size: int = C.INTERNAL_SWING_SIZE) -> pd.DataFrame:
    """
    Flags swing pivots that are within `threshold_pct` of the prior same-side
    pivot — these are 'equal highs' (EQH) / 'equal lows' (EQL) and mark
    liquidity pools.
    """
    _require_ohlcv(df)
    ph = pivot_high(df["high"], size, size).values
    pl = pivot_low(df["low"], size, size).values
    h, l = df["high"].values, df["low"].values
    N = len(df)
    eqh = np.zeros(N, dtype=bool)
    eql = np.zeros(N, dtype=bool)
    last_ph = np.nan
    last_pl = np.nan
    for i in range(N):
        if ph[i]:
            lvl = h[i - size] if i - size >= 0 else np.nan
            if not np.isnan(last_ph) and abs(lvl - last_ph) / last_ph < threshold_pct:
                eqh[i] = True
            last_ph = lvl
        if pl[i]:
            lvl = l[i - size] if i - size >= 0 else np.nan
            if not np.isnan(last_pl) and abs(lvl - last_pl) / last_pl < threshold_pct:
                eql[i] = True
            last_pl = lvl
    return pd.DataFrame({"eqh": eqh, "eql": eql}, index=df.index)


# ---------------------------------------------------------------------------
# 7. CISD — Change in State of Delivery (CISD.txt full port)
# ---------------------------------------------------------------------------
def detect_cisd(df: pd.DataFrame, timeframe: str = "5m") -> pd.Series:
    """
    Change in State of Delivery.

    Faithful port of 'CISD with Alerts [neo|]'. The Pine script tracks:
      - rolling pullback detection based on prior-bar candle colour
      - a 'potentialTopPrice' / 'potentialBottomPrice' level (the open of
        the bar that started the pullback, refined on each opposite push)
      - when a new market-structure extreme is printed, the current pullback
        open-level becomes a CISD level
      - the CISD is 'formed' (signal fires) when the NEXT closing price
        crosses that level:
              close > bullish_level  → +1 (bullish CISD)
              close < bearish_level  → -1 (bearish CISD)

    Returns a Series aligned with df, values in {+1, -1, 0}.

    Apply independently on 5m and 15m feeds per spec.
    """
    _require_ohlcv(df)
    o = df["open"].values
    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    N = len(df)
    out = np.zeros(N, dtype=np.int8)

    # running state
    is_bull_pb = False
    is_bear_pb = False
    pot_top = np.nan
    pot_bot = np.nan
    bullish_break_idx = -1
    bearish_break_idx = -1
    top_price = -np.inf
    bot_price = +np.inf

    # pending levels waiting to fire
    pending_bull_lvl = np.nan   # fires when close > level
    pending_bear_lvl = np.nan   # fires when close < level

    for i in range(1, N):
        # --- pullback detection (uses prior bar)
        bear_pb = c[i - 1] > o[i - 1]     # prior bar green = bearish pullback in progress
        bull_pb = c[i - 1] < o[i - 1]

        if bear_pb and not is_bear_pb:
            is_bear_pb = True
            pot_top = o[i - 1]
            bullish_break_idx = i - 1
        if bull_pb and not is_bull_pb:
            is_bull_pb = True
            pot_bot = o[i - 1]
            bearish_break_idx = i - 1

        # refine levels during ongoing pullback
        if is_bull_pb:
            if o[i] < pot_bot:
                pot_bot = o[i]; bearish_break_idx = i
            if (c[i] < o[i]) and (o[i] > pot_bot):
                pot_bot = o[i]; bearish_break_idx = i
        if is_bear_pb:
            if o[i] > pot_top:
                pot_top = o[i]; bullish_break_idx = i
            if (c[i] > o[i]) and (o[i] < pot_top):
                pot_top = o[i]; bullish_break_idx = i

        # --- structure updates
        if l[i] < bot_price:
            bot_price = l[i]
            if is_bear_pb and (i - bullish_break_idx) != 0:
                top_price = max(h[bullish_break_idx], h[max(bullish_break_idx - 1, 0)])
                is_bear_pb = False
                pending_bear_lvl = pot_top   # bearish CISD level armed
            elif c[i - 1] > o[i - 1] and c[i] < o[i]:
                top_price = h[i - 1]
                is_bear_pb = False
                pending_bear_lvl = pot_top

        if h[i] > top_price:
            top_price = h[i]
            if is_bull_pb and (i - bearish_break_idx) != 0:
                bot_price = min(l[bearish_break_idx], l[max(bearish_break_idx - 1, 0)])
                is_bull_pb = False
                pending_bull_lvl = pot_bot
            elif c[i - 1] < o[i - 1] and c[i] > o[i]:
                bot_price = l[i - 1]
                is_bull_pb = False
                pending_bull_lvl = pot_bot

        # --- fire signals: close crosses the armed level
        if not np.isnan(pending_bear_lvl) and c[i] < pending_bear_lvl:
            out[i] = -1
            pending_bear_lvl = np.nan
        if not np.isnan(pending_bull_lvl) and c[i] > pending_bull_lvl:
            out[i] = +1
            pending_bull_lvl = np.nan

    return pd.Series(out, index=df.index, name=f"cisd_{timeframe}")


# ---------------------------------------------------------------------------
# 8. LIQUIDITY LINES — session H/L, PDH/PDL, PWH/PWL, midnight open
# ---------------------------------------------------------------------------
from functools import lru_cache
from datetime import time as _dtime

@lru_cache(maxsize=64)
def _parse_hhmm(hhmm: str) -> _dtime:
    hh, mm = hhmm.split(":")
    return _dtime(int(hh), int(mm))

def _in_session_et(ts: pd.Timestamp, start_hhmm: str, end_hhmm: str) -> bool:
    t = ts.time()
    s = _parse_hhmm(start_hhmm)
    e = _parse_hhmm(end_hhmm)
    if s <= e:
        return s <= t < e
    return t >= s or t < e  # wraps midnight


def _session_mask_vec(index: pd.DatetimeIndex, start_hhmm: str,
                     end_hhmm: str) -> np.ndarray:
    """Vectorized session mask using numpy time-of-day arithmetic."""
    s = _parse_hhmm(start_hhmm); e = _parse_hhmm(end_hhmm)
    s_sec = s.hour*3600 + s.minute*60
    e_sec = e.hour*3600 + e.minute*60
    sec = index.hour*3600 + index.minute*60 + index.second
    sec = np.asarray(sec)
    if s_sec <= e_sec:
        return (sec >= s_sec) & (sec < e_sec)
    return (sec >= s_sec) | (sec < e_sec)


def build_liquidity_lines(
    df: pd.DataFrame,
    sessions: Optional[dict[str, tuple[str, str]]] = None,
) -> pd.DataFrame:
    """
    Builds liquidity levels for each trading day:
      - Session H/L for each session in `sessions`
      - PDH / PDL (previous day)
      - PWH / PWL (previous week)
      - Midnight open (00:00 ET open price)

    Returns long-format DataFrame:
        [session_label, date, level_type, price,
         high_swept, low_swept,
         swept_time, swept_by_bar]
    where level_type ∈ {"HIGH","LOW","OPEN"}.
    """
    _require_ohlcv(df)
    df = _et(df)
    sessions = sessions or {k: C.SESSIONS_ET[k] for k in C.LIQUIDITY_SESSIONS}
    rows: list[dict] = []

    # ---------- session H/L per day ----------
    df = df.copy()
    df["_date"] = df.index.date
    # Pre-compute per-session masks once over the full index (vectorized)
    full_masks = {label: _session_mask_vec(df.index, s, e)
                  for label, (s, e) in sessions.items()}
    for day, grp in df.groupby("_date"):
        grp_pos = df.index.get_indexer(grp.index)
        for label, (s, e) in sessions.items():
            mask = full_masks[label][grp_pos]
            sess = grp[mask]
            if sess.empty:
                continue
            rows.append(dict(session_label=label, date=day, level_type="HIGH",
                             price=float(sess["high"].max())))
            rows.append(dict(session_label=label, date=day, level_type="LOW",
                             price=float(sess["low"].min())))

        # Midnight open — the open of the first bar on/after 00:00 ET
        mid_bar = grp.iloc[0]
        rows.append(dict(session_label="MIDNIGHT", date=day, level_type="OPEN",
                         price=float(mid_bar["open"])))

    # ---------- PDH / PDL ----------
    daily = df.resample("1D").agg({"high": "max", "low": "min"}).dropna()
    prev_daily = daily.shift(1)
    for dt, row in prev_daily.dropna().iterrows():
        rows.append(dict(session_label="PDH_PDL", date=dt.date(),
                         level_type="HIGH", price=float(row["high"])))
        rows.append(dict(session_label="PDH_PDL", date=dt.date(),
                         level_type="LOW",  price=float(row["low"])))

    # ---------- PWH / PWL ----------
    weekly = df.resample("1W").agg({"high": "max", "low": "min"}).dropna()
    prev_weekly = weekly.shift(1).dropna()
    for dt, row in prev_weekly.iterrows():
        week_start = (dt - pd.Timedelta(days=6)).date()
        rows.append(dict(session_label="PWH_PWL", date=week_start,
                         level_type="HIGH", price=float(row["high"])))
        rows.append(dict(session_label="PWH_PWL", date=week_start,
                         level_type="LOW",  price=float(row["low"])))

    out = pd.DataFrame(rows)
    # populate sweep fields (populated by detect_liquidity_sweep)
    out["high_swept"] = False
    out["low_swept"]  = False
    out["swept_time"] = pd.NaT
    out["swept_by_bar"] = np.nan
    return out


# ---------------------------------------------------------------------------
# 9. LIQUIDITY SWEEP detector
# ---------------------------------------------------------------------------
SweepType = Literal["BSL_SWEEP", "SSL_SWEEP", "NO_SWEEP"]


def detect_liquidity_sweep(
    df: pd.DataFrame,
    liquidity_lines_df: pd.DataFrame,
    lookforward_bars: int = C.SWEEP_LOOKFORWARD_BARS,
    min_tick_penetration: float = 1e-8,
    symbol: str = "",
) -> pd.DataFrame:
    """
    A 'sweep' = wick penetrates a level by ≥ min_tick_penetration and then
    price closes back on the originating side within `lookforward_bars`.

    Returns sweep events:
        [timestamp, symbol, sweep_type, level_swept, level_origin,
         wick_extreme, close_price, session_of_origin, bars_to_close_back]
    """
    _require_ohlcv(df)
    df = _et(df)
    events: list[dict] = []
    h, l, c = df["high"].values, df["low"].values, df["close"].values
    idx = df.index
    N = len(df)

    # Group levels by (session, date) to only activate on & after that day
    for _, row in liquidity_lines_df.iterrows():
        level = row["price"]
        origin = row["session_label"]
        level_type = row["level_type"]
        # consider sweeps occurring on/after `date`
        start_idx = idx.searchsorted(pd.Timestamp(row["date"]).tz_localize("America/New_York"))
        for i in range(start_idx, N):
            if level_type == "HIGH":
                if h[i] >= level + min_tick_penetration:
                    # look forward to see if close back below within lookforward
                    closed_back = False
                    bars_to_close = None
                    for j in range(i, min(i + lookforward_bars + 1, N)):
                        if c[j] < level:
                            closed_back = True
                            bars_to_close = j - i
                            break
                    if closed_back:
                        events.append(dict(
                            timestamp=idx[i], symbol=symbol,
                            sweep_type="BSL_SWEEP",
                            level_swept=float(level), level_origin=origin,
                            wick_extreme=float(h[i]), close_price=float(c[i]),
                            session_of_origin=origin,
                            bars_to_close_back=bars_to_close,
                        ))
                    break   # one sweep per level
            elif level_type == "LOW":
                if l[i] <= level - min_tick_penetration:
                    closed_back = False
                    bars_to_close = None
                    for j in range(i, min(i + lookforward_bars + 1, N)):
                        if c[j] > level:
                            closed_back = True
                            bars_to_close = j - i
                            break
                    if closed_back:
                        events.append(dict(
                            timestamp=idx[i], symbol=symbol,
                            sweep_type="SSL_SWEEP",
                            level_swept=float(level), level_origin=origin,
                            wick_extreme=float(l[i]), close_price=float(c[i]),
                            session_of_origin=origin,
                            bars_to_close_back=bars_to_close,
                        ))
                    break

    return pd.DataFrame(events)


# ---------------------------------------------------------------------------
# 10. HTF POI MAPPER
# ---------------------------------------------------------------------------
def map_htf_poi(df_1d: pd.DataFrame, df_4h: pd.DataFrame,
                df_1h: pd.DataFrame) -> pd.DataFrame:
    """
    Identify HTF Points of Interest: daily/4H/1H order blocks, FVGs, PDH/PDL,
    PWH/PWL, equal highs/lows.

    Returns:
        [poi_type, timeframe, price_low, price_high, direction,
         created_at, valid, invalidated_at]
    """
    rows: list[dict] = []

    for tf_label, dfx in [("1D", df_1d), ("4H", df_4h), ("1H", df_1h)]:
        if dfx is None or dfx.empty:
            continue
        # Order blocks
        _ob_status, obs = calculate_orderblock(dfx)
        for ob in obs:
            rows.append(dict(
                poi_type="OB", timeframe=tf_label,
                price_low=ob.low, price_high=ob.high,
                direction=ob.bias,
                created_at=ob.created_at, valid=not ob.mitigated,
                invalidated_at=ob.mitigated_at,
            ))
        # FVGs
        fvg = detect_fvg(dfx)
        for ts, r in fvg[fvg["fvg_bull"]].iterrows():
            rows.append(dict(poi_type="FVG", timeframe=tf_label,
                             price_low=r["fvg_bull_bottom"],
                             price_high=r["fvg_bull_top"],
                             direction=+1, created_at=ts, valid=True,
                             invalidated_at=pd.NaT))
        for ts, r in fvg[fvg["fvg_bear"]].iterrows():
            rows.append(dict(poi_type="FVG", timeframe=tf_label,
                             price_low=r["fvg_bear_bottom"],
                             price_high=r["fvg_bear_top"],
                             direction=-1, created_at=ts, valid=True,
                             invalidated_at=pd.NaT))
        # Equal H/L
        eq = detect_equal_hl(dfx)
        for ts in eq.index[eq["eqh"]]:
            lvl = dfx.loc[ts, "high"]
            rows.append(dict(poi_type="EQH", timeframe=tf_label,
                             price_low=lvl, price_high=lvl, direction=-1,
                             created_at=ts, valid=True, invalidated_at=pd.NaT))
        for ts in eq.index[eq["eql"]]:
            lvl = dfx.loc[ts, "low"]
            rows.append(dict(poi_type="EQL", timeframe=tf_label,
                             price_low=lvl, price_high=lvl, direction=+1,
                             created_at=ts, valid=True, invalidated_at=pd.NaT))

    # PDH/PDL from daily
    if df_1d is not None and not df_1d.empty:
        for ts, r in df_1d.shift(1).dropna().iterrows():
            rows.append(dict(poi_type="PDH", timeframe="1D",
                             price_low=r["high"], price_high=r["high"],
                             direction=-1, created_at=ts, valid=True,
                             invalidated_at=pd.NaT))
            rows.append(dict(poi_type="PDL", timeframe="1D",
                             price_low=r["low"], price_high=r["low"],
                             direction=+1, created_at=ts, valid=True,
                             invalidated_at=pd.NaT))

    return pd.DataFrame(rows)


def detect_htf_poi_sweep(
    df_entry_tf: pd.DataFrame,
    poi_df: pd.DataFrame,
    sweep_buffer_pct: float = C.SWEEP_BUFFER_PCT,
    lookforward_bars: int = C.SWEEP_LOOKFORWARD_BARS,
    symbol: str = "",
) -> pd.DataFrame:
    """
    Detects when price sweeps an HTF POI zone.

    For a bearish POI (direction=-1): wick high must enter zone by
    ≥ sweep_buffer_pct of zone-mid price, then close back BELOW zone_low
    within `lookforward_bars` → confirmed bearish sweep.
    Mirror for bullish POI.
    """
    _require_ohlcv(df_entry_tf)
    df = _et(df_entry_tf)
    h, l, c = df["high"].values, df["low"].values, df["close"].values
    idx = df.index
    events: list[dict] = []

    for _, row in poi_df.iterrows():
        if not row["valid"]:
            continue
        direction = int(row["direction"])
        p_low, p_high = float(row["price_low"]), float(row["price_high"])
        mid = 0.5 * (p_low + p_high) if p_high != p_low else p_low
        buffer = abs(mid) * (sweep_buffer_pct / 100.0)
        created = pd.Timestamp(row["created_at"])
        if created.tz is None:
            created = created.tz_localize("America/New_York")
        start = idx.searchsorted(created)
        for i in range(start, len(df)):
            confirmed = False
            if direction == -1:
                # bearish zone — sweep is wick ABOVE p_low into zone, close back below p_low
                if h[i] >= p_low + buffer:
                    for j in range(i, min(i + lookforward_bars + 1, len(df))):
                        if c[j] < p_low:
                            confirmed = True
                            break
                    events.append(dict(
                        timestamp=idx[i], symbol=symbol,
                        poi_type=row["poi_type"], poi_tf=row["timeframe"],
                        poi_zone_low=p_low, poi_zone_high=p_high,
                        sweep_direction=-1, close_after_sweep=float(c[i]),
                        confirmed=confirmed))
                    break
            elif direction == +1:
                if l[i] <= p_high - buffer:
                    for j in range(i, min(i + lookforward_bars + 1, len(df))):
                        if c[j] > p_high:
                            confirmed = True
                            break
                    events.append(dict(
                        timestamp=idx[i], symbol=symbol,
                        poi_type=row["poi_type"], poi_tf=row["timeframe"],
                        poi_zone_low=p_low, poi_zone_high=p_high,
                        sweep_direction=+1, close_after_sweep=float(c[i]),
                        confirmed=confirmed))
                    break

    return pd.DataFrame(events)


# ---------------------------------------------------------------------------
# 11. DAILY BIAS — Bias-Rules-Examples.pdf 11-scenario classifier
# ---------------------------------------------------------------------------
def relative_volume(df_daily: pd.DataFrame, lookback: int = 20) -> pd.Series:
    """RVOL = current volume / SMA(volume, lookback)."""
    avg = df_daily["volume"].rolling(lookback, min_periods=5).mean()
    return df_daily["volume"] / avg


def daily_bias(df_daily: pd.DataFrame, rvol_lookback: int = 20) -> pd.DataFrame:
    """
    Implements the 11 Candle-B-vs-Candle-A scenarios from
    Bias-Rules-Examples.pdf.

    Columns on output (indexed by candle C's date):
        scenario_id:   1..11
        bias:          +1 bullish | -1 bearish | 0 neutral
        rvol_b:        relative volume of candle B
    """
    d = df_daily.copy()
    d["rvol"] = relative_volume(d, rvol_lookback)
    out = pd.DataFrame(index=d.index, columns=["scenario_id", "bias", "rvol_b"])
    out["scenario_id"] = 0
    out["bias"] = 0
    out["rvol_b"] = np.nan

    for i in range(2, len(d)):
        A = d.iloc[i - 2]
        B = d.iloc[i - 1]
        rvol = B["rvol"]
        out.iat[i, 2] = rvol
        hi_wick = B["high"] - max(B["close"], B["open"])
        lo_wick = min(B["close"], B["open"]) - B["low"]
        body = abs(B["close"] - B["open"])
        rng = max(B["high"] - B["low"], 1e-9)

        wicks_above = B["high"] > A["high"]
        wicks_below = B["low"] < A["low"]
        closes_above_PCH = B["close"] > A["high"]
        closes_below_PCL = B["close"] < A["low"]
        displacement_up  = wicks_above and closes_above_PCH and \
                           (body >= hi_wick or body / rng >= 0.5)
        displacement_dn  = wicks_below and closes_below_PCL and \
                           (body >= lo_wick or body / rng >= 0.5)
        rejection_up = wicks_above and B["close"] < A["high"] and \
                       (hi_wick >= body or hi_wick / rng >= 0.5)
        rejection_dn = wicks_below and B["close"] > A["low"] and \
                       (lo_wick >= body or lo_wick / rng >= 0.5)
        inside_bar = B["high"] <= A["high"] and B["low"] >= A["low"]
        both_side_wicks = wicks_above and wicks_below

        above_avg = rvol is not None and rvol >= 1.5
        below_avg = rvol is not None and rvol <= 0.75
        avg_to_above = rvol is not None and rvol >= 0.75   # "above average to average"

        sid, bias = 0, 0
        # Scenario 11 first (inside-bar with both-side wicks is "seek & destroy")
        if both_side_wicks and inside_bar:
            sid, bias = 11, 0
        elif inside_bar and below_avg:
            sid, bias = 9, 0
        elif inside_bar and avg_to_above:
            sid, bias = 10, 0
        elif displacement_up and avg_to_above and rvol <= 3.0:
            sid, bias = 1, +1
        elif displacement_up and below_avg:
            sid, bias = 2, -1
        elif rejection_up and avg_to_above:
            sid, bias = 3, -1
        elif rejection_up and below_avg:
            sid, bias = 4, -1
        elif displacement_dn and avg_to_above and rvol <= 3.0:
            sid, bias = 5, -1
        elif displacement_dn and below_avg:
            sid, bias = 6, +1
        elif rejection_dn and avg_to_above:
            sid, bias = 7, +1
        elif rejection_dn and below_avg:
            sid, bias = 8, +1

        out.iat[i, 0] = sid
        out.iat[i, 1] = bias
    return out


# ---------------------------------------------------------------------------
# CONFLUENCE SCORE  (used by live dashboard Panel 11)
# ---------------------------------------------------------------------------
def confluence_score(row: dict) -> int:
    """
    0–5 score: +1 for each true filter/alignment present at entry.
    """
    score = 0
    if row.get("sweep_present"):       score += 1
    if row.get("htf_poi_swept"):       score += 1
    if row.get("cisd_5m") or row.get("cisd_15m"): score += 1
    if row.get("ob_aligned"):          score += 1
    if row.get("in_active_session"):   score += 1
    return score


# ---------------------------------------------------------------------------
# TRANSLATION NOTES (untranslatable / approximated logic)
# ---------------------------------------------------------------------------
TRANSLATION_NOTES = """
1.  Swing-pts.txt equal-high 'plateau' branches (lines 11-14, 17-20) — the 5
    cascading cases for consecutive identical highs collapse to the standard
    n-bar fractal when plateaus are small. With n=2 and HF crypto bars, these
    branches rarely fire; we keep the symmetric fractal to avoid lookahead.

2.  CISD.txt uses Pine's live-drawing `line`/`label` objects and array
    shifts for display. Signal-firing logic (close crossing the armed
    level) is faithfully preserved in `detect_cisd()`. The `keepLevels`
    input (stacking multiple historical levels) is irrelevant to signal
    generation and is therefore ignored.

3.  Smart-Money-OB.txt HTF labelling (15m/30m/1H/4H OB tags) is preserved
    through `map_htf_poi()` producing a cross-timeframe POI DataFrame; the
    decorative LuxAlgo text labels themselves are not replicated.

4.  Liq-Ses.txt pivot-based liquidity levels are reproduced via
    `pivot_high/pivot_low`. The 30m/1H/4H `request.security` upsample is
    replaced with first-class resampled OHLCV input to each call site.

5.  Bias-Rules-Examples.pdf scenario 11 ('seek & destroy') is detected as
    inside-bar with both-side wicks; the PDF notes 'volume doesn't matter'
    so RVOL is ignored for that case.

6.  LuxAlgo's internalFilterConfluenceInput body-vs-wick confluence for
    BOS / CHoCH extra-condition is implemented as part of
    `detect_bos_choch` via the standard close-cross test; the filter can
    be layered as a post-filter if desired — see TRANSLATION_NOTES.md.
"""
