"""
strategies.py — Strategy A through G entry signal generators.

Every function returns a DataFrame aligned with the 5m entry DataFrame:
    entry        : int  (+1 long, -1 short, 0 none)
    sl_price     : float (stop-loss price, same bar)
    reason       : str  (human-readable setup tag)
    plus any optional metadata columns (cisd_5m, cisd_15m, sweep_present, etc.)

All strategies are PURE — zero side effects, deterministic on identical input.
Live trader and backtest share this layer.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

import config as C
from indicators import (
    detect_bos_choch, calculate_orderblock, swing_points,
    detect_cisd, daily_bias, detect_fvg,
    build_liquidity_lines, detect_liquidity_sweep,
    map_htf_poi, detect_htf_poi_sweep,
    _in_session_et, _session_mask_vec,
)


# ---------------------------------------------------------------------------
# SHARED FEATURE BUILDER
# ---------------------------------------------------------------------------
def build_features(df_5m: pd.DataFrame, df_15m: pd.DataFrame,
                   df_1h: pd.DataFrame, df_4h: pd.DataFrame,
                   df_1d: pd.DataFrame, symbol: str = "") -> pd.DataFrame:
    """Pre-compute all indicators once per symbol — used by every strategy."""
    f = pd.DataFrame(index=df_5m.index)

    # Structure
    bc = detect_bos_choch(df_5m, size=C.INTERNAL_SWING_SIZE)
    f[["bos","choch","structure_bias","last_ph","last_pl"]] = bc

    # Order blocks
    ob_status, _obs = calculate_orderblock(df_5m)
    f[ob_status.columns] = ob_status

    # Swing points
    sp = swing_points(df_5m, n=C.SWING_POINTS_N)
    f["swing_high"] = sp["swing_high"]
    f["swing_low"]  = sp["swing_low"]

    # CISD — 5m and 15m, forward-filled onto 5m index
    f["cisd_5m"] = detect_cisd(df_5m, timeframe="5m")
    c15 = detect_cisd(df_15m, timeframe="15m").reindex(df_5m.index, method="ffill").fillna(0)
    f["cisd_15m"] = c15.astype(int)

    # Daily bias—vectorized. Each 5m bar uses the *previous day's* completed bias.
    db = daily_bias(df_1d)
    f["daily_bias"] = 0
    if not db.empty:
        daily_series = db["bias"].copy()
        if daily_series.index.tz is None:
            daily_series.index = daily_series.index.tz_localize("America/New_York")
        else:
            daily_series.index = daily_series.index.tz_convert("America/New_York")
        # Shift daily bias forward one day so bar T uses bias from day T-1
        daily_shift = daily_series.copy()
        daily_shift.index = daily_shift.index + pd.Timedelta(days=1)
        # Resample/forward-fill onto 5m index
        bias_on_5m = daily_shift.reindex(
            f.index.normalize().unique(), method="ffill"
        )
        # Map each 5m bar to its normalized date's bias value
        date_map = bias_on_5m.fillna(0).to_dict()
        dates = f.index.normalize()
        def _bget(d):
            v = date_map.get(d, 0)
            try:
                return int(v) if pd.notna(v) else 0
            except Exception:
                return 0
        f["daily_bias"] = pd.Series([_bget(d) for d in dates], index=f.index).astype(int)

    # Liquidity lines + sweeps
    lines = build_liquidity_lines(df_5m)
    sweeps = detect_liquidity_sweep(df_5m, lines, symbol=symbol)
    f["sweep_type"] = ""
    f["sweep_origin"] = ""
    if len(sweeps):
        sweeps_idx = sweeps.set_index("timestamp")
        # dedupe timestamps — keep the first sweep per bar
        sweeps_idx = sweeps_idx[~sweeps_idx.index.duplicated(keep="first")]
        common = f.index.intersection(sweeps_idx.index)
        f.loc[common, "sweep_type"] = sweeps_idx.loc[common, "sweep_type"].values
        f.loc[common, "sweep_origin"] = sweeps_idx.loc[common, "level_origin"].values
    f["sweep_present"] = (f["sweep_type"] != "").astype(int)
    # Rolling: sweep in last N bars
    f["sweep_recent_5b"] = f["sweep_present"].rolling(5, min_periods=1).max().astype(int)
    f["sweep_recent_10b"] = f["sweep_present"].rolling(10, min_periods=1).max().astype(int)

    # HTF POI map + sweeps
    poi = map_htf_poi(df_1d, df_4h, df_1h)
    poi_sweeps = detect_htf_poi_sweep(df_5m, poi, symbol=symbol) if len(poi) else pd.DataFrame()
    f["htf_poi_swept"] = 0
    f["htf_poi_dir"] = 0
    if len(poi_sweeps):
        ps_idx = poi_sweeps.set_index("timestamp")
        ps_idx = ps_idx[~ps_idx.index.duplicated(keep="first")]
        common = f.index.intersection(ps_idx.index)
        f.loc[common, "htf_poi_swept"] = 1
        f.loc[common, "htf_poi_dir"] = ps_idx.loc[common, "sweep_direction"].values
    f["htf_poi_swept_recent_5b"] = f["htf_poi_swept"].rolling(5, min_periods=1).max().astype(int)

    # ATR for SL sizing
    tr = pd.concat([
        df_5m["high"] - df_5m["low"],
        (df_5m["high"] - df_5m["close"].shift(1)).abs(),
        (df_5m["low"]  - df_5m["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    f["atr"] = tr.rolling(14, min_periods=1).mean()

    # Keep the 5m OHLC for convenience
    f[["open","high","low","close","volume"]] = df_5m[["open","high","low","close","volume"]]
    return f


# ---------------------------------------------------------------------------
# SESSION MASK
# ---------------------------------------------------------------------------
def session_mask(index: pd.DatetimeIndex, session: str) -> pd.Series:
    s, e = C.SESSIONS_ET[session]
    return pd.Series(_session_mask_vec(index, s, e), index=index)


# ---------------------------------------------------------------------------
# STRATEGY A — Orderblock + MSS  (look-ahead prevented via shift(1))
# ---------------------------------------------------------------------------
def strategy_A(f: pd.DataFrame) -> pd.DataFrame:
    """5m BOS/CHoCH aligned with daily bias, near an active OB.
    All signal conditions shifted by SIGNAL_SHIFT_BARS to ensure entry fires
    on the bar AFTER the signal bar closes (no look-ahead)."""
    s = C.SIGNAL_SHIFT_BARS
    bos   = f["bos"].shift(s).fillna(0)
    choch = f["choch"].shift(s).fillna(0)
    bias  = f["daily_bias"].shift(s).fillna(0)
    ob_b  = f["ob_bull_active"].shift(s).fillna(0)
    ob_s  = f["ob_bear_active"].shift(s).fillna(0)
    long_sig  = ((bos==+1) | (choch==+1)) & (bias>=0) & (ob_b>=1)
    short_sig = ((bos==-1) | (choch==-1)) & (bias<=0) & (ob_s>=1)
    entry = np.where(long_sig, +1, np.where(short_sig, -1, 0))
    sl = np.where(entry==+1, f["low"] - f["atr"]*0.5,
         np.where(entry==-1, f["high"] + f["atr"]*0.5, np.nan))
    return pd.DataFrame({"entry": entry, "sl_price": sl,
                         "reason": np.where(entry!=0, "A:OB+MSS", "")}, index=f.index)


# ---------------------------------------------------------------------------
# STRATEGY B — Pullback + swing + bias + MSS
# ---------------------------------------------------------------------------
def strategy_B(f: pd.DataFrame) -> pd.DataFrame:
    s = C.SIGNAL_SHIFT_BARS
    bos  = f["bos"].shift(s).fillna(0)
    bias = f["daily_bias"].shift(s).fillna(0)
    long_sig  = (bos==+1) & (bias==+1) & (f["swing_low"].shift(s+1).fillna(False))
    short_sig = (bos==-1) & (bias==-1) & (f["swing_high"].shift(s+1).fillna(False))
    entry = np.where(long_sig, +1, np.where(short_sig, -1, 0))
    sl = np.where(entry==+1, f["low"] - f["atr"]*0.7,
         np.where(entry==-1, f["high"] + f["atr"]*0.7, np.nan))
    return pd.DataFrame({"entry": entry, "sl_price": sl,
                         "reason": np.where(entry!=0, "B:Pullback", "")}, index=f.index)


# ---------------------------------------------------------------------------
# STRATEGY C — Swing Point
# ---------------------------------------------------------------------------
def strategy_C(f: pd.DataFrame, n: int = 6) -> pd.DataFrame:
    # n-bar fractal — swing at bar i only KNOWN at bar i+n (requires n future bars).
    # To prevent look-ahead: mark the signal at bar i+n (the confirmation bar),
    # then shift by SIGNAL_SHIFT_BARS so entry fires the bar AFTER confirmation.
    h, l = f["high"].values, f["low"].values
    N = len(f)
    is_sh = np.zeros(N, dtype=bool); is_sl = np.zeros(N, dtype=bool)
    for i in range(n, N-n):
        if h[i] == max(h[i-n:i+n+1]): is_sh[i+n] = True  # confirmed at i+n
        if l[i] == min(l[i-n:i+n+1]): is_sl[i+n] = True
    # Also shift by SIGNAL_SHIFT_BARS to fire next bar, not same bar
    s = C.SIGNAL_SHIFT_BARS
    is_sh = pd.Series(is_sh, index=f.index).shift(s).fillna(False).values
    is_sl = pd.Series(is_sl, index=f.index).shift(s).fillna(False).values
    # enter opposite: after swing high confirmed → short; swing low → long
    entry = np.where(is_sl, +1, np.where(is_sh, -1, 0))
    sl = np.where(entry==+1, f["low"]*0.995,
         np.where(entry==-1, f["high"]*1.005, np.nan))
    return pd.DataFrame({"entry": entry, "sl_price": sl,
                         "reason": np.where(entry!=0, "C:Swing", "")}, index=f.index)


# ---------------------------------------------------------------------------
# STRATEGY D — Session Profile (POC/VA entry)
# ---------------------------------------------------------------------------
def strategy_D(f: pd.DataFrame) -> pd.DataFrame:
    """Simplified session-profile: rolling 4H POC approximated by VWAP of
    the trailing 4H window; entry on mean-reversion touch with bias alignment."""
    vol = f["volume"].replace(0, 1)
    typ = (f["high"] + f["low"] + f["close"]) / 3
    vwap4h = (typ * vol).rolling(48, min_periods=5).sum() / vol.rolling(48, min_periods=5).sum()
    band = f["atr"] * 1.5
    long_sig  = (f["close"] < vwap4h - band*0.5) & (f["daily_bias"]>=0)
    short_sig = (f["close"] > vwap4h + band*0.5) & (f["daily_bias"]<=0)
    # debounce — only fire on the bar that re-crosses back toward VWAP
    long_sig  = long_sig & ~long_sig.shift(1, fill_value=False)
    short_sig = short_sig & ~short_sig.shift(1, fill_value=False)
    entry = np.where(long_sig, +1, np.where(short_sig, -1, 0))
    sl = np.where(entry==+1, f["low"] - f["atr"]*0.5,
         np.where(entry==-1, f["high"] + f["atr"]*0.5, np.nan))
    return pd.DataFrame({"entry": entry, "sl_price": sl,
                         "reason": np.where(entry!=0, "D:SessionProfile","")}, index=f.index)


# ---------------------------------------------------------------------------
# STRATEGY E — Liq Filter  (Strategy A + liquidation filter hook)
# ---------------------------------------------------------------------------
def strategy_E(f: pd.DataFrame) -> pd.DataFrame:
    """Strategy A with a mandatory liq filter — the liq_present column is
    populated by the backtester from liquidations_log.csv; if absent, this
    reduces to Strategy A."""
    base = strategy_A(f)
    if "liq_before" in f.columns:
        mask = f["liq_before"].astype(bool)
        base["entry"] = np.where(mask, base["entry"], 0)
    base["reason"] = np.where(base["entry"]!=0, "E:A+Liq", "")
    return base


# ---------------------------------------------------------------------------
# STRATEGY F — Sweep + Reversal
# ---------------------------------------------------------------------------
def strategy_F(f: pd.DataFrame, use_cisd_filter: bool = False) -> pd.DataFrame:
    """Sweep on session H/L or PDH/PDL + MSS on 5m within 10 bars.
    Optional CISD confirmation.  All signal columns shifted to avoid look-ahead."""
    s = C.SIGNAL_SHIFT_BARS
    bos_sh   = f["bos"].shift(s).fillna(0)
    choch_sh = f["choch"].shift(s).fillna(0)
    sweep_sh = f["sweep_type"].shift(s).fillna("")

    # rolling "sweep in last 10 bars" on correct side (on shifted sweep)
    ssl_10 = sweep_sh.eq("SSL_SWEEP").rolling(10, min_periods=1).max().astype(bool)
    bsl_10 = sweep_sh.eq("BSL_SWEEP").rolling(10, min_periods=1).max().astype(bool)

    long_sig  = ((bos_sh==+1) | (choch_sh==+1)) & ssl_10
    short_sig = ((bos_sh==-1) | (choch_sh==-1)) & bsl_10

    if use_cisd_filter:
        cisd5  = f["cisd_5m"].shift(s).fillna(0)
        cisd15 = f["cisd_15m"].shift(s).fillna(0)
        long_sig  &= (cisd5==+1) | (cisd15==+1)
        short_sig &= (cisd5==-1) | (cisd15==-1)

    entry = np.where(long_sig, +1, np.where(short_sig, -1, 0))
    sl = np.where(entry==+1, f["low"] - f["atr"]*0.5,
         np.where(entry==-1, f["high"] + f["atr"]*0.5, np.nan))
    tag = "F:Sweep+MSS+CISD" if use_cisd_filter else "F:Sweep+MSS"
    return pd.DataFrame({"entry": entry, "sl_price": sl,
                         "reason": np.where(entry!=0, tag, "")}, index=f.index)


# ---------------------------------------------------------------------------
# STRATEGY G — HTF POI Sweep + CISD
# ---------------------------------------------------------------------------
def strategy_G(f: pd.DataFrame) -> pd.DataFrame:
    """HTF POI swept within last 5 bars + CISD on 5m or 15m within 5 bars.
    Signal columns shifted to avoid look-ahead."""
    s = C.SIGNAL_SHIFT_BARS
    poi_sw  = f["htf_poi_swept_recent_5b"].shift(s).fillna(0)
    poi_dir = f["htf_poi_dir"].shift(s).fillna(0)
    cisd5   = f["cisd_5m"].shift(s).fillna(0)
    cisd15  = f["cisd_15m"].shift(s).fillna(0)
    long_sig  = (poi_sw==1) & (poi_dir>=0) & ((cisd5==+1) | (cisd15==+1))
    short_sig = (poi_sw==1) & (poi_dir<=0) & ((cisd5==-1) | (cisd15==-1))
    entry = np.where(long_sig, +1, np.where(short_sig, -1, 0))
    sl = np.where(entry==+1, f["low"] - f["atr"]*0.3,
         np.where(entry==-1, f["high"] + f["atr"]*0.3, np.nan))
    return pd.DataFrame({"entry": entry, "sl_price": sl,
                         "reason": np.where(entry!=0, "G:HTF_POI+CISD","")}, index=f.index)


STRATEGIES = {
    "A": strategy_A, "B": strategy_B, "C": strategy_C,
    "D": strategy_D, "E": strategy_E,
    "F": strategy_F, "G": strategy_G,
}
