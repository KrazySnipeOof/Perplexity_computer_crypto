"""
studies.py — Liquidity edge studies L1–L5.
Takes the full trades DataFrame + sweep_events log and produces study tables.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def L1_session_sweep_as_trigger(trades: pd.DataFrame) -> pd.DataFrame:
    """Entries within 5 bars of a sweep vs not. Win rate, avg R, Sharpe."""
    g = trades.assign(group=np.where(trades["sweep_recent_5b_at_entry"]==1,
                                     "sweep_confirmed", "no_sweep"))
    return g.groupby("group").agg(
        trades=("net_pnl","count"),
        win_rate=("net_pnl", lambda x: (x>0).mean()*100),
        avg_r=("r_multiple","mean"),
        sharpe=("r_multiple", lambda x: (x.mean()/x.std()) if x.std()>0 else 0),
        net_pnl=("net_pnl","sum"),
    ).reset_index()


def L2_htf_poi_sweep_as_confirmation(trades: pd.DataFrame) -> pd.DataFrame:
    g = trades.assign(group=np.where(trades["htf_poi_swept_at_entry"]==1,
                                     "HTF_POI_SWEPT","NO_HTF_SWEEP"))
    return g.groupby("group").agg(
        trades=("net_pnl","count"),
        win_rate=("net_pnl", lambda x: (x>0).mean()*100),
        avg_win=("net_pnl", lambda x: x[x>0].mean() if (x>0).any() else 0),
        avg_loss=("net_pnl", lambda x: x[x<=0].mean() if (x<=0).any() else 0),
        sharpe=("r_multiple", lambda x: (x.mean()/x.std()) if x.std()>0 else 0),
        max_dd=("net_pnl", lambda x: (x.cumsum() - x.cumsum().cummax()).min()),
    ).reset_index()


def L3_sweep_cisd_confluence(trades: pd.DataFrame) -> pd.DataFrame:
    sweep = trades["sweep_recent_5b_at_entry"]==1
    cisd  = trades["cisd_5m_at_entry"]!=0
    group = np.where(sweep & cisd, "BOTH",
            np.where(sweep & ~cisd, "SWEEP_ONLY",
            np.where(~sweep & cisd, "CISD_ONLY", "NEITHER")))
    g = trades.assign(group=group)
    return g.groupby("group").agg(
        trades=("net_pnl","count"),
        win_rate=("net_pnl", lambda x: (x>0).mean()*100),
        avg_r=("r_multiple","mean"),
        sharpe=("r_multiple", lambda x: (x.mean()/x.std()) if x.std()>0 else 0),
        net_pnl=("net_pnl","sum"),
    ).reset_index()


def L4_sweep_failure_rate(sweep_events: pd.DataFrame) -> pd.DataFrame:
    """% of sweeps that did NOT reverse — grouped by session/asset/hour."""
    if sweep_events.empty:
        return pd.DataFrame()
    s = sweep_events.copy()
    s["hour"] = pd.to_datetime(s["timestamp"]).dt.hour
    s["reversed"] = s["bars_to_close_back"].notna() & (s["bars_to_close_back"] >= 0)
    out = s.groupby(["session_of_origin","symbol","hour"]).agg(
        total=("reversed","count"),
        reversed=("reversed","sum"),
    ).reset_index()
    out["false_rate_pct"] = (1 - out["reversed"]/out["total"])*100
    return out


def L5_level_type_strength(trades: pd.DataFrame, sweep_events: pd.DataFrame) -> pd.DataFrame:
    """Win rate by level type (session H/L vs PDH/PDL vs HTF POI vs EQH/EQL)."""
    if trades.empty or sweep_events.empty:
        return pd.DataFrame()
    # join trades to nearest preceding sweep by timestamp
    t = trades.copy()
    s = sweep_events.sort_values("timestamp")
    t["entry_ts"] = pd.to_datetime(t["entry_ts"])
    t = t.sort_values("entry_ts")
    merged = pd.merge_asof(t, s, left_on="entry_ts", right_on="timestamp",
                           direction="backward", tolerance=pd.Timedelta(minutes=30))
    merged["level_type"] = merged["level_origin"].fillna("NONE")
    return merged.groupby("level_type").agg(
        trades=("net_pnl","count"),
        win_rate=("net_pnl", lambda x: (x>0).mean()*100 if len(x) else 0),
        avg_r=("r_multiple","mean"),
        sharpe=("r_multiple", lambda x: (x.mean()/x.std()) if x.std()>0 else 0),
    ).reset_index()
