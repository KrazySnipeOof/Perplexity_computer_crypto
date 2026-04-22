"""
monte_carlo.py — 5 MC pass types per spec:
  1. Trade Sequence reshuffle
  2. Prop Pass Rate via sample-with-replacement
  3. Cost sensitivity  (optimistic/base/pessimistic)
  4. MTIT sensitivity (4h / 5h / 6h)
  5. Filter sensitivity (sweep ON/OFF, CISD off/5m/15m/both)
"""
from __future__ import annotations
import numpy as np
import pandas as pd

import config as C


def mc_trade_sequence(trades: pd.DataFrame, n: int = C.MONTE_CARLO_N,
                      seed: int = 0) -> dict:
    """Reshuffle the realized trade sequence; compute equity percentiles."""
    if trades.empty:
        return {"equity_paths": None, "percentiles": None}
    pnl = trades["net_pnl"].values
    rng = np.random.default_rng(seed)
    paths = np.zeros((n, len(pnl)))
    for i in range(n):
        shuffled = rng.permutation(pnl)
        paths[i] = shuffled.cumsum()
    pct = np.percentile(paths, C.MC_PERCENTILES, axis=0)
    return {"equity_paths": paths, "percentiles": pct,
            "percentile_labels": C.MC_PERCENTILES}


def mc_prop_pass_rate(trades: pd.DataFrame, n: int = C.MONTE_CARLO_N,
                      seed: int = 0) -> float:
    """Sample-with-replacement; % of runs that hit profit target without bust."""
    if trades.empty:
        return 0.0
    pnl = trades["net_pnl"].values
    rng = np.random.default_rng(seed)
    n_trades = max(30, len(pnl))
    passed = 0
    for _ in range(n):
        sample = rng.choice(pnl, size=n_trades, replace=True)
        eq = C.PROP_ACCOUNT_SIZE + sample.cumsum()
        busted = (C.PROP_ACCOUNT_SIZE - np.minimum.accumulate(eq) >= C.PROP_MAX_DRAWDOWN).any()
        if busted:
            continue
        if (eq >= C.PROP_ACCOUNT_SIZE + C.PROP_PROFIT_TARGET).any():
            passed += 1
    return passed / n * 100


def mc_cost_sensitivity(results_by_scenario: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """results_by_scenario: {"optimistic":trades_df, "base":..., "pessimistic":...}"""
    rows = []
    for scen, t in results_by_scenario.items():
        if t is None or t.empty:
            continue
        r = t["net_pnl"] / 10_000.0
        rows.append({
            "scenario": scen,
            "sharpe": (r.mean()/r.std()*np.sqrt(252*24*12)) if r.std()>0 else 0,
            "net_profit": t["net_pnl"].sum(),
            "win_rate": (t["net_pnl"]>0).mean()*100,
            "total_trades": len(t),
        })
    return pd.DataFrame(rows)


def mc_mtit_sensitivity(results_by_mtit: dict[int, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for mtit, t in results_by_mtit.items():
        if t is None or t.empty:
            continue
        r = t["net_pnl"] / 10_000.0
        rows.append({
            "mtit_hours": mtit,
            "sharpe": (r.mean()/r.std()*np.sqrt(252*24*12)) if r.std()>0 else 0,
            "net_profit": t["net_pnl"].sum(),
            "win_rate": (t["net_pnl"]>0).mean()*100,
            "mtit_exit_pct": (t["exit_tag"]=="MTIT").mean()*100,
            "total_trades": len(t),
        })
    return pd.DataFrame(rows)


def mc_filter_sensitivity(results_by_filter: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for label, t in results_by_filter.items():
        if t is None or t.empty:
            continue
        r = t["net_pnl"] / 10_000.0
        rows.append({
            "filter": label,
            "sharpe": (r.mean()/r.std()*np.sqrt(252*24*12)) if r.std()>0 else 0,
            "win_rate": (t["net_pnl"]>0).mean()*100,
            "total_trades": len(t),
            "net_profit": t["net_pnl"].sum(),
        })
    return pd.DataFrame(rows)
