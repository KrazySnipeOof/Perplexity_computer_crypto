"""
backtest.py — Vectorized-ish scalping backtester.

Given pre-built features DataFrame + strategy entry signals, runs:
  - entry on signal bar (next-bar fill with slippage)
  - exit on TP / SL / SESSION_END / MTIT
  - cost model: spread + commission (greater of flat vs pct) + slippage + funding
  - no entries within NO_ENTRY_WITHIN_MIN_OF_MTIT of MTIT expiry
  - session filter (active session only)

Output: DataFrame of trades with every field required by summary_results.csv.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, asdict
from typing import Callable

import config as C
from indicators import _in_session_et


@dataclass
class TradeConfig:
    strategy: str
    symbol: str
    session: str
    mtit_hours: int
    rr: float
    use_sweep_filter: bool = False
    use_cisd_filter: bool = False
    cisd_tf: str = "5m"
    cost_multiplier: float = 1.0
    mode: str = "live_real"   # "live_real" | "prop"


def _cost_per_leg(notional: float, mult: float, mode: str) -> float:
    spread = notional * C.SPREAD_PCT_PER_SIDE * mult
    commission = max(C.COMMISSION_FLAT_USD,
                     notional * C.COMMISSION_PCT_NOTIONAL) if C.COMMISSION_USE_GREATER \
                 else notional * C.COMMISSION_PCT_NOTIONAL
    commission *= mult
    return spread + commission


def _apply_slip(price: float, side: int, tick: float, mtit_close: bool,
                mult: float, mode: str) -> float:
    """side +1 = we are buying; -1 = we are selling."""
    if mode == "prop":
        lo, hi = C.PROP_SLIPPAGE_TICKS_MIN, C.PROP_SLIPPAGE_TICKS_MAX
    else:
        lo, hi = C.SLIPPAGE_TICKS_MIN, C.SLIPPAGE_TICKS_MAX
    ticks = np.random.randint(lo, hi + 1)
    if mtit_close:
        ticks += C.SLIPPAGE_MTIT_EXTRA_TICKS
    return price + side * ticks * tick * mult


def run_backtest(features: pd.DataFrame, signals: pd.DataFrame,
                 cfg: TradeConfig, equity: float = 10_000.0,
                 seed: int = 0) -> pd.DataFrame:
    """
    Core backtester. Returns trades DataFrame.
    Features must have: open, high, low, close, atr columns.
    Signals must have: entry (+1/-1/0), sl_price, reason.
    """
    rng = np.random.default_rng(seed)
    ohlc = features[["open","high","low","close","atr"]].copy()
    ohlc["ts"] = ohlc.index

    # Session mask
    s_start, s_end = C.SESSIONS_ET[cfg.session]
    in_sess = np.array([_in_session_et(t, s_start, s_end) for t in ohlc.index])

    # Entry mask: signal + in-session + no entry too close to MTIT
    mtit_bars = cfg.mtit_hours * 12   # 5-min bars
    no_entry_bars = C.NO_ENTRY_WITHIN_MIN_OF_MTIT // 5
    sig_entry = signals["entry"].values.astype(int)
    can_enter = in_sess.copy()

    trades = []
    tick_size = 0.01   # crypto USD tick — fine for all 4 symbols
    n = len(ohlc)
    open_idx = -1
    open_side = 0
    open_entry_px = np.nan
    open_sl = np.nan
    open_tp = np.nan
    open_ts = None
    reason = ""

    highs = ohlc["high"].values
    lows  = ohlc["low"].values
    opens = ohlc["open"].values
    closes = ohlc["close"].values
    ts_arr = ohlc.index.to_numpy()

    for i in range(n - 1):
        # -------- Manage open trade first --------
        if open_idx >= 0:
            hi, lo = highs[i], lows[i]
            bars_open = i - open_idx
            exit_px, exit_tag = np.nan, None

            # SL / TP intrabar — conservative: assume SL hits first on adverse bar
            if open_side == +1:
                sl_hit = lo <= open_sl
                tp_hit = hi >= open_tp
            else:
                sl_hit = hi >= open_sl
                tp_hit = lo <= open_tp
            if sl_hit and tp_hit:
                exit_px, exit_tag = open_sl, "SL"
            elif sl_hit:
                exit_px, exit_tag = open_sl, "SL"
            elif tp_hit:
                exit_px, exit_tag = open_tp, "TP"

            # Session end
            if exit_tag is None and not in_sess[i]:
                exit_px, exit_tag = closes[i], "SESSION_END"

            # MTIT expiry
            if exit_tag is None and bars_open >= mtit_bars:
                exit_px, exit_tag = closes[i], "MTIT"

            if exit_tag is not None:
                mtit_close = exit_tag == "MTIT"
                fill_px = _apply_slip(exit_px, -open_side, tick_size, mtit_close,
                                      cfg.cost_multiplier, cfg.mode)
                # Position sized for 1% risk on 10k = $100
                risk_usd = equity * C.RISK_PER_TRADE_PCT
                units = risk_usd / abs(open_entry_px - open_sl)
                notional = units * open_entry_px
                cost = _cost_per_leg(notional, cfg.cost_multiplier, cfg.mode) * 2
                gross = (fill_px - open_entry_px) * units * open_side
                pnl = gross - cost
                trades.append({
                    "entry_ts": open_ts, "exit_ts": ts_arr[i], "symbol": cfg.symbol,
                    "strategy": cfg.strategy, "session": cfg.session,
                    "mtit_hours": cfg.mtit_hours, "rr": cfg.rr,
                    "side": "long" if open_side==+1 else "short",
                    "entry_price": open_entry_px, "exit_price": fill_px,
                    "sl_price": open_sl, "tp_price": open_tp,
                    "units": units, "notional": notional,
                    "gross_pnl": gross, "cost_usd": cost, "net_pnl": pnl,
                    "exit_tag": exit_tag, "bars_held": bars_open,
                    "r_multiple": pnl / risk_usd if risk_usd > 0 else 0,
                    "reason": reason,
                    "cisd_5m_at_entry": int(features["cisd_5m"].iloc[open_idx]),
                    "cisd_15m_at_entry": int(features["cisd_15m"].iloc[open_idx]),
                    "sweep_present_at_entry": int(features["sweep_present"].iloc[open_idx]),
                    "sweep_recent_5b_at_entry": int(features["sweep_recent_5b"].iloc[open_idx]),
                    "htf_poi_swept_at_entry": int(features["htf_poi_swept_recent_5b"].iloc[open_idx]),
                    "daily_bias_at_entry": int(features["daily_bias"].iloc[open_idx]),
                })
                open_idx = -1; open_side = 0

        # -------- Open a new trade if flat --------
        if open_idx < 0 and sig_entry[i] != 0 and can_enter[i]:
            # don't open if we're within no_entry_bars of session end OR mtit ceiling
            bars_to_close = 0
            for k in range(i+1, min(i+mtit_bars+1, n)):
                if not in_sess[k]:
                    bars_to_close = k - i
                    break
            else:
                bars_to_close = mtit_bars
            if bars_to_close <= no_entry_bars:
                continue

            side = sig_entry[i]
            # Fill next bar open with slippage
            if i + 1 >= n: break
            entry_fill = _apply_slip(opens[i+1], side, tick_size, False,
                                     cfg.cost_multiplier, cfg.mode)
            sl_px = signals["sl_price"].iloc[i]
            if np.isnan(sl_px) or sl_px == 0:
                continue
            dist = abs(entry_fill - sl_px)
            if dist <= 0: continue
            tp_px = entry_fill + side * dist * cfg.rr

            open_idx = i + 1
            open_side = side
            open_entry_px = entry_fill
            open_sl = sl_px
            open_tp = tp_px
            open_ts = ts_arr[i+1]
            reason = signals["reason"].iloc[i]

    return pd.DataFrame(trades)


# ---------------------------------------------------------------------------
# METRICS
# ---------------------------------------------------------------------------
def compute_metrics(trades: pd.DataFrame, benchmark_returns: pd.Series | None = None,
                    cfg: TradeConfig | None = None) -> dict:
    if trades.empty:
        return {"total_trades": 0}
    wins = trades[trades["net_pnl"] > 0]
    losses = trades[trades["net_pnl"] <= 0]
    eq = trades["net_pnl"].cumsum()
    peak = eq.cummax()
    dd = (eq - peak)
    ret = trades["net_pnl"] / 10_000.0
    sharpe = (ret.mean() / ret.std() * np.sqrt(252*24*12)) if ret.std() > 0 else 0
    rr_real = abs(wins["net_pnl"].mean() / losses["net_pnl"].mean()) \
              if len(losses) and losses["net_pnl"].mean() != 0 else np.nan

    exits = trades["exit_tag"].value_counts(normalize=True) * 100
    m = {
        "total_trades": len(trades),
        "win_rate": len(wins)/len(trades)*100,
        "loss_rate": len(losses)/len(trades)*100,
        "avg_win_net": wins["net_pnl"].mean() if len(wins) else 0,
        "avg_loss_net": losses["net_pnl"].mean() if len(losses) else 0,
        "net_profit": trades["net_pnl"].sum(),
        "max_drawdown": dd.min(),
        "sharpe": sharpe,
        "realized_rr": rr_real,
        "total_commission": trades["cost_usd"].sum(),
        "mtit_exit_pct": float(exits.get("MTIT", 0.0)),
        "session_end_exit_pct": float(exits.get("SESSION_END", 0.0)),
        "tp_exit_pct": float(exits.get("TP", 0.0)),
        "sl_exit_pct": float(exits.get("SL", 0.0)),
    }

    # Sweep / CISD / liq conditional metrics
    sw = trades[trades["sweep_recent_5b_at_entry"] == 1]
    m["sweep_win_rate"] = (sw["net_pnl"] > 0).mean()*100 if len(sw) else np.nan
    poi = trades[trades["htf_poi_swept_at_entry"] == 1]
    m["htf_poi_sweep_win_rate"] = (poi["net_pnl"] > 0).mean()*100 if len(poi) else np.nan
    c5 = trades[trades["cisd_5m_at_entry"] != 0]
    m["cisd_5m_win_rate"] = (c5["net_pnl"] > 0).mean()*100 if len(c5) else np.nan
    c15 = trades[trades["cisd_15m_at_entry"] != 0]
    m["cisd_15m_win_rate"] = (c15["net_pnl"] > 0).mean()*100 if len(c15) else np.nan
    both = trades[(trades["sweep_recent_5b_at_entry"]==1) & (trades["cisd_5m_at_entry"]!=0)]
    m["cisd_confluence_win_rate"] = (both["net_pnl"] > 0).mean()*100 if len(both) else np.nan

    # Prop pass / bust
    if cfg and cfg.mode == "prop":
        eq_dollar = C.PROP_ACCOUNT_SIZE + eq
        m["prop_passed"] = bool((eq_dollar >= C.PROP_ACCOUNT_SIZE + C.PROP_PROFIT_TARGET).any())
        m["prop_busted"] = bool((C.PROP_ACCOUNT_SIZE - eq_dollar.cummin() >= C.PROP_MAX_DRAWDOWN).any())

    # Attach sanity flags (Phase 4 REDO)
    m.update(_sanity_flags(m))
    return m


# ---------------------------------------------------------------------------
# SANITY BOUNDS WRAPPER  (Phase 4 REDO)
# ---------------------------------------------------------------------------
def _sanity_flags(m: dict) -> dict:
    """Compare metrics against C.METRIC_SANITY_BOUNDS and append warning flags.
    Adds boolean fields: sharpe_warn, sharpe_hard_warn, ev_warn, wr_warn, dd_warn,
    plus a summary 'sanity_ok' (True if all within realistic bounds)."""
    B = C.METRIC_SANITY_BOUNDS
    out = {}

    sharpe = float(m.get("sharpe", 0) or 0)
    out["sharpe_hard_warn"] = abs(sharpe) > B["SHARPE_MAX"]
    out["sharpe_warn"]      = abs(sharpe) > B["SHARPE_REALISTIC_MAX"]

    # EV = net_profit / total_trades expressed as R-multiple; we approximate
    # via avg trade PnL / avg loss magnitude
    avg_loss = abs(m.get("avg_loss_net", 0) or 0)
    ntr = max(1, int(m.get("total_trades", 0) or 0))
    avg_pnl = (m.get("net_profit", 0) or 0) / ntr
    ev_r = (avg_pnl / avg_loss) if avg_loss > 0 else 0.0
    out["ev_r"] = round(ev_r, 4)
    out["ev_warn"] = (ev_r < B["EV_MIN"]) or (ev_r > B["EV_MAX"])

    wr = float(m.get("win_rate", 0) or 0) / 100.0
    out["wr_warn"] = (wr < B["WIN_RATE_MIN"]) or (wr > B["WIN_RATE_MAX"])

    dd = abs(float(m.get("max_drawdown", 0) or 0))
    # dd in dollars; compare as fraction of account base (10k default)
    dd_frac = dd / 10_000.0
    out["dd_warn"] = dd_frac < B["MAX_DRAWDOWN_MIN"] and ntr > 10  # unrealistic near-zero DD

    out["sanity_ok"] = not any([
        out["sharpe_warn"], out["ev_warn"], out["wr_warn"], out["dd_warn"]
    ])
    return out
