"""
live_trader.py — Autonomous live/paper trading loop.

End-to-end async trader that re-uses `indicators.py` + `strategies.py` as the
EXCLUSIVE signal engine. Signal consistency between backtest and live is
preserved by routing every signal through `strategies.STRATEGIES[...]`.

Architecture (15-step loop, exactly as in the spec):
  1. Fetch latest OHLCV (5m, 15m, 1h, 4h, 1d) via CCXT
  2. Update session H/L liquidity lines         (build_liquidity_lines)
  3. Update HTF POI map                         (map_htf_poi)
  4. Check for sweep events                     (detect_liquidity_sweep)
  5. Run detect_cisd() on 5m and 15m
  6. Recompute all indicators                   (strategies.build_features)
  7. Check session filter                       (strategies.session_mask)
  8. Check liquidation filter                   (liq_before_usd ≥ LIQ_MIN)
  9. Check sweep filter                         (risk_manager.check_sweep_filter)
 10. Check CISD filter                          (risk_manager.check_cisd_filter)
 11. Evaluate strategy entry conditions         (STRATEGIES[ACTIVE_STRATEGY])
 12. Size position via risk_manager             (position_size)
 13. Submit entry + SL/TP                       (executor.submit_entry)
 14. Monitor TP / SL / MTIT / session end
 15. Log & push dashboard updates

Runs in paper mode without API keys. Live mode requires BINANCE_API_KEY /
BINANCE_API_SECRET in the env (or TRADING_MODE="paper").
"""
from __future__ import annotations
import asyncio
import csv
import json
import logging
import os
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import config as C
import strategies
from strategies import build_features, session_mask, STRATEGIES
from risk_manager import (
    position_size, check_sweep_filter, check_cisd_filter, check_liq_filter,
    PropAccountState,
)
from order_executor import Order, PaperExecutor, LiveExecutor, make_executor

log = logging.getLogger("live_trader")


# ---------------------------------------------------------------------------
# CCXT fetch — tries Binance, falls back to Coinbase (sandbox-friendly)
# ---------------------------------------------------------------------------
async def fetch_ohlcv(exchange, symbol: str, timeframe: str,
                       limit: int = 500) -> pd.DataFrame:
    """Returns a tz-aware America/New_York DataFrame of OHLCV."""
    if exchange is None:
        from data_loader import load_ohlcv
        return load_ohlcv(symbol, timeframe, bars=limit)
    try:
        raw = await asyncio.get_event_loop().run_in_executor(
            None, lambda: exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit))
    except Exception as e:
        log.warning("CCXT fetch failed for %s/%s: %s — falling back to local cache",
                    symbol, timeframe, e)
        from data_loader import load_ohlcv
        return load_ohlcv(symbol, timeframe, bars=limit)
    df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.set_index("ts").tz_convert("America/New_York")
    return df[["open", "high", "low", "close", "volume"]]


# ---------------------------------------------------------------------------
# Log helpers
# ---------------------------------------------------------------------------
def _append_csv(path: Path, row: dict) -> None:
    header = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if header: w.writeheader()
        w.writerow(row)


def _log_cisd(ts, symbol, tf, direction) -> None:
    _append_csv(C.CISD_SIGNALS_CSV, {
        "timestamp": ts, "symbol": symbol, "timeframe": tf, "direction": direction,
    })


def _log_sweep(ts, symbol, sweep_type, origin) -> None:
    _append_csv(C.SWEEP_EVENTS_CSV, {
        "timestamp": ts, "symbol": symbol,
        "sweep_type": sweep_type, "level_origin": origin,
    })


# ---------------------------------------------------------------------------
# Liquidation lookup
# ---------------------------------------------------------------------------
def _liq_before_usd(symbol: str, now_ts: datetime,
                     window_sec: int = C.LIQUIDATION_WINDOW_SEC) -> float:
    """Sum of liquidation $ on this symbol within the last `window_sec` seconds."""
    if not C.LIQUIDATIONS_CSV.exists():
        return 0.0
    try:
        df = pd.read_csv(C.LIQUIDATIONS_CSV)
        if df.empty: return 0.0
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        cutoff = now_ts - timedelta(seconds=window_sec)
        sym_base = symbol.replace("/", "").replace(":USDT", "USDT")
        sub = df[(df["symbol"].str.upper() == sym_base.upper()) &
                  (df["timestamp"] >= cutoff)]
        return float(sub["total_usd"].sum())
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Position monitor
# ---------------------------------------------------------------------------
class OpenPosition:
    __slots__ = ("symbol","side","entry_price","stop","tp","size_units",
                 "entry_time","mtit_deadline","strategy","session","reason",
                 "cisd_5m_at_entry","cisd_15m_at_entry","sweep_at_entry",
                 "htf_poi_at_entry")
    def __init__(self, **kw):
        for k, v in kw.items(): setattr(self, k, v)


def _check_exits(pos: OpenPosition, last_bar: pd.Series, in_sess: bool,
                  now: datetime) -> tuple[Optional[float], Optional[str]]:
    hi, lo, close = last_bar["high"], last_bar["low"], last_bar["close"]
    side = +1 if pos.side == "buy" else -1
    if side == +1:
        if lo <= pos.stop:  return pos.stop, "SL"
        if hi >= pos.tp:    return pos.tp, "TP"
    else:
        if hi >= pos.stop:  return pos.stop, "SL"
        if lo <= pos.tp:    return pos.tp, "TP"
    if not in_sess:        return close, "SESSION_END"
    if now >= pos.mtit_deadline: return close, "MTIT"
    return None, None


# ---------------------------------------------------------------------------
# Per-symbol tick
# ---------------------------------------------------------------------------
async def process_symbol(symbol: str, exchange, executor, state, open_positions: dict):
    # 1. Fetch OHLCV
    tfs = {
        "5m": await fetch_ohlcv(exchange, symbol, "5m",  500),
        "15m": await fetch_ohlcv(exchange, symbol, "15m", 300),
        "1h":  await fetch_ohlcv(exchange, symbol, "1h",  200),
        "4h":  await fetch_ohlcv(exchange, symbol, "4h",  120),
        "1d":  await fetch_ohlcv(exchange, symbol, "1d",   60),
    }
    if any(tfs[k].empty for k in tfs):
        log.warning("[%s] empty OHLCV, skipping", symbol)
        return

    # 2-6. Recompute features (indicators.py is the exclusive signal engine)
    feats = build_features(tfs["5m"], tfs["15m"], tfs["1h"], tfs["4h"], tfs["1d"],
                            symbol=symbol)
    if len(feats) < 10: return
    now = feats.index[-1].to_pydatetime()
    last = feats.iloc[-1]

    # Log new CISD signals (only last bar)
    if last["cisd_5m"]  != 0: _log_cisd(now, symbol, "5m",  int(last["cisd_5m"]))
    if last["cisd_15m"] != 0: _log_cisd(now, symbol, "15m", int(last["cisd_15m"]))
    if last["sweep_type"]:     _log_sweep(now, symbol, last["sweep_type"], last["sweep_origin"])

    # 14. Monitor existing positions
    if symbol in open_positions:
        pos = open_positions[symbol]
        s_start, s_end = C.SESSIONS_ET[pos.session]
        in_sess = strategies._in_session_et(feats.index[-1], s_start, s_end)
        exit_px, exit_tag = _check_exits(pos, last, in_sess, now)
        if exit_tag is not None:
            gross = (exit_px - pos.entry_price) * pos.size_units * (+1 if pos.side=="buy" else -1)
            notional = pos.size_units * pos.entry_price
            cost = 2 * (notional * C.SPREAD_PCT_PER_SIDE
                        + max(C.COMMISSION_FLAT_USD, notional * C.COMMISSION_PCT_NOTIONAL))
            pnl = gross - cost
            executor.close_position_by_symbol(symbol, exit_px, exit_tag, pnl, cost)
            _append_csv(C.TRADES_LIVE_CSV, {
                "entry_ts": pos.entry_time, "exit_ts": now, "symbol": symbol,
                "strategy": pos.strategy, "session": pos.session,
                "side": "long" if pos.side=="buy" else "short",
                "entry_price": pos.entry_price, "exit_price": exit_px,
                "sl_price": pos.stop, "tp_price": pos.tp,
                "units": pos.size_units, "notional": notional,
                "gross_pnl": gross, "cost_usd": cost, "net_pnl": pnl,
                "exit_tag": exit_tag, "reason": pos.reason,
                "CISD_SIGNAL": _cisd_signal_tag(pos.cisd_5m_at_entry, pos.cisd_15m_at_entry),
                "sweep_at_entry": pos.sweep_at_entry,
                "htf_poi_at_entry": pos.htf_poi_at_entry,
            })
            del open_positions[symbol]
            if state:
                state.equity += pnl
                state.day_pnl += pnl
                state.peak_equity = max(state.peak_equity, state.equity)
            log.info("[%s] closed %s @ %.2f pnl=$%.2f tag=%s",
                     symbol, pos.side, exit_px, pnl, exit_tag)

    # Only one open position per symbol
    if symbol in open_positions: return
    if len(open_positions) >= C.LIVE_MAX_OPEN_POSITIONS: return
    if state and (state.is_busted() or state.daily_halt()): return

    # 7. Session filter
    s_start, s_end = C.SESSIONS_ET[C.ACTIVE_SESSION]
    if not strategies._in_session_et(feats.index[-1], s_start, s_end):
        return

    # 11. Strategy signal
    sig_fn = STRATEGIES[C.ACTIVE_STRATEGY]
    try:
        signals = sig_fn(feats) if C.ACTIVE_STRATEGY != "F" \
                  else sig_fn(feats, use_cisd_filter=C.USE_CISD_FILTER)
    except TypeError:
        signals = sig_fn(feats)
    entry = int(signals["entry"].iloc[-1])
    if entry == 0: return

    # 8/9/10. Extra filter gates
    if C.USE_LIQ_FILTER:
        liq_usd = _liq_before_usd(symbol, now)
        if not check_liq_filter(liq_usd): return
    if C.USE_SWEEP_FILTER:
        if not check_sweep_filter(int(last["sweep_recent_5b"])): return
    if C.USE_CISD_FILTER:
        if not check_cisd_filter(int(last["cisd_5m"]), int(last["cisd_15m"]),
                                  tf_policy=C.CISD_TIMEFRAME, trade_direction=entry):
            return

    # 12. Size position
    sl = float(signals["sl_price"].iloc[-1])
    if np.isnan(sl): return
    entry_px = float(last["close"])
    dist = abs(entry_px - sl)
    if dist <= 0: return
    equity = state.equity if state else 10_000.0
    ps = position_size(equity, entry_px, sl)

    # MTIT no-entry check
    session_end_dt = _session_end_dt(feats.index[-1], s_end)
    mtit_deadline = feats.index[-1] + pd.Timedelta(hours=C.ACTIVE_MTIT_HOURS)
    effective_close = min(session_end_dt, mtit_deadline)
    mins_to_close = (effective_close - feats.index[-1]).total_seconds() / 60
    if mins_to_close <= C.NO_ENTRY_WITHIN_MIN_OF_MTIT: return

    tp = entry_px + entry * dist * C.ACTIVE_RR
    side = "buy" if entry == +1 else "sell"
    order = Order(symbol=symbol, side=side, qty=ps.units,
                   price=entry_px, stop_loss=sl, take_profit=tp)

    # 13. Submit
    order = executor.submit_entry(order)
    open_positions[symbol] = OpenPosition(
        symbol=symbol, side=side, entry_price=entry_px, stop=sl, tp=tp,
        size_units=ps.units, entry_time=now,
        mtit_deadline=effective_close.to_pydatetime(),
        strategy=C.ACTIVE_STRATEGY, session=C.ACTIVE_SESSION,
        reason=str(signals["reason"].iloc[-1]),
        cisd_5m_at_entry=int(last["cisd_5m"]),
        cisd_15m_at_entry=int(last["cisd_15m"]),
        sweep_at_entry=int(last["sweep_recent_5b"]),
        htf_poi_at_entry=int(last["htf_poi_swept_recent_5b"]),
    )
    log.info("[%s] opened %s @ %.2f SL=%.2f TP=%.2f units=%.6f",
             symbol, side, entry_px, sl, tp, ps.units)


def _session_end_dt(now: pd.Timestamp, end_hhmm: str) -> pd.Timestamp:
    h, m = map(int, end_hhmm.split(":"))
    end = now.normalize() + pd.Timedelta(hours=h, minutes=m)
    if end <= now: end += pd.Timedelta(days=1)
    return end


def _cisd_signal_tag(c5: int, c15: int) -> str:
    if c5 != 0 and c15 != 0: return "both"
    if c5 != 0:              return "5m"
    if c15 != 0:             return "15m"
    return "none"


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
async def live_signal_loop() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[
                            logging.FileHandler(C.SYSTEM_EVENTS_LOG),
                            logging.StreamHandler(),
                        ])
    exchange = None
    if C.TRADING_MODE == "live_real" and C.API_KEY:
        try:
            import ccxt
            exchange = ccxt.binance({"apiKey": C.API_KEY, "secret": C.API_SECRET,
                                      "enableRateLimit": True,
                                      "options": {"defaultType": "future"}})
            log.info("CCXT Binance exchange initialized (live)")
        except Exception as e:
            log.error("CCXT init failed: %s — running paper fallback.", e)
            exchange = None

    state = PropAccountState() if C.USE_PROP_RULES else None
    executor = make_executor(exchange)
    open_positions: dict[str, OpenPosition] = {}

    log.info("Live trader starting | mode=%s strategy=%s session=%s MTIT=%dh RR=%.1f",
             C.TRADING_MODE, C.ACTIVE_STRATEGY, C.ACTIVE_SESSION,
             C.ACTIVE_MTIT_HOURS, C.ACTIVE_RR)

    while True:
        for symbol in C.SYMBOLS:
            try:
                await process_symbol(symbol, exchange, executor, state, open_positions)
            except Exception as exc:
                log.error("Error on %s: %s\n%s", symbol, exc, traceback.format_exc())
        await asyncio.sleep(C.LIVE_LOOP_POLL_SECONDS)


if __name__ == "__main__":
    asyncio.run(live_signal_loop())
