"""
risk_manager.py — Position sizing, prop firm rules, filter checks.

Phase 3 target. This Phase 1 skeleton ships the core position-sizing
function used by both the backtester and live trader so signal-to-sizing
behaviour stays identical across the two.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal
import config as C


@dataclass
class PositionSize:
    units: float
    notional_usd: float
    risk_usd: float
    stop_distance: float


def position_size(
    account_equity: float,
    entry_price: float,
    stop_price: float,
    risk_pct: float = C.RISK_PER_TRADE_PCT,
) -> PositionSize:
    risk_usd = account_equity * risk_pct
    stop_dist = abs(entry_price - stop_price)
    if stop_dist <= 0:
        raise ValueError("Stop distance must be > 0")
    units = risk_usd / stop_dist
    return PositionSize(
        units=units, notional_usd=units * entry_price,
        risk_usd=risk_usd, stop_distance=stop_dist,
    )


# ---------------------------------------------------------------------------
# Filter gates
# ---------------------------------------------------------------------------
def check_sweep_filter(sweep_events_recent_5_bars: int) -> bool:
    """Pass if at least one confirmed sweep occurred in the last 5 bars."""
    return sweep_events_recent_5_bars >= 1


def check_cisd_filter(cisd_5m: int, cisd_15m: int,
                      tf_policy: str = C.CISD_TIMEFRAME,
                      trade_direction: int = 0) -> bool:
    if tf_policy == "5m":
        return cisd_5m == trade_direction and trade_direction != 0
    if tf_policy == "15m":
        return cisd_15m == trade_direction and trade_direction != 0
    if tf_policy == "both":
        return cisd_5m == trade_direction and cisd_15m == trade_direction
    return True


def check_liq_filter(liq_before_usd: float,
                     min_usd: float = C.LIQUIDATION_MIN_USD) -> bool:
    return liq_before_usd >= min_usd


# ---------------------------------------------------------------------------
# Prop-firm breach checks
# ---------------------------------------------------------------------------
@dataclass
class PropAccountState:
    equity: float = C.PROP_ACCOUNT_SIZE
    day_pnl: float = 0.0
    peak_equity: float = C.PROP_ACCOUNT_SIZE

    def is_passed(self) -> bool:
        return self.equity >= C.PROP_ACCOUNT_SIZE + C.PROP_PROFIT_TARGET

    def is_busted(self) -> bool:
        drawdown = self.peak_equity - self.equity
        return drawdown >= C.PROP_MAX_DRAWDOWN

    def daily_halt(self) -> bool:
        return self.day_pnl <= -C.PROP_DAILY_DRAWDOWN
