"""
config.py — Global configuration for the autonomous scalping system.

Central source of truth for:
  - Exchange / symbols / timeframes
  - Session windows (ET)
  - Scalping MTIT rules
  - Cost model (spread, commission, slippage, funding)
  - Risk / prop firm parameters
  - Strategy / filter toggles
  - Monte Carlo / backtest windows
  - Paths to logs, data, charts

All timestamps are Eastern Time (America/New_York) — convert on ingest.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR     = PROJECT_ROOT / "data"
LOGS_DIR     = PROJECT_ROOT / "logs"
OUTPUT_DIR   = PROJECT_ROOT / "output"
CHARTS_DIR   = OUTPUT_DIR / "charts"

for _p in (DATA_DIR, LOGS_DIR, OUTPUT_DIR, CHARTS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# Log file targets
TRADES_LIVE_CSV    = LOGS_DIR / "trades_live.csv"
LIQUIDATIONS_CSV   = LOGS_DIR / "liquidations_log.csv"
SWEEP_EVENTS_CSV   = LOGS_DIR / "sweep_events.csv"
CISD_SIGNALS_CSV   = LOGS_DIR / "cisd_signals.csv"
SYSTEM_EVENTS_LOG  = LOGS_DIR / "system_events.log"
SUMMARY_RESULTS    = OUTPUT_DIR / "summary_results.csv"

# ---------------------------------------------------------------------------
# DATA SOURCE (Phase 4 REDO: local CSVs only — NO external fetching)
# ---------------------------------------------------------------------------
DATA_SOURCE    = "local_csv"        # local_csv | (reserved) ccxt
DATA_END_DATE  = "2025-12-31"       # hard cutoff for all backtests
DATA_RAW_DIR   = PROJECT_ROOT / "data" / "ohlcv"
DATA_CACHE_DIR = PROJECT_ROOT / "data" / "cache"

# ---------------------------------------------------------------------------
# TRADING MODE / EXCHANGE
# ---------------------------------------------------------------------------
TRADING_MODE = os.environ.get("TRADING_MODE", "paper")  # paper | live_prop | live_real
EXCHANGE     = "binance"
API_KEY      = os.environ.get("BINANCE_API_KEY", "")
API_SECRET   = os.environ.get("BINANCE_API_SECRET", "")

SYMBOLS      = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"]
TIMEFRAMES   = ["1m", "5m", "15m", "1D"]
PRIMARY_ENTRY_TF = "5m"

# ---------------------------------------------------------------------------
# ACTIVE STRATEGY (auto-populated by backtest winner)
# ---------------------------------------------------------------------------
ACTIVE_STRATEGY   = "A"        # A | B | C | D | E | F | G
ACTIVE_SESSION    = "NY_AM"
ACTIVE_MTIT_HOURS = 4
ACTIVE_RR         = 2.0

USE_LIQ_FILTER    = True
USE_CISD_FILTER   = True
USE_SWEEP_FILTER  = True
CISD_TIMEFRAME    = "5m"       # 5m | 15m | both
USE_PROP_RULES    = False

# ---------------------------------------------------------------------------
# SESSION WINDOWS (Eastern Time — America/New_York)
#   (start_hhmm, end_hhmm) both inclusive at start, exclusive at end
# ---------------------------------------------------------------------------
SESSIONS_ET: dict[str, tuple[str, str]] = {
    "NY_AM":             ("09:30", "12:30"),
    "NY_OPEN_SPIKE":     ("09:30", "10:30"),
    "LONDON_NY_OVERLAP": ("11:00", "12:00"),
    "NY_PM":             ("13:30", "15:30"),
    "NY_CLOSE":          ("15:00", "16:00"),
    "LONDON_AM":         ("03:00", "06:00"),
    "LONDON_NY_PREMKT":  ("08:00", "09:30"),
    "ASIA":              ("20:00", "23:59"),  # wraps into next day at 00:00
    "FULL_24H":          ("00:00", "23:59"),
}

# Sessions used for liquidity-line tracking (session high/low)
LIQUIDITY_SESSIONS = ["NY_AM", "LONDON_AM", "ASIA"]

# ---------------------------------------------------------------------------
# SCALPING MTIT (Max Trade In Time) RULES
# ---------------------------------------------------------------------------
MAX_TRADE_DURATION_HOURS = 4
MTIT_VARIANTS            = [4, 5, 6]
FORCE_CLOSE_ON_MTIT      = True
NO_ENTRY_WITHIN_MIN_OF_MTIT = 15  # minutes

EXIT_TAGS = ("TP", "SL", "SESSION_END", "MTIT")

# ---------------------------------------------------------------------------
# RISK-REWARD MATRIX (every strategy × session × MTIT)
# ---------------------------------------------------------------------------
RR_MATRIX = [0.3, 0.5, 1.0, 2.0, 3.0, 4.0]
RISK_PER_TRADE_PCT = 0.01       # 1% live/real
MAX_RISK_PER_TRADE_PCT = 0.02

# ---------------------------------------------------------------------------
# TRANSACTION COSTS
# ---------------------------------------------------------------------------
# Live / Paper
SPREAD_PCT_PER_SIDE        = 0.0001        # 0.01% per side
COMMISSION_FLAT_USD        = 0.50          # per trade
COMMISSION_PCT_NOTIONAL    = 0.0002        # 0.02% notional
COMMISSION_USE_GREATER     = True
SLIPPAGE_TICKS_MIN         = 1
SLIPPAGE_TICKS_MAX         = 3
SLIPPAGE_MTIT_EXTRA_TICKS  = 1             # +1 tick urgency penalty on MTIT close
FUNDING_RATE_PCT_PER_PERIOD = 0.0001       # 0.01% / 8h period

# Prop firm overrides
PROP_SLIPPAGE_TICKS_MIN = 1
PROP_SLIPPAGE_TICKS_MAX = 2
PROP_OVERNIGHT_FUNDING  = 0.0              # no overnight holds allowed

# Cost sensitivity scenarios
COST_SCENARIOS = {
    "optimistic": 0.5,
    "base":       1.0,
    "pessimistic": 2.0,
}

# ---------------------------------------------------------------------------
# PROP FIRM PARAMETERS
# ---------------------------------------------------------------------------
PROP_ACCOUNT_SIZE     = 5000
PROP_PROFIT_TARGET    = 500   # pass at $5,500
PROP_MAX_DRAWDOWN     = 300   # bust at $4,700
PROP_DAILY_DRAWDOWN   = 200   # halt day at -$200
PROP_OVERNIGHT_HOLDS  = False

# ---------------------------------------------------------------------------
# MONTE CARLO
# ---------------------------------------------------------------------------
MONTE_CARLO_N       = 1000
MC_PERCENTILES      = [5, 25, 50, 75, 95]

# ---------------------------------------------------------------------------
# LIQUIDATION FILTER
# ---------------------------------------------------------------------------
LIQUIDATION_MIN_USD    = 100_000
LIQUIDATION_WINDOW_SEC = 300    # 5 min look-back for LIQ_BEFORE
BINANCE_LIQ_WS_URL     = "wss://fstream.binance.com/ws/!forceOrder@arr"

# ---------------------------------------------------------------------------
# SWEEP / LIQUIDITY DETECTION
# ---------------------------------------------------------------------------
SWEEP_LOOKFORWARD_BARS = 3          # bars to close back inside after wick
SWEEP_BUFFER_PCT       = 0.1        # for HTF POI sweeps (% penetration)
SWEEP_MIN_TICK_PENETRATION = 1

EQUAL_HL_THRESHOLD_PCT = 0.0005     # 0.05% — matches LuxAlgo default

# ---------------------------------------------------------------------------
# INDICATOR DEFAULTS (LuxAlgo Smart Money Concepts aligned)
# ---------------------------------------------------------------------------
INTERNAL_SWING_SIZE = 5             # leg(size=5) for internal structure
SWING_SIZE          = 50            # leg(size=50) for swing structure
OB_MITIGATION       = "high/low"    # "high/low" | "close"
MAX_ORDER_BLOCKS    = 10
FVG_LOOKBACK_BARS   = 100

# Williams fractal swing points (Swing-pts.txt): n = 2
SWING_POINTS_N = 2

# CISD line extension
CISD_LOOK_AHEAD_BARS = 5

# ---------------------------------------------------------------------------
# BACKTEST WINDOWS
# ---------------------------------------------------------------------------
BACKTEST_WINDOWS = [
    ("2020-01-01", "2025-12-31"),   # full 6-year sample
    ("2021-01-01", "2025-12-31"),   # bull-cycle sample
    ("2025-01-01", "2025-12-31"),   # recent-only
]

# ---------------------------------------------------------------------------
# METRIC SANITY BOUNDS (Phase 4 REDO — flag with ⚠️ when exceeded)
# ---------------------------------------------------------------------------
METRIC_SANITY_BOUNDS = {
    "SHARPE_MAX":            20.0,   # hard ceiling (anything beyond = bug)
    "SHARPE_REALISTIC_MAX":   5.0,   # above this = suspicious
    "EV_MIN":                -1.0,
    "EV_MAX":                 3.0,
    "WIN_RATE_MIN":           0.05,
    "WIN_RATE_MAX":           0.98,
    "MAX_DRAWDOWN_MIN":       0.001,
}

# Look-ahead guard: bars to shift() when comparing signals (0=instant fill, 1=next bar)
SIGNAL_SHIFT_BARS = 1

BTC_BENCHMARK_SYMBOL = "BTC/USDT"

# ---------------------------------------------------------------------------
# LIVE LOOP
# ---------------------------------------------------------------------------
LIVE_LOOP_POLL_SECONDS = 10
LIVE_MAX_OPEN_POSITIONS = 3
