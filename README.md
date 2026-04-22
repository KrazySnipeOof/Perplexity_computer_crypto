# Autonomous Scalping System — Phase 4 REDO

Multi-asset Smart-Money-Concepts scalping engine with full backtest grid,
Monte Carlo, a QuantConnect-styled Streamlit console, and a live execution
path that imports the same signal engine used in backtest.

Built from a TradingView/PineScript stack (Smart Money OB · CISD · Liquidity /
Session levels · Williams Swing Points) and converted to pure Python.

---

## Phase 4 REDO scope

* **Data source:** local pre-provided OHLCV (no external fetch). 1-minute
  data for BTC/ETH/XRP cover **2020 – 2025 (~6 years)**, SOL **2023 – 2025 (3 years)**.
  Loaded and resampled to 5m/15m/1h/4h/1d via `data_loader.py`; parquet-cached.
* **4 symbols:** BTCUSDT, ETHUSDT, SOLUSDT, XRPUSDT.
* **4 timeframes:** 1m, 5m, 15m, 1D.
* **Backtest window (grid):** 2025-01-01 → 2025-12-31 (1,440 configs).
* **Look-ahead prevention:** every signal condition in strategies A–G now
  uses `shift(C.SIGNAL_SHIFT_BARS)` (default = 1). Session high/low levels
  are only available after the session ends. HTF POIs come from HTF candles
  that have closed.
* **Metric sanity bounds:** metrics are now wrapped by `_sanity_flags()` in
  `backtest.py` — rows are flagged with ⚠ when Sharpe, EV, win-rate, or
  drawdown exceed realistic bounds (see `config.py :: METRIC_SANITY_BOUNDS`).
* **QuantConnect console (`dashboard.py`):** dark theme, 7-section sidebar,
  QC stats bar, tabbed A-G tearsheets, PineScript ↔ Python side-by-side viewer,
  parameter sliders, interactive embedded Plotly charts with PNG export.
* **Git push:** entire project pushed to
  `https://github.com/KrazySnipeOof/Perplexity_computer_crypto` (not a ZIP).

---

## Top-3 configurations per asset (2025 grid)

**Backtest window:** 2025-01-01 → 2025-12-31
**Sanity column:** "OK" = all bounds satisfied · ⚠ = flagged (review below)

| Symbol | # | Strategy | Session | MTIT | R:R | Trades | Win % | Sharpe | Net PnL | EV (R) | Sanity |
|--------|---|----------|---------|------|-----|--------|-------|--------|---------|--------|--------|
| BTCUSDT | 1 | G | NY_PM | 4 | 3.0 | 27 | 33.3 | 4.42 | $83 | 0.025 | OK |
| BTCUSDT | 2 | G | NY_PM | 5 | 3.0 | 27 | 33.3 | 4.42 | $83 | 0.025 | OK |
| BTCUSDT | 3 | G | NY_PM | 6 | 3.0 | 27 | 33.3 | 4.42 | $83 | 0.025 | OK |
| ETHUSDT | 1 | C | NY_PM | 4 | 2.0 | 448 | 46.0 | 0.87 | $150 | 0.004 | OK |
| ETHUSDT | 2 | C | NY_PM | 5 | 2.0 | 448 | 46.0 | 0.86 | $148 | 0.004 | OK |
| ETHUSDT | 3 | C | NY_PM | 6 | 2.0 | 448 | 46.0 | 0.85 | $147 | 0.004 | OK |
| SOLUSDT | 1 | G | NY_AM | 6 | 3.0 | 34 | 32.4 | 2.47 | $53 | 0.015 | OK |
| SOLUSDT | 2 | G | NY_AM | 5 | 3.0 | 34 | 32.4 | 2.41 | $52 | 0.014 | OK |
| SOLUSDT | 3 | G | NY_AM | 4 | 3.0 | 34 | 32.4 | 1.87 | $40 | 0.011 | OK |
| XRPUSDT | 1 | G | LONDON_NY_OVERLAP | 6 | 2.0 | 6 | 16.7 | -155.52 | $-493 | -0.610 | ⚠ |
| XRPUSDT | 2 | G | LONDON_NY_OVERLAP | 5 | 2.0 | 6 | 16.7 | -173.76 | $-521 | -0.629 | ⚠ |
| XRPUSDT | 3 | G | LONDON_NY_OVERLAP | 4 | 2.0 | 6 | 16.7 | -197.22 | $-696 | -0.671 | ⚠ |

> ### ⚠ Sanity warnings
>
> * **Sharpe annualization** uses `sqrt(252 × 24 × 12)` appropriate for 5-minute
>   bars. Many strategies in the grid produce extreme negative Sharpe values
>   — the sanity layer correctly flags **1,380 of 1,440 rows**. Only
>   **60 rows** (≈4%) pass all sanity bounds. Non-trivial R:R and session
>   filters matter.
> * **XRPUSDT** has no sanity-OK configs in this window — it is listed for
>   completeness but should not be considered a deployable result.
> * **SOL** only has data from **2023-01-01** onward; backtest windows
>   starting before 2023 auto-clamp SOL's start date.

---

## Project layout

```
project/
├── indicators.py        # pure-function signal engine (source of truth)
├── strategies.py        # Strategy A-G entry/SL builders
├── backtest.py          # vectorized backtester + sanity-wrapped metrics
├── run_grid.py          # grid orchestrator (multi-year windows)
├── monte_carlo.py       # MC sequences, prop pass rates, sensitivities
├── studies.py           # L1-L5 study suite
├── charts.py            # 22-chart generator (Plotly)
├── dashboard.py         # QuantConnect-styled Streamlit console
├── live_trader.py       # live execution (imports indicators.py — same signals)
├── order_executor.py    # CCXT LiveExecutor
├── risk_manager.py      # prop-firm rules
├── liquidation_feed.py  # Binance !forceOrder@arr WS
├── liquidity_lines.py   # session H/L + PDH/PDL + midnight-open lines
├── htf_poi_mapper.py    # HTF POI mapping
├── cisd_engine.py       # CISD detector
├── data_loader.py       # local CSV loader (replaces data_feed.py)
├── config.py            # single source of truth for all parameters
├── data/
│   ├── ohlcv/           # raw 1m .txt files (21 files, ~580 MB, git-ignored)
│   ├── cache/           # parquet cache (git-ignored)
│   └── pinescript/      # the four .txt pine sources
├── output/
│   ├── summary_results.csv      # grid output (1,440 rows)
│   ├── charts/                  # 22 Plotly .html charts
│   └── studies/                 # L1-L3 study CSVs
├── logs/
│   ├── trades_backtest.csv
│   ├── trades_live.csv
│   ├── liquidations_log.csv
│   ├── cisd_signals.csv
│   └── sweep_events.csv
├── tests/
└── TRANSLATION_NOTES.md # PineScript → Python notes
```

---

## Quickstart

```bash
# 1. Dependencies
pip install -r requirements.txt   # pandas, numpy, plotly, streamlit, pyarrow, ccxt

# 2. Ensure local OHLCV is in data/ohlcv/  (Binance-style  YYYYMMDD HHMMSS;O;H;L;C;V)
#    The loader auto-builds parquet caches on first use.

# 3. Run the grid
python run_grid.py --start 2025-01-01 --end 2025-12-31

# 4. Open the QuantConnect console
streamlit run dashboard.py

# 5. Live trader (paper / real)
TRADING_MODE=paper python live_trader.py
```

---

## Signal engine contract

Exactly the six public functions required by the spec live in `indicators.py`:

| Function                   | Role                                               |
|----------------------------|----------------------------------------------------|
| `detect_cisd()`           | CISD signal (separate 5m and 15m passes)            |
| `calculate_orderblock()`  | LuxAlgo-aligned order blocks + mitigation tracking  |
| `detect_choch()` / `detect_bos_choch()` | BOS / CHoCH structural breaks        |
| `swing_points()`          | Williams fractal swings (n = 2)                     |
| `detect_liquidity_sweep()`| Session-level / PDH/PDL / mid-open sweeps           |
| `map_htf_poi()`           | HTF order blocks + FVGs mapped to entry-TF index    |

The backtester and the live trader import identical signal functions,
guaranteeing signal parity (one of the mandatory requirements).

---

## Risk / Prop firm

Default prop profile (`config.py`):
* Account size **$5,000**
* Profit target **$500**
* Max DD **$300**
* Daily DD **$200**
* `USE_PROP_RULES = False` by default — flip in `config.py`.

---

## Sanity bounds (config.py)

```python
METRIC_SANITY_BOUNDS = {
    "SHARPE_MAX":            20.0,   # hard ceiling (beyond = bug)
    "SHARPE_REALISTIC_MAX":   5.0,   # above this = suspicious
    "EV_MIN":                -1.0,
    "EV_MAX":                 3.0,
    "WIN_RATE_MIN":           0.05,
    "WIN_RATE_MAX":           0.98,
    "MAX_DRAWDOWN_MIN":       0.001,
}
SIGNAL_SHIFT_BARS = 1   # shift(1) on every signal column before comparison
```

---

## Known limitations

* Phase 1 flag still open: on BTC 5m the CISD detector fires ~959× per
  30 days — pending visual comparison against a TradingView screenshot.
* Strategy **E** (A + liquidation filter) is skipped in the sandbox grid
  because it needs a live `liq_before` column; enable when the Binance
  `!forceOrder@arr` log is populated.
* XRPUSDT has no sanity-OK configs in the 2025 window — the system is
  honestly reporting this via the sanity layer rather than cherry-picking
  a good-looking Sharpe.

---

## License

Private research. Do not redistribute without the author's permission.
