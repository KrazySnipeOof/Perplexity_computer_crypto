"""
run_grid.py — Full backtest grid orchestrator.

Pipeline:
  1. Load OHLCV for BTC+ETH (Coinbase public, ~6 weeks, all TFs)
  2. Build feature matrix once per symbol
  3. For each (Strategy A-G × Session × MTIT × R:R × cost × mode):
        run backtest, compute metrics, append row to summary_results
  4. Aggregate best-config trades → run Monte Carlo
  5. Run L1-L5 studies
  6. Generate all 20+ charts
  7. Write summary_results.csv + studies/*.csv + logs/*
"""
from __future__ import annotations
import sys, traceback, time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import config as C
from data_loader import load_all_timeframes
from strategies import build_features, STRATEGIES
from backtest import run_backtest, compute_metrics, TradeConfig
from studies import (L1_session_sweep_as_trigger, L2_htf_poi_sweep_as_confirmation,
                     L3_sweep_cisd_confluence, L4_sweep_failure_rate, L5_level_type_strength)
from monte_carlo import (mc_trade_sequence, mc_prop_pass_rate, mc_cost_sensitivity,
                          mc_mtit_sensitivity, mc_filter_sensitivity)
import charts


# Phase 4 REDO: 4 symbols flat format, backtest windows from config
SYMBOLS = list(C.SYMBOLS)  # ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"]
SESSIONS = ["NY_AM", "NY_OPEN_SPIKE", "LONDON_NY_OVERLAP", "NY_PM", "FULL_24H"]
MTITS = [4, 5, 6]
RRS = [0.5, 1.0, 2.0, 3.0]
STRATS = ["A", "B", "C", "D", "F", "G"]   # E requires liq_before column; skip
COSTS = {"base": 1.0}  # expand in post-run MC

# Default window (most recent year, fast for grid); CLI --window flag to override
DEFAULT_WINDOW = ("2025-01-01", "2025-12-31")

# SOL only has 2023+ data on Drive—auto-skip SOL for pre-2023 windows
SOL_MIN_DATE = "2023-01-01"


def _strategy_signals(strat: str, feats: pd.DataFrame) -> pd.DataFrame:
    fn = STRATEGIES[strat]
    try:
        return fn(feats)
    except TypeError:
        return fn(feats, False)  # strategy_F signature


def load_data_all(start: str | None = None, end: str | None = None) -> dict:
    out = {}
    start = start or DEFAULT_WINDOW[0]
    end   = end   or DEFAULT_WINDOW[1]
    for sym in SYMBOLS:
        eff_start = start
        if sym == "SOLUSDT" and start < SOL_MIN_DATE:
            eff_start = SOL_MIN_DATE
            print(f"[data] {sym}: clamping start from {start} to {SOL_MIN_DATE} (data availability)")
        print(f"[data] loading {sym} [{eff_start} → {end}] ...")
        d = load_all_timeframes(sym, start=eff_start, end=end)
        print(f"[data] {sym}: 5m={len(d['5m'])} 15m={len(d['15m'])} 1h={len(d['1h'])} "
              f"4h={len(d['4h'])} 1d={len(d['1d'])}")
        out[sym] = d
    return out


def build_all_features(dat: dict) -> dict:
    feats = {}
    for sym, d in dat.items():
        print(f"[feat] building features for {sym} ...")
        feats[sym] = build_features(d["5m"], d["15m"], d["1h"], d["4h"], d["1d"], symbol=sym)
    return feats


def run_one(strat: str, sym: str, sess: str, mtit: int, rr: float,
            feats: pd.DataFrame, signals: pd.DataFrame,
            cost_mult: float, mode: str) -> tuple[pd.DataFrame, dict]:
    cfg = TradeConfig(strategy=strat, symbol=sym, session=sess,
                       mtit_hours=mtit, rr=rr, cost_multiplier=cost_mult, mode=mode)
    t = run_backtest(feats, signals, cfg, seed=42)
    m = compute_metrics(t, cfg=cfg)
    return t, m


def main(max_rows: int | None = None, start: str | None = None, end: str | None = None):
    t0 = time.time()
    dat = load_data_all(start=start, end=end)
    feats_by_sym = build_all_features(dat)

    # Pre-compute signals per (symbol, strategy) — cheap reuse across sess/mtit/rr
    signals_by_sym_strat = {}
    for sym, feats in feats_by_sym.items():
        for strat in STRATS:
            signals_by_sym_strat[(sym, strat)] = _strategy_signals(strat, feats)
            n_sigs = int((signals_by_sym_strat[(sym, strat)]["entry"] != 0).sum())
            print(f"[sig] {sym} strat {strat}: {n_sigs} raw signals")

    rows = []
    all_trades = []
    count = 0
    for sym in SYMBOLS:
        feats = feats_by_sym[sym]
        for strat in STRATS:
            signals = signals_by_sym_strat[(sym, strat)]
            if (signals["entry"] != 0).sum() == 0:
                continue
            for sess in SESSIONS:
                for mtit in MTITS:
                    for rr in RRS:
                        try:
                            t, m = run_one(strat, sym, sess, mtit, rr,
                                            feats, signals, 1.0, "live_real")
                        except Exception as e:
                            print(f"[err] {sym}/{strat}/{sess}/M{mtit}/RR{rr}: {e}")
                            continue
                        row = {
                            "strategy": strat, "symbol": sym, "session": sess,
                            "mtit_hours": mtit, "rr": rr, "mode": "live_real",
                            "cost_scenario": "base",
                            **m,
                        }
                        rows.append(row)
                        if not t.empty:
                            t2 = t.copy()
                            t2["strategy"] = strat
                            t2["symbol"] = sym
                            all_trades.append(t2)
                        count += 1
                        if count % 20 == 0:
                            print(f"[grid] {count} configs done, "
                                  f"last={sym}/{strat}/{sess}/M{mtit}/RR{rr} "
                                  f"trades={m.get('total_trades',0)} "
                                  f"sharpe={m.get('sharpe',0):.2f}")
                        if max_rows and count >= max_rows:
                            break
                    if max_rows and count >= max_rows: break
                if max_rows and count >= max_rows: break
            if max_rows and count >= max_rows: break
        if max_rows and count >= max_rows: break

    summary = pd.DataFrame(rows)
    summary.to_csv(C.SUMMARY_RESULTS, index=False)
    print(f"[summary] wrote {len(summary)} rows to {C.SUMMARY_RESULTS}")

    all_trades_df = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    all_trades_df.to_csv(C.LOGS_DIR / "trades_backtest.csv", index=False)
    print(f"[trades] wrote {len(all_trades_df)} trades")

    # ------- Studies -------
    studies_dir = C.OUTPUT_DIR / "studies"
    studies_dir.mkdir(exist_ok=True)
    if not all_trades_df.empty:
        try: L1_session_sweep_as_trigger(all_trades_df).to_csv(studies_dir/"L1_session_sweep.csv", index=False)
        except Exception as e: print("L1 err", e)
        try: L2_htf_poi_sweep_as_confirmation(all_trades_df).to_csv(studies_dir/"L2_htf_poi.csv", index=False)
        except Exception as e: print("L2 err", e)
        try: L3_sweep_cisd_confluence(all_trades_df).to_csv(studies_dir/"L3_confluence.csv", index=False)
        except Exception as e: print("L3 err", e)

    # ------- Monte Carlo on best config -------
    mc_result = None
    best_trades = pd.DataFrame()
    prop_rates = {}
    if not summary.empty:
        best = summary.sort_values("sharpe", ascending=False).iloc[0]
        print(f"[best] {best['strategy']}/{best['symbol']}/{best['session']}/"
              f"M{best['mtit_hours']}/RR{best['rr']} Sharpe={best['sharpe']:.2f}")
        sel = all_trades_df[
            (all_trades_df["strategy"]==best["strategy"]) &
            (all_trades_df["symbol"]==best["symbol"]) &
            (all_trades_df["session"]==best["session"]) &
            (all_trades_df["mtit_hours"]==best["mtit_hours"]) &
            (all_trades_df["rr"]==best["rr"])
        ]
        best_trades = sel
        try:
            mc_result = mc_trade_sequence(sel, n=200)  # sandbox: reduce from 1000 to 200
            prop_rates[f"{best['strategy']}/{best['session']}"] = mc_prop_pass_rate(sel, n=200)
        except Exception as e:
            print("MC err", e)

    # ------- Cost / MTIT / Filter sensitivity -------
    cost_df = pd.DataFrame()
    mtit_df = pd.DataFrame()
    filter_df = pd.DataFrame()
    if not best_trades.empty:
        # MTIT sensitivity from summary
        best_sub = summary[
            (summary["strategy"]==best["strategy"]) &
            (summary["symbol"]==best["symbol"]) &
            (summary["session"]==best["session"]) &
            (summary["rr"]==best["rr"])]
        mtit_df = best_sub.rename(columns={"total_trades":"total_trades"})[
            ["mtit_hours","sharpe","win_rate","mtit_exit_pct","net_profit","total_trades"]]
        # Cost scenarios — re-run best config with cost_multiplier variations
        strat, sym, sess, mtit, rr = best["strategy"], best["symbol"], best["session"], \
                                      int(best["mtit_hours"]), float(best["rr"])
        scen_trades = {}
        for scen, mult in C.COST_SCENARIOS.items():
            t, _ = run_one(strat, sym, sess, mtit, rr,
                            feats_by_sym[sym], signals_by_sym_strat[(sym, strat)],
                            mult, "live_real")
            scen_trades[scen] = t
        cost_df = mc_cost_sensitivity(scen_trades)

        # Filter ON/OFF — Strategy F with/without CISD
        filt = {}
        for label, use_cisd in [("F_sweep_only", False), ("F_sweep+CISD", True)]:
            from strategies import strategy_F
            sigs = strategy_F(feats_by_sym[sym], use_cisd_filter=use_cisd)
            cfg = TradeConfig(strategy="F", symbol=sym, session=sess,
                               mtit_hours=mtit, rr=rr, use_cisd_filter=use_cisd)
            t = run_backtest(feats_by_sym[sym], sigs, cfg, seed=42)
            filt[label] = t
        filter_df = mc_filter_sensitivity(filt)

    # ------- Charts -------
    print("[charts] generating all plots ...")
    btc_ohlc = dat[SYMBOLS[0]]["5m"]
    try:
        paths = charts.generate_all(
            trades=best_trades if not best_trades.empty else all_trades_df,
            summary=summary,
            ohlc=btc_ohlc,
            sweep_events=pd.DataFrame(),    # populated live; sandbox has none
            liq_log=pd.DataFrame(),
            live_trades=None,
            mc_result=mc_result,
            cost_df=cost_df,
            mtit_df=mtit_df,
            filter_df=filter_df,
            prop_rates=prop_rates,
        )
        for p in paths: print(f"   [ok] {p.name}")
    except Exception as e:
        print("[charts] err", e); traceback.print_exc()

    print(f"[done] total time: {time.time()-t0:.1f}s")
    return summary, all_trades_df


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--start", type=str, default=None, help="YYYY-MM-DD")
    ap.add_argument("--end", type=str, default=None, help="YYYY-MM-DD")
    args = ap.parse_args()
    main(max_rows=args.max_rows, start=args.start, end=args.end)
