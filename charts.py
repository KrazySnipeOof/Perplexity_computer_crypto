"""
charts.py — All 20+ Plotly charts for the autonomous scalping system.

Every function takes structured inputs (trades DataFrame, summary DataFrame,
sweep_events, etc.) and writes an HTML file under output/charts/.
Return value is the saved Path so downstream code can reference or bundle them.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

import config as C

CHARTS_DIR = C.OUTPUT_DIR / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)


def _save(fig: go.Figure, name: str) -> Path:
    fig.update_layout(template="plotly_dark", margin=dict(l=40, r=20, t=50, b=40))
    p = CHARTS_DIR / f"{name}.html"
    fig.write_html(p, include_plotlyjs="cdn", full_html=True)
    return p


# ---------------------------------------------------------------------------
# 01 — Equity Curve
# ---------------------------------------------------------------------------
def plot_equity_curve(trades: pd.DataFrame, title: str = "Equity Curve") -> Path:
    if trades.empty:
        return _save(go.Figure().add_annotation(text="No trades", showarrow=False), "01_equity_curve")
    t = trades.sort_values("entry_ts").copy()
    t["equity"] = 10_000 + t["net_pnl"].cumsum()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t["entry_ts"], y=t["equity"], mode="lines",
                             line=dict(color="#00e0ff", width=2), name="Equity"))
    fig.add_hline(y=10_000, line_dash="dash", line_color="gray")
    fig.update_layout(title=title, xaxis_title="Time", yaxis_title="Equity ($)")
    return _save(fig, "01_equity_curve")


# ---------------------------------------------------------------------------
# 02 — Drawdown
# ---------------------------------------------------------------------------
def plot_drawdown(trades: pd.DataFrame) -> Path:
    if trades.empty:
        return _save(go.Figure(), "02_drawdown")
    t = trades.sort_values("entry_ts").copy()
    eq = 10_000 + t["net_pnl"].cumsum()
    dd = eq - eq.cummax()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t["entry_ts"], y=dd, mode="lines",
                             fill="tozeroy", line=dict(color="#ff4766"), name="Drawdown ($)"))
    fig.update_layout(title="Drawdown Curve", xaxis_title="Time", yaxis_title="DD ($)")
    return _save(fig, "02_drawdown")


# ---------------------------------------------------------------------------
# 03 — P&L Distribution
# ---------------------------------------------------------------------------
def plot_pnl_distribution(trades: pd.DataFrame) -> Path:
    if trades.empty:
        return _save(go.Figure(), "03_pnl_distribution")
    fig = go.Figure(go.Histogram(x=trades["net_pnl"], nbinsx=60,
                                  marker_color="#44c8f5"))
    fig.add_vline(x=0, line_color="white", line_dash="dash")
    fig.update_layout(title="Per-Trade Net P&L Distribution",
                      xaxis_title="Net P&L ($)", yaxis_title="Count")
    return _save(fig, "03_pnl_distribution")


# ---------------------------------------------------------------------------
# 04 — Win Rate Bars by Strategy
# ---------------------------------------------------------------------------
def plot_winrate_by_strategy(summary: pd.DataFrame) -> Path:
    if summary.empty:
        return _save(go.Figure(), "04_winrate_by_strategy")
    agg = summary.groupby("strategy")["win_rate"].mean().sort_values(ascending=False)
    fig = go.Figure(go.Bar(x=agg.index, y=agg.values,
                            marker_color="#8ee36d", text=[f"{v:.1f}%" for v in agg.values]))
    fig.update_layout(title="Average Win Rate by Strategy",
                      xaxis_title="Strategy", yaxis_title="Win Rate (%)")
    return _save(fig, "04_winrate_by_strategy")


# ---------------------------------------------------------------------------
# 05 — Candlestick + Signals (single representative symbol/day)
# ---------------------------------------------------------------------------
def plot_candlestick_signals(ohlc: pd.DataFrame, trades: pd.DataFrame,
                              title: str = "Signals on OHLC") -> Path:
    if ohlc.empty:
        return _save(go.Figure(), "05_candlestick_signals")
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=ohlc.index, open=ohlc["open"], high=ohlc["high"],
                                  low=ohlc["low"], close=ohlc["close"], name="OHLC"))
    if len(trades):
        long_t = trades[trades["side"]=="long"]
        short_t = trades[trades["side"]=="short"]
        if len(long_t):
            fig.add_trace(go.Scatter(x=long_t["entry_ts"], y=long_t["entry_price"],
                                      mode="markers", marker_symbol="triangle-up",
                                      marker_color="#27f075", marker_size=9, name="Long"))
        if len(short_t):
            fig.add_trace(go.Scatter(x=short_t["entry_ts"], y=short_t["entry_price"],
                                      mode="markers", marker_symbol="triangle-down",
                                      marker_color="#ff4766", marker_size=9, name="Short"))
    fig.update_layout(title=title, xaxis_rangeslider_visible=False)
    return _save(fig, "05_candlestick_signals")


# ---------------------------------------------------------------------------
# 06 — Sharpe Heatmap (strategy × session)
# ---------------------------------------------------------------------------
def plot_sharpe_heatmap(summary: pd.DataFrame) -> Path:
    if summary.empty:
        return _save(go.Figure(), "06_sharpe_heatmap")
    pivot = summary.pivot_table(index="strategy", columns="session",
                                 values="sharpe", aggfunc="mean")
    fig = go.Figure(go.Heatmap(z=pivot.values, x=pivot.columns, y=pivot.index,
                                 colorscale="RdYlGn", zmid=0,
                                 text=np.round(pivot.values, 2), texttemplate="%{text}"))
    fig.update_layout(title="Sharpe Heatmap: Strategy × Session")
    return _save(fig, "06_sharpe_heatmap")


# ---------------------------------------------------------------------------
# 07 — Session Comparison
# ---------------------------------------------------------------------------
def plot_session_comparison(summary: pd.DataFrame) -> Path:
    if summary.empty:
        return _save(go.Figure(), "07_session_comparison")
    agg = summary.groupby("session").agg(
        sharpe=("sharpe","mean"),
        win_rate=("win_rate","mean"),
        net_profit=("net_profit","mean"),
    ).reset_index()
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Sharpe","Win Rate %","Avg Net Profit"))
    fig.add_trace(go.Bar(x=agg["session"], y=agg["sharpe"], marker_color="#44c8f5"), 1, 1)
    fig.add_trace(go.Bar(x=agg["session"], y=agg["win_rate"], marker_color="#8ee36d"), 1, 2)
    fig.add_trace(go.Bar(x=agg["session"], y=agg["net_profit"], marker_color="#ffb266"), 1, 3)
    fig.update_layout(title="Session Performance Comparison", showlegend=False)
    return _save(fig, "07_session_comparison")


# ---------------------------------------------------------------------------
# 08 — Prop Compliance (Equity vs DD limits)
# ---------------------------------------------------------------------------
def plot_prop_compliance(trades: pd.DataFrame) -> Path:
    if trades.empty:
        return _save(go.Figure(), "08_prop_compliance")
    t = trades.sort_values("entry_ts").copy()
    eq = C.PROP_ACCOUNT_SIZE + t["net_pnl"].cumsum()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t["entry_ts"], y=eq, mode="lines",
                             line=dict(color="#00e0ff", width=2), name="Equity"))
    fig.add_hline(y=C.PROP_ACCOUNT_SIZE + C.PROP_PROFIT_TARGET, line_color="#27f075",
                  line_dash="dash", annotation_text="Profit Target")
    fig.add_hline(y=C.PROP_ACCOUNT_SIZE - C.PROP_MAX_DRAWDOWN, line_color="#ff4766",
                  line_dash="dash", annotation_text="Max DD Kill")
    fig.add_hline(y=C.PROP_ACCOUNT_SIZE, line_color="gray", line_dash="dot")
    fig.update_layout(title="Prop Firm Compliance — Equity vs Limits",
                      xaxis_title="Time", yaxis_title="Equity ($)")
    return _save(fig, "08_prop_compliance")


# ---------------------------------------------------------------------------
# 09 — Monthly Returns Heatmap
# ---------------------------------------------------------------------------
def plot_monthly_returns_heatmap(trades: pd.DataFrame) -> Path:
    if trades.empty:
        return _save(go.Figure(), "09_monthly_returns_heatmap")
    t = trades.copy()
    t["entry_ts"] = pd.to_datetime(t["entry_ts"])
    t["year"] = t["entry_ts"].dt.year
    t["month"] = t["entry_ts"].dt.month
    pivot = t.pivot_table(index="year", columns="month", values="net_pnl", aggfunc="sum").fillna(0)
    fig = go.Figure(go.Heatmap(z=pivot.values, x=[f"M{m}" for m in pivot.columns],
                                 y=pivot.index, colorscale="RdYlGn", zmid=0,
                                 text=np.round(pivot.values, 0), texttemplate="%{text}"))
    fig.update_layout(title="Monthly Net P&L Heatmap")
    return _save(fig, "09_monthly_returns_heatmap")


# ---------------------------------------------------------------------------
# 10 — Monte Carlo Fan Chart
# ---------------------------------------------------------------------------
def plot_mc_fan(mc_result: dict, title: str = "Monte Carlo Equity Fan") -> Path:
    if not mc_result or mc_result.get("percentiles") is None:
        return _save(go.Figure(), "10_mc_fan")
    pct = mc_result["percentiles"]
    labels = mc_result.get("percentile_labels", C.MC_PERCENTILES)
    x = np.arange(pct.shape[1])
    fig = go.Figure()
    colors = ["#ff4766","#ffb266","#ffee66","#8ee36d","#00e0ff"]
    for i, lab in enumerate(labels):
        fig.add_trace(go.Scatter(x=x, y=pct[i], mode="lines",
                                  line=dict(width=1.5, color=colors[i % len(colors)]),
                                  name=f"P{lab}"))
    fig.update_layout(title=title, xaxis_title="Trade #", yaxis_title="Cumulative P&L ($)")
    return _save(fig, "10_mc_fan")


# ---------------------------------------------------------------------------
# 11 — Prop Pass Rate Bar
# ---------------------------------------------------------------------------
def plot_prop_pass_rate(pass_rates: dict[str, float]) -> Path:
    if not pass_rates:
        return _save(go.Figure(), "11_prop_pass_rate")
    df = pd.DataFrame(list(pass_rates.items()), columns=["config","pass_rate_pct"])
    df = df.sort_values("pass_rate_pct", ascending=False)
    fig = go.Figure(go.Bar(x=df["config"], y=df["pass_rate_pct"],
                            marker_color=np.where(df["pass_rate_pct"]>=60, "#27f075",
                                                   np.where(df["pass_rate_pct"]>=30, "#ffb266", "#ff4766")),
                            text=[f"{v:.1f}%" for v in df["pass_rate_pct"]]))
    fig.update_layout(title="Prop Pass Rate by Configuration",
                      xaxis_title="Config", yaxis_title="Pass Rate (%)")
    return _save(fig, "11_prop_pass_rate")


# ---------------------------------------------------------------------------
# 12 — Cost Sensitivity
# ---------------------------------------------------------------------------
def plot_cost_sensitivity(cost_df: pd.DataFrame) -> Path:
    if cost_df.empty:
        return _save(go.Figure(), "12_cost_sensitivity")
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Sharpe","Net Profit"))
    fig.add_trace(go.Bar(x=cost_df["scenario"], y=cost_df["sharpe"], marker_color="#44c8f5"), 1, 1)
    fig.add_trace(go.Bar(x=cost_df["scenario"], y=cost_df["net_profit"], marker_color="#ffb266"), 1, 2)
    fig.update_layout(title="Cost Sensitivity Scenarios", showlegend=False)
    return _save(fig, "12_cost_sensitivity")


# ---------------------------------------------------------------------------
# 13 — MTIT Comparison
# ---------------------------------------------------------------------------
def plot_mtit_comparison(mtit_df: pd.DataFrame) -> Path:
    if mtit_df.empty:
        return _save(go.Figure(), "13_mtit_comparison")
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Sharpe","Win Rate %","MTIT Exit %"))
    fig.add_trace(go.Bar(x=mtit_df["mtit_hours"], y=mtit_df["sharpe"],
                          marker_color="#44c8f5"), 1, 1)
    fig.add_trace(go.Bar(x=mtit_df["mtit_hours"], y=mtit_df["win_rate"],
                          marker_color="#8ee36d"), 1, 2)
    fig.add_trace(go.Bar(x=mtit_df["mtit_hours"], y=mtit_df["mtit_exit_pct"],
                          marker_color="#ffb266"), 1, 3)
    fig.update_layout(title="MTIT Variant Comparison (4h vs 5h vs 6h)", showlegend=False)
    return _save(fig, "13_mtit_comparison")


# ---------------------------------------------------------------------------
# 14 — MTIT Exit Pie
# ---------------------------------------------------------------------------
def plot_mtit_exit_pie(trades: pd.DataFrame) -> Path:
    if trades.empty:
        return _save(go.Figure(), "14_mtit_exit_pie")
    exits = trades["exit_tag"].value_counts()
    fig = go.Figure(go.Pie(labels=exits.index, values=exits.values, hole=0.35))
    fig.update_layout(title="Trade Exit Tag Distribution")
    return _save(fig, "14_mtit_exit_pie")


# ---------------------------------------------------------------------------
# 15 — Liquidation Timeline
# ---------------------------------------------------------------------------
def plot_liq_timeline(liq_log: pd.DataFrame) -> Path:
    if liq_log.empty:
        return _save(go.Figure().add_annotation(text="No liquidation data", showarrow=False),
                     "15_liq_timeline")
    df = liq_log.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    longs = df[df["side"].str.upper()=="BUY"] if "side" in df.columns else pd.DataFrame()
    shorts = df[df["side"].str.upper()=="SELL"] if "side" in df.columns else pd.DataFrame()
    fig = go.Figure()
    if len(longs):
        fig.add_trace(go.Scatter(x=longs["timestamp"], y=longs["notional_usd"],
                                  mode="markers", marker_color="#ff4766",
                                  name="Long Liquidations"))
    if len(shorts):
        fig.add_trace(go.Scatter(x=shorts["timestamp"], y=shorts["notional_usd"],
                                  mode="markers", marker_color="#27f075",
                                  name="Short Liquidations"))
    fig.update_layout(title="Liquidation Event Timeline",
                      xaxis_title="Time", yaxis_title="Notional ($)",
                      yaxis_type="log")
    return _save(fig, "15_liq_timeline")


# ---------------------------------------------------------------------------
# 16 — Liq Correlation Bar (win rate with/without liq alignment)
# ---------------------------------------------------------------------------
def plot_liq_correlation(trades: pd.DataFrame) -> Path:
    if trades.empty or "liq_before_at_entry" not in trades.columns:
        # synthesize from sweep proxy if liq column missing
        return _save(go.Figure().add_annotation(
            text="No liq data (sandbox geo-blocked). Run live_trader to populate.",
            showarrow=False), "16_liq_correlation")
    g = trades.groupby(trades["liq_before_at_entry"].astype(bool))["net_pnl"].agg(
        ["count", lambda x: (x>0).mean()*100]).reset_index()
    g.columns = ["liq_present","count","win_rate"]
    fig = go.Figure(go.Bar(x=g["liq_present"].astype(str), y=g["win_rate"],
                            marker_color=["#8ee36d","#44c8f5"]))
    fig.update_layout(title="Win Rate: Liquidation Present vs Absent",
                      yaxis_title="Win Rate (%)")
    return _save(fig, "16_liq_correlation")


# ---------------------------------------------------------------------------
# 17 — Liq Filter ON vs OFF
# ---------------------------------------------------------------------------
def plot_liq_filter_onoff(filter_df: pd.DataFrame) -> Path:
    if filter_df.empty:
        return _save(go.Figure(), "17_liq_filter_onoff")
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Sharpe","Win Rate","Net Profit"))
    fig.add_trace(go.Bar(x=filter_df["filter"], y=filter_df["sharpe"], marker_color="#44c8f5"), 1, 1)
    fig.add_trace(go.Bar(x=filter_df["filter"], y=filter_df["win_rate"], marker_color="#8ee36d"), 1, 2)
    fig.add_trace(go.Bar(x=filter_df["filter"], y=filter_df["net_profit"], marker_color="#ffb266"), 1, 3)
    fig.update_layout(title="Filter Sensitivity (Liq/Sweep/CISD ON vs OFF)", showlegend=False)
    return _save(fig, "17_liq_filter_onoff")


# ---------------------------------------------------------------------------
# 18 — Live vs Backtest Divergence (equity)
# ---------------------------------------------------------------------------
def plot_live_vs_backtest(backtest_trades: pd.DataFrame, live_trades: pd.DataFrame) -> Path:
    fig = go.Figure()
    if len(backtest_trades):
        bt = backtest_trades.sort_values("entry_ts").copy()
        bt["eq"] = 10_000 + bt["net_pnl"].cumsum()
        fig.add_trace(go.Scatter(x=bt["entry_ts"], y=bt["eq"], mode="lines",
                                  line=dict(color="#44c8f5", width=2),
                                  name="Backtest"))
    if live_trades is not None and len(live_trades):
        lv = live_trades.sort_values("entry_ts").copy()
        lv["eq"] = 10_000 + lv["net_pnl"].cumsum()
        fig.add_trace(go.Scatter(x=lv["entry_ts"], y=lv["eq"], mode="lines",
                                  line=dict(color="#ff8c66", width=2, dash="dash"),
                                  name="Live (paper)"))
    fig.update_layout(title="Live Paper vs Backtest Divergence",
                      xaxis_title="Time", yaxis_title="Equity ($)")
    return _save(fig, "18_live_vs_backtest")


# ---------------------------------------------------------------------------
# 19 — Sweep Edge (win rate post-sweep by session)
# ---------------------------------------------------------------------------
def plot_sweep_edge(trades: pd.DataFrame) -> Path:
    if trades.empty:
        return _save(go.Figure(), "19_sweep_edge")
    t = trades.copy()
    t["sweep_ctx"] = np.where(t["sweep_recent_5b_at_entry"]==1, "Post-Sweep", "No-Sweep")
    g = t.groupby(["session","sweep_ctx"]).agg(
        wr=("net_pnl", lambda x: (x>0).mean()*100),
        n=("net_pnl","count")).reset_index()
    fig = px.bar(g, x="session", y="wr", color="sweep_ctx", barmode="group",
                  color_discrete_map={"Post-Sweep":"#27f075","No-Sweep":"#ff8c66"})
    fig.update_layout(title="Win Rate: Post-Sweep vs No-Sweep by Session",
                      yaxis_title="Win Rate (%)")
    return _save(fig, "19_sweep_edge")


# ---------------------------------------------------------------------------
# 20 — Sweep False Rate Heatmap (session × hour)
# ---------------------------------------------------------------------------
def plot_sweep_false_rate(sweep_events: pd.DataFrame) -> Path:
    if sweep_events.empty or "bars_to_close_back" not in sweep_events.columns:
        return _save(go.Figure().add_annotation(text="No sweep events", showarrow=False),
                     "20_sweep_false_rate")
    s = sweep_events.copy()
    s["ts"] = pd.to_datetime(s["timestamp"])
    s["hour"] = s["ts"].dt.hour
    s["false"] = s["bars_to_close_back"].isna()
    pivot = s.pivot_table(index="session_of_origin", columns="hour",
                           values="false", aggfunc="mean").fillna(0) * 100
    fig = go.Figure(go.Heatmap(z=pivot.values, x=pivot.columns, y=pivot.index,
                                 colorscale="Reds",
                                 text=np.round(pivot.values, 0), texttemplate="%{text}"))
    fig.update_layout(title="Sweep False-Rate Heatmap (Session × Hour, %)")
    return _save(fig, "20_sweep_false_rate")


# ---------------------------------------------------------------------------
# 21 — CISD Edge (5m vs 15m vs Both)
# ---------------------------------------------------------------------------
def plot_cisd_edge(trades: pd.DataFrame) -> Path:
    if trades.empty:
        return _save(go.Figure(), "21_cisd_edge")
    t = trades.copy()
    cond = np.select(
        [(t["cisd_5m_at_entry"]!=0) & (t["cisd_15m_at_entry"]!=0),
         (t["cisd_5m_at_entry"]!=0),
         (t["cisd_15m_at_entry"]!=0)],
        ["both", "5m_only", "15m_only"],
        default="none",
    )
    t["cisd_ctx"] = cond
    g = t.groupby("cisd_ctx").agg(
        wr=("net_pnl", lambda x: (x>0).mean()*100),
        n=("net_pnl","count"),
        avg_r=("r_multiple","mean"),
    ).reset_index()
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Win Rate %","Avg R"))
    fig.add_trace(go.Bar(x=g["cisd_ctx"], y=g["wr"], marker_color="#44c8f5",
                          text=g["n"].astype(str)), 1, 1)
    fig.add_trace(go.Bar(x=g["cisd_ctx"], y=g["avg_r"], marker_color="#8ee36d"), 1, 2)
    fig.update_layout(title="CISD Signal Edge: 5m / 15m / Both / None", showlegend=False)
    return _save(fig, "21_cisd_edge")


# ---------------------------------------------------------------------------
# 22 — Confluence Scatter (CISD+Sweep+HTF POI)
# ---------------------------------------------------------------------------
def plot_confluence_scatter(trades: pd.DataFrame) -> Path:
    if trades.empty:
        return _save(go.Figure(), "22_confluence_scatter")
    t = trades.copy()
    t["confluence"] = (t["cisd_5m_at_entry"].abs() +
                        t["sweep_recent_5b_at_entry"] +
                        t["htf_poi_swept_at_entry"])
    fig = px.scatter(t, x="confluence", y="net_pnl",
                      color="side", color_discrete_map={"long":"#27f075","short":"#ff4766"},
                      trendline="ols" if len(t) > 50 else None,
                      title="Confluence Score vs Per-Trade P&L")
    fig.update_layout(xaxis_title="Confluence (0–3)", yaxis_title="Net P&L ($)")
    return _save(fig, "22_confluence_scatter")


# ---------------------------------------------------------------------------
# MASTER GENERATOR
# ---------------------------------------------------------------------------
def generate_all(trades: pd.DataFrame, summary: pd.DataFrame,
                 ohlc: pd.DataFrame | None = None,
                 sweep_events: pd.DataFrame | None = None,
                 liq_log: pd.DataFrame | None = None,
                 live_trades: pd.DataFrame | None = None,
                 mc_result: dict | None = None,
                 cost_df: pd.DataFrame | None = None,
                 mtit_df: pd.DataFrame | None = None,
                 filter_df: pd.DataFrame | None = None,
                 prop_rates: dict | None = None) -> list[Path]:
    paths = []
    paths.append(plot_equity_curve(trades))
    paths.append(plot_drawdown(trades))
    paths.append(plot_pnl_distribution(trades))
    paths.append(plot_winrate_by_strategy(summary))
    if ohlc is not None:
        paths.append(plot_candlestick_signals(ohlc.tail(500), trades.tail(50)))
    paths.append(plot_sharpe_heatmap(summary))
    paths.append(plot_session_comparison(summary))
    paths.append(plot_prop_compliance(trades))
    paths.append(plot_monthly_returns_heatmap(trades))
    if mc_result is not None:
        paths.append(plot_mc_fan(mc_result))
    if prop_rates is not None:
        paths.append(plot_prop_pass_rate(prop_rates))
    if cost_df is not None:
        paths.append(plot_cost_sensitivity(cost_df))
    if mtit_df is not None:
        paths.append(plot_mtit_comparison(mtit_df))
    paths.append(plot_mtit_exit_pie(trades))
    paths.append(plot_liq_timeline(liq_log if liq_log is not None else pd.DataFrame()))
    paths.append(plot_liq_correlation(trades))
    if filter_df is not None:
        paths.append(plot_liq_filter_onoff(filter_df))
    paths.append(plot_live_vs_backtest(trades, live_trades))
    paths.append(plot_sweep_edge(trades))
    paths.append(plot_sweep_false_rate(sweep_events if sweep_events is not None else pd.DataFrame()))
    paths.append(plot_cisd_edge(trades))
    paths.append(plot_confluence_scatter(trades))
    return paths
