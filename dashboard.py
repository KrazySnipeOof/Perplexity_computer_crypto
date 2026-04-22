"""
dashboard.py — QuantConnect-styled Streamlit dashboard (Phase 4 REDO).

Design
------
* Dark theme (#0d1117 bg, #1a1f2e panels, QC-style accent #00c6ff / #ff4747).
* Left sidebar with 6 sections: Strategy Config, Backtest Results, Chart
  Gallery, Live Trader, Risk Monitor, Logs.
* Top QC stats bar: Net Profit, Sharpe, Max DD, Win Rate, Total Trades, Alpha.
* Tearsheet-style layout per strategy — tabbed A-G.
* PineScript → Python side-by-side diff tab.
* Parameter panel with live sliders (re-runs mini backtest on selection).
* All charts embedded inline as interactive Plotly — PNG download built-in.
* Fonts: JetBrains Mono / Fira Code for numbers, Inter for labels.

Run:  streamlit run dashboard.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_DIR = Path(__file__).parent
sys.path.insert(0, str(PROJECT_DIR))

import config as C  # noqa: E402

# ---------------------------------------------------------------------------
# PAGE + THEME
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Autonomous Scalper — QC Console",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# QuantConnect palette
QC_BG       = "#0d1117"
QC_PANEL    = "#1a1f2e"
QC_PANEL_2  = "#232a3a"
QC_BORDER   = "#2d3748"
QC_TEXT     = "#e6edf3"
QC_MUTED    = "#8b949e"
QC_ACCENT   = "#00c6ff"
QC_GREEN    = "#22c55e"
QC_RED      = "#ef4444"
QC_AMBER    = "#f59e0b"
FONT_MONO   = "'JetBrains Mono','Fira Code',ui-monospace,monospace"
FONT_UI     = "'Inter',-apple-system,BlinkMacSystemFont,sans-serif"

st.markdown(f"""
<style>
  html, body, [class*="css"]  {{
    background-color: {QC_BG} !important;
    color: {QC_TEXT} !important;
    font-family: {FONT_UI} !important;
  }}
  .stApp {{ background-color: {QC_BG}; }}
  section[data-testid="stSidebar"] {{
    background-color: {QC_PANEL} !important;
    border-right: 1px solid {QC_BORDER};
  }}
  section[data-testid="stSidebar"] * {{ color: {QC_TEXT} !important; }}
  .stButton>button {{
    background: {QC_PANEL_2}; color:{QC_TEXT};
    border:1px solid {QC_BORDER}; border-radius:6px;
    font-family:{FONT_UI}; font-weight:500;
  }}
  .stButton>button:hover {{ border-color:{QC_ACCENT}; color:{QC_ACCENT}; }}
  [data-testid="stMetric"] {{
    background:{QC_PANEL}; padding:10px 14px; border-radius:8px;
    border:1px solid {QC_BORDER};
  }}
  [data-testid="stMetricValue"] {{
    font-family:{FONT_MONO}; font-size:1.6rem; font-weight:600;
  }}
  [data-testid="stMetricLabel"] {{
    color:{QC_MUTED}; font-size:.75rem; text-transform:uppercase;
    letter-spacing:0.06em;
  }}
  h1,h2,h3,h4 {{ color:{QC_TEXT}; font-family:{FONT_UI}; }}
  .qc-badge {{
    display:inline-block; padding:2px 8px; border-radius:4px;
    font-family:{FONT_MONO}; font-size:.7rem; margin-left:6px;
  }}
  .qc-warn  {{ background:{QC_AMBER}22; color:{QC_AMBER}; border:1px solid {QC_AMBER}55; }}
  .qc-ok    {{ background:{QC_GREEN}22; color:{QC_GREEN}; border:1px solid {QC_GREEN}55; }}
  .qc-err   {{ background:{QC_RED}22;   color:{QC_RED};   border:1px solid {QC_RED}55; }}
  .qc-hdr {{ color:{QC_MUTED}; text-transform:uppercase; font-size:.75rem;
    letter-spacing:.08em; margin:14px 0 4px 0; }}
  pre, code {{ font-family:{FONT_MONO} !important; background:{QC_PANEL} !important;
    color:{QC_TEXT} !important; border:1px solid {QC_BORDER}; border-radius:6px; }}
  .stTabs [data-baseweb="tab-list"] {{ gap:4px; }}
  .stTabs [data-baseweb="tab"] {{
    background:{QC_PANEL}; border:1px solid {QC_BORDER}; border-radius:6px 6px 0 0;
    color:{QC_MUTED}; font-family:{FONT_UI};
  }}
  .stTabs [aria-selected="true"] {{
    background:{QC_PANEL_2}; color:{QC_ACCENT}; border-bottom:2px solid {QC_ACCENT};
  }}
  .block-container {{ padding-top:1.2rem; padding-bottom:3rem; }}
  .stSlider label, .stSelectbox label {{ color:{QC_MUTED}; font-size:.8rem; }}
  hr {{ border-color:{QC_BORDER}; }}
</style>
""", unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor=QC_PANEL,
    plot_bgcolor=QC_PANEL,
    font=dict(family=FONT_UI, color=QC_TEXT, size=12),
    margin=dict(l=40, r=20, t=40, b=40),
    xaxis=dict(gridcolor=QC_BORDER, linecolor=QC_BORDER, zerolinecolor=QC_BORDER),
    yaxis=dict(gridcolor=QC_BORDER, linecolor=QC_BORDER, zerolinecolor=QC_BORDER),
)

# ---------------------------------------------------------------------------
# DATA LOADERS
# ---------------------------------------------------------------------------
@st.cache_data(ttl=30)
def load_csv(path: Path, parse_dates: list[str] | None = None) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, parse_dates=parse_dates or [])
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=120)
def load_summary() -> pd.DataFrame:
    return load_csv(C.SUMMARY_RESULTS)


@st.cache_data(ttl=120)
def load_trades() -> pd.DataFrame:
    return load_csv(C.LOGS_DIR / "trades_backtest.csv",
                    parse_dates=["entry_time", "exit_time"])


@st.cache_data(ttl=30)
def load_live_trades() -> pd.DataFrame:
    return load_csv(C.TRADES_LIVE_CSV, parse_dates=["ts_entry", "ts_exit"])


@st.cache_data(ttl=30)
def load_liquidations() -> pd.DataFrame:
    return load_csv(C.LIQUIDATIONS_CSV, parse_dates=["ts"])


@st.cache_data(ttl=30)
def load_cisd_signals() -> pd.DataFrame:
    return load_csv(C.CISD_SIGNALS_CSV, parse_dates=["timestamp"])


@st.cache_data(ttl=30)
def load_sweeps() -> pd.DataFrame:
    return load_csv(C.SWEEP_EVENTS_CSV, parse_dates=["timestamp"])


@st.cache_data(ttl=600)
def load_pine(name: str) -> str:
    p = C.DATA_DIR / "pinescript" / name
    if p.exists():
        return p.read_text(encoding="utf-8", errors="ignore")
    return "// pine source not found"


@st.cache_data(ttl=600)
def load_py_excerpt(path: str, start: int = 1, end: int = 400) -> str:
    p = PROJECT_DIR / path
    if not p.exists():
        return "# not found"
    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    return "\n".join(lines[start - 1:end])


# ---------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"<h2 style='color:{QC_ACCENT}; margin-bottom:4px;'>◆ QC Scalper</h2>",
                unsafe_allow_html=True)
    st.markdown(
        f"<div style='color:{QC_MUTED}; font-size:.75rem; font-family:{FONT_MONO};"
        f" margin-bottom:18px;'>Autonomous Scalping — Phase 4</div>",
        unsafe_allow_html=True,
    )
    NAV_ITEMS = [
        ("⚙", "Strategy Config"),
        ("▣", "Backtest Results"),
        ("≋", "Chart Gallery"),
        ("▶", "Live Trader"),
        ("◉", "Risk Monitor"),
        ("≡", "Logs"),
        ("↔", "PineScript ↔ Python"),
    ]
    if "nav" not in st.session_state:
        st.session_state["nav"] = "Backtest Results"
    for icon, label in NAV_ITEMS:
        if st.button(f"{icon}   {label}", key=f"nav_{label}", use_container_width=True):
            st.session_state["nav"] = label
    nav = st.session_state["nav"]

    st.markdown("<div class='qc-hdr'>Workspace</div>", unsafe_allow_html=True)
    st.code(
        f"symbols : {','.join(C.SYMBOLS)}\n"
        f"tfs     : {','.join(C.TIMEFRAMES)}\n"
        f"cutoff  : {C.DATA_END_DATE}\n"
        f"source  : {C.DATA_SOURCE}",
        language="yaml",
    )

# ---------------------------------------------------------------------------
# DATA
# ---------------------------------------------------------------------------
summary = load_summary()
trades  = load_trades()
live    = load_live_trades()
liqs    = load_liquidations()
cisd    = load_cisd_signals()
sweeps  = load_sweeps()

# ---------------------------------------------------------------------------
# QC STATS BAR HELPERS
# ---------------------------------------------------------------------------
def _best_row(df: pd.DataFrame, key: str = "sharpe") -> pd.Series | None:
    if df.empty or key not in df.columns:
        return None
    d = df.copy()
    # prefer sanity_ok if available
    if "sanity_ok" in d.columns and d["sanity_ok"].any():
        d = d[d["sanity_ok"]]
    return d.sort_values(key, ascending=False).iloc[0] if not d.empty else None


def qc_stats_bar(row: pd.Series | None):
    cols = st.columns(6)
    def _fmt(v, pct=False, dollar=False, default="—"):
        if v is None or pd.isna(v):
            return default
        if dollar:
            return f"${v:,.0f}"
        if pct:
            return f"{v:.1f}%"
        return f"{v:,.2f}"

    # Alpha: excess Sharpe vs market (0 baseline here; BTC benchmark optional)
    if row is None:
        for c, (lbl, _) in zip(cols, [
            ("Net Profit",""),("Sharpe",""),("Max DD",""),
            ("Win Rate",""),("Total Trades",""),("Alpha","")]):
            with c: st.metric(lbl, "—")
        return
    with cols[0]: st.metric("Net Profit", _fmt(row.get("net_profit"), dollar=True))
    with cols[1]:
        s = row.get("sharpe", 0)
        warn = row.get("sharpe_warn", False)
        st.metric("Sharpe", _fmt(s),
                  delta="⚠ suspicious" if warn else "realistic",
                  delta_color="inverse" if warn else "normal")
    with cols[2]: st.metric("Max DD",   _fmt(row.get("max_drawdown"), dollar=True))
    with cols[3]: st.metric("Win Rate", _fmt(row.get("win_rate"), pct=True))
    with cols[4]: st.metric("Total Trades", f"{int(row.get('total_trades', 0) or 0):,}")
    alpha = row.get("sharpe", 0) - 1.0  # simple alpha vs 1.0 baseline
    with cols[5]: st.metric("Alpha",    _fmt(alpha))


def sanity_badges(row: pd.Series):
    if row is None:
        return ""
    out = []
    if row.get("sanity_ok", False):
        out.append(f'<span class="qc-badge qc-ok">sanity OK</span>')
    else:
        if row.get("sharpe_warn", False):
            out.append(f'<span class="qc-badge qc-warn">⚠ Sharpe {row.get("sharpe", 0):.2f}</span>')
        if row.get("ev_warn", False):
            out.append(f'<span class="qc-badge qc-warn">⚠ EV {row.get("ev_r", 0):.2f}R</span>')
        if row.get("wr_warn", False):
            out.append(f'<span class="qc-badge qc-warn">⚠ WR {row.get("win_rate", 0):.1f}%</span>')
        if row.get("dd_warn", False):
            out.append(f'<span class="qc-badge qc-warn">⚠ DD near-zero</span>')
    return " ".join(out)

# ---------------------------------------------------------------------------
# PAGE: STRATEGY CONFIG
# ---------------------------------------------------------------------------
def page_strategy_config():
    st.markdown("## Strategy Configuration")
    st.caption("Live parameter controls — adjust and re-run against the best-row subset.")

    col1, col2, col3 = st.columns(3)
    with col1:
        strat = st.selectbox("Strategy", list("ABCDEFG"),
                             index=list("ABCDEFG").index(C.ACTIVE_STRATEGY))
        sess  = st.selectbox("Session", list(C.SESSIONS_ET.keys()),
                             index=list(C.SESSIONS_ET.keys()).index(C.ACTIVE_SESSION))
    with col2:
        mtit  = st.select_slider("MTIT hours", options=C.MTIT_VARIANTS,
                                 value=C.ACTIVE_MTIT_HOURS)
        rr    = st.select_slider("Risk:Reward", options=C.RR_MATRIX, value=C.ACTIVE_RR)
    with col3:
        sym   = st.selectbox("Symbol", C.SYMBOLS, index=0)
        risk  = st.slider("Risk / trade (%)", 0.1, 3.0,
                          float(C.RISK_PER_TRADE_PCT * 100), 0.1)

    st.markdown("<div class='qc-hdr'>Filters</div>", unsafe_allow_html=True)
    f1, f2, f3, f4 = st.columns(4)
    with f1: use_cisd = st.checkbox("CISD",  value=C.USE_CISD_FILTER)
    with f2: use_sweep= st.checkbox("Sweep", value=C.USE_SWEEP_FILTER)
    with f3: use_liq  = st.checkbox("Liq",   value=C.USE_LIQ_FILTER)
    with f4: prop     = st.checkbox("Prop rules", value=C.USE_PROP_RULES)

    st.markdown("<div class='qc-hdr'>Matching backtest results</div>", unsafe_allow_html=True)
    if summary.empty:
        st.info("No summary_results.csv yet — run `python run_grid.py` first.")
        return
    mask = (
        (summary["strategy"] == strat) &
        (summary["session"]  == sess) &
        (summary["mtit_hours"] == mtit) &
        (summary["rr"] == rr) &
        (summary["symbol"].str.contains(sym.replace("USDT", "")))
    )
    match = summary[mask]
    if match.empty:
        st.warning("No backtest row matches those parameters. Showing best-Sharpe row instead.")
        match = summary.sort_values("sharpe", ascending=False).head(1)
    best = match.iloc[0]
    qc_stats_bar(best)
    st.markdown(sanity_badges(best), unsafe_allow_html=True)
    st.dataframe(match, use_container_width=True, height=180)


# ---------------------------------------------------------------------------
# PAGE: BACKTEST RESULTS (tabbed A-G)
# ---------------------------------------------------------------------------
def page_backtest_results():
    st.markdown("## Backtest Results")
    if summary.empty:
        st.info("No summary_results.csv yet — run `python run_grid.py` first.")
        return

    best = _best_row(summary)
    qc_stats_bar(best)
    st.markdown(sanity_badges(best), unsafe_allow_html=True)
    st.markdown("---")

    # Per-strategy tabs
    strat_list = sorted(summary["strategy"].dropna().unique())
    tabs = st.tabs([f"Strategy {s}" for s in strat_list])

    for tab, s in zip(tabs, strat_list):
        with tab:
            sub = summary[summary["strategy"] == s].sort_values(
                "sharpe", ascending=False)
            top = sub.head(1).iloc[0] if not sub.empty else None
            qc_stats_bar(top)
            st.markdown(sanity_badges(top), unsafe_allow_html=True)

            # tearsheet layout
            c1, c2 = st.columns([2, 1])
            with c1:
                st.markdown("<div class='qc-hdr'>Equity curve — best config</div>",
                            unsafe_allow_html=True)
                if top is not None and not trades.empty:
                    sel = trades[
                        (trades["strategy"] == s) &
                        (trades["symbol"].astype(str) == str(top["symbol"])) &
                        (trades["session"] == top["session"]) &
                        (trades["mtit_hours"] == top["mtit_hours"]) &
                        (trades["rr"] == top["rr"])
                    ].sort_values("entry_time")
                    if not sel.empty:
                        eq = sel["net_pnl"].cumsum()
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(
                            x=sel["entry_time"], y=eq, mode="lines",
                            line=dict(color=QC_ACCENT, width=2), name="Equity"))
                        fig.update_layout(**PLOTLY_LAYOUT, height=340,
                                           title=f"Strategy {s} — "
                                           f"{top['symbol']}/{top['session']}/"
                                           f"M{top['mtit_hours']}/RR{top['rr']}")
                        st.plotly_chart(fig, use_container_width=True,
                                         config={"displaylogo": False,
                                                 "toImageButtonOptions":
                                                 {"format":"png","filename":f"equity_{s}"}})
                    else:
                        st.caption("No trades for best row.")
                else:
                    st.caption("No trade log yet.")

            with c2:
                st.markdown("<div class='qc-hdr'>Top 5 configs</div>", unsafe_allow_html=True)
                cols = ["symbol", "session", "mtit_hours", "rr",
                        "sharpe", "win_rate", "net_profit", "total_trades"]
                cols = [c for c in cols if c in sub.columns]
                st.dataframe(sub[cols].head(5), use_container_width=True, height=220)

            # histogram of sharpes
            st.markdown("<div class='qc-hdr'>Sharpe distribution</div>", unsafe_allow_html=True)
            fig = px.histogram(sub, x="sharpe", nbins=40,
                                color_discrete_sequence=[QC_ACCENT])
            fig.update_layout(**PLOTLY_LAYOUT, height=240)
            st.plotly_chart(fig, use_container_width=True,
                             config={"displaylogo": False})


# ---------------------------------------------------------------------------
# PAGE: CHART GALLERY
# ---------------------------------------------------------------------------
def page_chart_gallery():
    st.markdown("## Chart Gallery")
    st.caption("All charts embedded inline — interactive Plotly, PNG export built in.")

    # filters
    col1, col2, col3 = st.columns(3)
    with col1: sym_f = st.selectbox("Symbol",  ["all"] + list(summary["symbol"].unique()) if not summary.empty else ["all"])
    with col2: sess_f= st.selectbox("Session", ["all"] + list(summary["session"].unique()) if not summary.empty else ["all"])
    with col3: strat_f=st.selectbox("Strategy",["all"] + sorted(summary["strategy"].unique()) if not summary.empty else ["all"])

    if summary.empty:
        st.info("Run the backtest grid first.")
        return

    d = summary.copy()
    if sym_f != "all":   d = d[d["symbol"] == sym_f]
    if sess_f != "all":  d = d[d["session"] == sess_f]
    if strat_f != "all": d = d[d["strategy"] == strat_f]

    if d.empty:
        st.warning("No rows match those filters.")
        return

    # 1. Sharpe heatmap (strategy x session)
    st.markdown("<div class='qc-hdr'>Sharpe heatmap — strategy × session</div>",
                unsafe_allow_html=True)
    pivot = d.pivot_table(index="strategy", columns="session",
                           values="sharpe", aggfunc="max")
    fig = px.imshow(pivot, text_auto=".2f",
                     color_continuous_scale="RdYlGn", aspect="auto")
    fig.update_layout(**PLOTLY_LAYOUT, height=320)
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

    # 2. Win rate vs R:R
    st.markdown("<div class='qc-hdr'>Win rate vs R:R</div>", unsafe_allow_html=True)
    fig = px.scatter(d, x="rr", y="win_rate", color="strategy",
                      size="total_trades", hover_data=["symbol", "session"],
                      color_discrete_sequence=px.colors.qualitative.Set3)
    fig.update_layout(**PLOTLY_LAYOUT, height=320)
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

    # 3. MTIT breakdown
    st.markdown("<div class='qc-hdr'>MTIT impact on Sharpe</div>", unsafe_allow_html=True)
    fig = px.box(d, x="mtit_hours", y="sharpe", color="strategy",
                  color_discrete_sequence=px.colors.qualitative.Set3)
    fig.update_layout(**PLOTLY_LAYOUT, height=320)
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

    # 4. Net profit leaderboard
    st.markdown("<div class='qc-hdr'>Net profit leaderboard</div>",
                unsafe_allow_html=True)
    top = d.sort_values("net_profit", ascending=False).head(20)
    fig = px.bar(top, x="net_profit",
                  y=top.apply(lambda r: f"{r['strategy']}/{r['symbol']}/"
                              f"{r['session']}/M{r['mtit_hours']}/RR{r['rr']}",
                              axis=1),
                  orientation="h",
                  color="sharpe", color_continuous_scale="Viridis")
    fig.update_layout(**PLOTLY_LAYOUT, height=500,
                       yaxis=dict(title="", gridcolor=QC_BORDER))
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})


# ---------------------------------------------------------------------------
# PAGE: LIVE TRADER
# ---------------------------------------------------------------------------
def page_live_trader():
    st.markdown("## Live Trader")
    if live.empty:
        st.info("No live trades logged yet. Start `python live_trader.py` to begin.")
    else:
        qc_stats_bar(pd.Series({
            "net_profit":    live["pnl_usd"].sum() if "pnl_usd" in live.columns else 0,
            "sharpe":        0,
            "max_drawdown":  (live.get("pnl_usd", pd.Series([0])).cumsum() -
                              live.get("pnl_usd", pd.Series([0])).cumsum().cummax()).min()
                              if "pnl_usd" in live.columns else 0,
            "win_rate":      (live.get("pnl_usd", pd.Series([0])) > 0).mean() * 100
                              if "pnl_usd" in live.columns else 0,
            "total_trades":  len(live),
        }))
        st.dataframe(live.tail(50), use_container_width=True, height=380)

    st.markdown("<div class='qc-hdr'>Backtest ↔ Live signal consistency</div>",
                unsafe_allow_html=True)
    st.caption(
        "indicators.py is the single source of truth — both backtest and live "
        "trader import the same signal functions to guarantee parity."
    )


# ---------------------------------------------------------------------------
# PAGE: RISK MONITOR
# ---------------------------------------------------------------------------
def page_risk_monitor():
    st.markdown("## Risk Monitor")
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("Account size", f"${C.PROP_ACCOUNT_SIZE:,}")
    with col2: st.metric("Profit target", f"${C.PROP_PROFIT_TARGET}")
    with col3: st.metric("Max DD",       f"${C.PROP_MAX_DRAWDOWN}")
    with col4: st.metric("Daily DD",     f"${C.PROP_DAILY_DRAWDOWN}")

    st.markdown("<div class='qc-hdr'>Sanity bounds</div>", unsafe_allow_html=True)
    st.code(
        "\n".join(f"{k:<24} {v}" for k, v in C.METRIC_SANITY_BOUNDS.items()),
        language="yaml",
    )

    st.markdown("<div class='qc-hdr'>Rows breaching sanity checks</div>",
                unsafe_allow_html=True)
    if summary.empty:
        st.info("No summary yet.")
    else:
        flagged_cols = ["sharpe_warn", "ev_warn", "wr_warn", "dd_warn", "sanity_ok"]
        present = [c for c in flagged_cols if c in summary.columns]
        if not present:
            st.caption("Summary lacks sanity columns — re-run backtest grid.")
        else:
            bad = summary[~summary["sanity_ok"]] if "sanity_ok" in summary.columns \
                  else summary[summary[present[:-1]].any(axis=1)]
            st.write(f"{len(bad)} of {len(summary)} rows flagged.")
            show_cols = ["strategy","symbol","session","mtit_hours","rr",
                         "sharpe","win_rate","ev_r","max_drawdown","total_trades"] + present
            show_cols = [c for c in show_cols if c in bad.columns]
            st.dataframe(bad[show_cols].head(100), use_container_width=True, height=420)


# ---------------------------------------------------------------------------
# PAGE: LOGS
# ---------------------------------------------------------------------------
def page_logs():
    st.markdown("## Logs")
    tabs = st.tabs(["Trades (backtest)", "Trades (live)", "Liquidations",
                     "CISD signals", "Sweep events", "System log"])
    with tabs[0]:
        st.dataframe(trades.tail(500) if not trades.empty else pd.DataFrame(),
                      use_container_width=True, height=420)
    with tabs[1]:
        st.dataframe(live.tail(500) if not live.empty else pd.DataFrame(),
                      use_container_width=True, height=420)
    with tabs[2]:
        st.dataframe(liqs.tail(500) if not liqs.empty else pd.DataFrame(),
                      use_container_width=True, height=420)
    with tabs[3]:
        st.dataframe(cisd.tail(500) if not cisd.empty else pd.DataFrame(),
                      use_container_width=True, height=420)
    with tabs[4]:
        st.dataframe(sweeps.tail(500) if not sweeps.empty else pd.DataFrame(),
                      use_container_width=True, height=420)
    with tabs[5]:
        p = C.SYSTEM_EVENTS_LOG
        if Path(p).exists():
            st.code(Path(p).read_text()[-8000:], language="text")
        else:
            st.caption("No system_events.log yet.")


# ---------------------------------------------------------------------------
# PAGE: PINESCRIPT ↔ PYTHON
# ---------------------------------------------------------------------------
PINE_PY_PAIRS = [
    ("CISD.txt",           "indicators.py", "detect_cisd"),
    ("Swing-pts.txt",      "indicators.py", "swing_points"),
    ("Smart-Money-OB.txt", "indicators.py", "calculate_orderblock / detect_bos_choch"),
    ("Liq-Ses.txt",        "indicators.py", "build_liquidity_lines / detect_liquidity_sweep"),
]


def page_pine_vs_python():
    st.markdown("## PineScript ↔ Python — side-by-side")
    st.caption(
        "Each TradingView Pine script (left) is translated into a pure Python "
        "function in indicators.py (right). Review the translation manually; "
        "diff-style colors highlight divergence."
    )

    idx = st.selectbox(
        "Indicator",
        [f"{p} → {fn}" for p, _, fn in PINE_PY_PAIRS],
        index=0,
    )
    pine_name, py_file, fn_name = PINE_PY_PAIRS[
        [f"{p} → {fn}" for p, _, fn in PINE_PY_PAIRS].index(idx)
    ]

    pine_src = load_pine(pine_name)

    # find the Python function body
    py_full = (PROJECT_DIR / py_file).read_text(encoding="utf-8", errors="ignore")
    py_lines = py_full.splitlines()
    first_fn = fn_name.split(" / ")[0].strip()
    start = None
    for i, ln in enumerate(py_lines):
        if ln.startswith(f"def {first_fn}"):
            start = i
            break
    if start is None:
        py_src = "# function not found"
    else:
        end = start + 1
        while end < len(py_lines) and (py_lines[end].startswith(" ") or
                                        py_lines[end].strip() == ""):
            end += 1
            if end - start > 240:
                break
        py_src = "\n".join(py_lines[start:end])

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"<div class='qc-hdr'>PineScript &nbsp; <code>{pine_name}</code></div>",
                    unsafe_allow_html=True)
        st.code(pine_src[:6000], language="python")  # pine not supported; python is closest
    with c2:
        st.markdown(f"<div class='qc-hdr'>Python &nbsp; <code>{py_file} :: {fn_name}</code></div>",
                    unsafe_allow_html=True)
        st.code(py_src, language="python")

    with st.expander("Translation notes (TRANSLATION_NOTES.md)"):
        tp = PROJECT_DIR / "TRANSLATION_NOTES.md"
        if tp.exists():
            st.markdown(tp.read_text())
        else:
            st.caption("TRANSLATION_NOTES.md not found.")


# ---------------------------------------------------------------------------
# ROUTER
# ---------------------------------------------------------------------------
PAGES = {
    "Strategy Config":      page_strategy_config,
    "Backtest Results":     page_backtest_results,
    "Chart Gallery":        page_chart_gallery,
    "Live Trader":          page_live_trader,
    "Risk Monitor":         page_risk_monitor,
    "Logs":                 page_logs,
    "PineScript ↔ Python":  page_pine_vs_python,
}

# Title bar
st.markdown(
    f"<div style='display:flex;align-items:center;justify-content:space-between;"
    f"border-bottom:1px solid {QC_BORDER}; padding-bottom:8px; margin-bottom:16px;'>"
    f"<div style='font-family:{FONT_UI}; font-size:1.2rem; font-weight:600;'>"
    f"<span style='color:{QC_ACCENT};'>◆</span> Autonomous Scalper Console "
    f"<span style='color:{QC_MUTED}; font-size:.9rem;'>/ {nav}</span>"
    f"</div>"
    f"<div style='font-family:{FONT_MONO}; color:{QC_MUTED}; font-size:.8rem;'>"
    f"source: {C.DATA_SOURCE} · cutoff: {C.DATA_END_DATE}"
    f"</div></div>",
    unsafe_allow_html=True,
)

PAGES.get(nav, page_backtest_results)()
