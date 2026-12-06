"""Interactive Research Dashboard for Hybrid Neuro-Symbolic Multi-Agent Portfolio Management.

Launch with:
    streamlit run app.py
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.agents import LLMClient
from src.backtester import BacktestResult, PortfolioBacktester
from src.config import CONFIG, MARKETS, OUTPUT_DIR, USE_CACHE_ONLY
from src.data_loader import DataLoader
from src.risk_guardrail import (
    DeterministicRiskGuardrail,
    compute_annualized_volatility,
    compute_historical_cvar,
)

logging.basicConfig(level=logging.INFO)

# ---------------------------------------------------------------------------
# Page Setup & Minimal Institutional Styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="StockAgent | Neuro-Symbolic Portfolio Management",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 1320px;
        }
        .hero-box {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: #f8fafc;
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            margin-bottom: 1.25rem;
            border: 1px solid #334155;
        }
        .hero-title {
            font-size: 1.45rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.01em;
        }
        .hero-sub {
            font-size: 0.9rem;
            color: #cbd5e1;
            margin: 0;
        }
        .badge {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 0.4rem;
        }
        .badge-normal { background: #dcfce7; color: #166534; }
        .badge-stress { background: #fee2e2; color: #991b1b; }
        .badge-cache  { background: #e0e7ff; color: #3730a3; }
        .badge-warn   { background: #fef3c7; color: #92400e; }
        .agent-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 1rem;
            height: 100%;
        }
        div[data-testid="stMetric"] {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            padding: 0.85rem 1rem;
            border-radius: 10px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

STRATEGY_COLORS = {
    "MultiAgent_With_CVaR_Guardrail": "#4F46E5",  # Indigo (Proposed)
    "MultiAgent_NoGuardrail": "#DC2626",          # Red
    "SinglePrompt_LLM": "#EA580C",                # Orange
    "Rolling_Markowitz_MVO": "#059669",           # Emerald
    "Rolling_MinVariance": "#0D9488",             # Teal
    "Rolling_RiskParity": "#0284C7",              # Sky
    "EqualWeight_1N": "#2563EB",                  # Blue
    "Index_BuyHold": "#64748B",                   # Slate
}

STRATEGY_LABELS = {
    "MultiAgent_With_CVaR_Guardrail": "Hybrid Multi-Agent + CVaR Guardrail (Proposed)",
    "MultiAgent_NoGuardrail": "Multi-Agent (No Guardrail)",
    "SinglePrompt_LLM": "Single-Prompt LLM",
    "Rolling_Markowitz_MVO": "Rolling Markowitz MVO",
    "Rolling_MinVariance": "Rolling Min-Variance",
    "Rolling_RiskParity": "Rolling Risk Parity (ERC)",
    "EqualWeight_1N": "Equal Weight (1/N)",
    "Index_BuyHold": "Index Buy & Hold",
}

ALL_STRATEGIES = [
    "MultiAgent_With_CVaR_Guardrail",
    "MultiAgent_NoGuardrail",
    "SinglePrompt_LLM",
    "Rolling_Markowitz_MVO",
    "EqualWeight_1N",
    "Index_BuyHold",
    "Rolling_MinVariance",
    "Rolling_RiskParity",
]

CORE_STRATEGIES = ALL_STRATEGIES[:6]


# ---------------------------------------------------------------------------
# Cached Data & Simulation Helpers
# ---------------------------------------------------------------------------

@st.cache_resource
def load_market_bundle(market_key: str):
    """Loads cached prices, benchmark, fundamentals, news, and rebalance schedule."""
    loader = DataLoader()
    prices_df, bench_series, fundamentals, news = loader.download_and_cache(
        market_key=market_key,
        force_download=False,
    )
    rebalance_dates = loader.get_rebalance_dates(prices_df)
    return prices_df, bench_series, fundamentals, news, rebalance_dates


@st.cache_data(show_spinner=False)
def run_single_strategy(
    market_key: str,
    strategy_name: str,
    cvar_alpha: float,
    transaction_cost: float,
) -> BacktestResult:
    """Executes one portfolio strategy cleanly (cache-safe and per-strategy cached)."""
    prices_df, bench_series, fundamentals, news, rebalance_dates = load_market_bundle(market_key)
    llm_client = LLMClient() if strategy_name in {
        "SinglePrompt_LLM",
        "MultiAgent_NoGuardrail",
        "MultiAgent_With_CVaR_Guardrail",
    } else None

    guardrail = DeterministicRiskGuardrail(
        max_single_stock_weight=CONFIG.max_single_stock_weight,
        min_single_stock_weight=CONFIG.min_single_stock_weight,
        trading_days=252,
        cvar_confidence_level=cvar_alpha,
    )

    backtester = PortfolioBacktester(
        prices_df=prices_df,
        benchmark_series=bench_series,
        fundamentals=fundamentals,
        news=news,
        market_key=market_key,
        transaction_cost=transaction_cost,
        risk_free_rate=CONFIG.risk_free_rate,
        guardrail=guardrail,
        cvar_confidence_level=cvar_alpha,
    )

    return backtester.run_strategy(
        strategy_name=strategy_name,
        rebalance_dates=rebalance_dates,
        start_date=CONFIG.backtest_start_date,
        end_date=CONFIG.backtest_end_date,
        llm_client=llm_client,
    )


def run_market_simulation(
    market_key: str,
    strategies: Tuple[str, ...],
    cvar_alpha: float,
    transaction_cost: float,
) -> Dict[str, BacktestResult]:
    """Collects cached simulation results for all selected strategies."""
    return {
        strat: run_single_strategy(market_key, strat, cvar_alpha, transaction_cost)
        for strat in strategies
    }


def load_csv_if_exists(filename: str) -> pd.DataFrame | None:
    path = OUTPUT_DIR / filename
    if path.exists():
        return pd.read_csv(path)
    return None


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### ⚙️ Simulation Controls")
    market_choice = st.radio(
        "Target Equity Market",
        options=["us", "india"],
        format_func=lambda m: "US (S&P 500 Subset)" if m == "us" else "India (NIFTY 50 Subset)",
        index=0,
    )

    cvar_alpha = st.select_slider(
        "Guardrail CVaR Confidence (α)",
        options=[0.90, 0.95, 0.99],
        value=0.95,
        help="Confidence level for historical Expected Shortfall constraint.",
    )

    fee_pct = st.select_slider(
        "Transaction Cost per Trade (%)",
        options=[0.05, 0.10, 0.20, 0.50],
        value=0.10,
        format_func=lambda x: f"{x:.2f}%",
        help="Applied to L1 portfolio turnover on every rebalance.",
    )
    transaction_cost = fee_pct / 100.0

    selected_strategies = st.multiselect(
        "Strategies to Compare",
        options=ALL_STRATEGIES,
        default=CORE_STRATEGIES,
        format_func=lambda s: STRATEGY_LABELS.get(s, s),
    )

    if not selected_strategies:
        selected_strategies = CORE_STRATEGIES

    st.divider()
    cache_mode_text = "Cache-Only (Zero API Cost)" if USE_CACHE_ONLY else "Live API Enabled"
    st.caption(f"**LLM Mode:** {cache_mode_text}")
    st.caption(f"**Model:** `{CONFIG.llm_model}`")
    st.caption(f"**Eval Window:** `{CONFIG.backtest_start_date}` → `{CONFIG.backtest_end_date}`")
    st.caption("**Rebalance:** Every 10 trading days (46 dates)")


# ---------------------------------------------------------------------------
# Hero Header & Run Backtest
# ---------------------------------------------------------------------------

st.markdown(
    f"""
    <div class="hero-box">
        <div class="hero-title">Hybrid Neuro-Symbolic Multi-Agent Portfolio Management</div>
        <p class="hero-sub">
            LLM Multi-Agent Qualitative Deliberation + Deterministic SLSQP Volatility &amp; CVaR Risk Guardrails
            &nbsp;|&nbsp; Active Market: <strong>{MARKETS[market_choice].name}</strong>
            &nbsp;|&nbsp; Benchmark: <strong>{MARKETS[market_choice].benchmark}</strong>
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.spinner(f"Simulating {len(selected_strategies)} strategies on {market_choice.upper()}..."):
    try:
        sim_results = run_market_simulation(
            market_key=market_choice,
            strategies=tuple(selected_strategies),
            cvar_alpha=cvar_alpha,
            transaction_cost=transaction_cost,
        )
        prices_df, bench_series, fundamentals, news, rebalance_dates = load_market_bundle(market_choice)
    except Exception as exc:
        st.error(f"Simulation failed to load or execute: {exc}")
        st.stop()

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Performance Overview",
    "🧠 Multi-Agent & Guardrail Inspector",
    "🔬 Ablation & Sensitivity",
    "🛡️ Live Guardrail Sandbox",
])


# ---------------------------------------------------------------------------
# TAB 1: Performance Overview
# ---------------------------------------------------------------------------

with tab1:
    proposed_res = sim_results.get("MultiAgent_With_CVaR_Guardrail")
    no_guard_res = sim_results.get("MultiAgent_NoGuardrail")

    if proposed_res is not None:
        pm = proposed_res.metrics
        c1, c2, c3, c4 = st.columns(4)

        cum_delta = (
            f"{(pm.cumulative_return - no_guard_res.metrics.cumulative_return)*100:+.2f}% vs No-Guardrail"
            if no_guard_res else None
        )
        sharpe_delta = (
            f"{pm.sharpe_ratio - no_guard_res.metrics.sharpe_ratio:+.3f} vs No-Guardrail"
            if no_guard_res else None
        )
        mdd_delta = (
            f"{(pm.max_drawdown - no_guard_res.metrics.max_drawdown)*100:+.2f}% vs No-Guardrail"
            if no_guard_res else None
        )

        c1.metric("Hybrid Cumulative Return", f"{pm.cumulative_return * 100:.2f}%", delta=cum_delta)
        c2.metric("Hybrid Sharpe Ratio", f"{pm.sharpe_ratio:.3f}", delta=sharpe_delta)
        c3.metric("Hybrid Max Drawdown", f"{pm.max_drawdown * 100:.2f}%", delta=mdd_delta, delta_color="inverse")
        c4.metric(
            "Guardrail Intervention Rate",
            f"{pm.intervention_rate_pct:.1f}%",
            delta=f"Mean L1 Δ: {pm.mean_l1_adjustment:.3f}",
            delta_color="off",
        )

    st.markdown("")
    col_eq, col_dd = st.columns(2)

    with col_eq:
        fig_eq = go.Figure()
        for strat_name, res in sim_results.items():
            cum_pct = ((res.equity_curve / res.equity_curve.iloc[0]) - 1.0) * 100.0
            is_proposed = strat_name == "MultiAgent_With_CVaR_Guardrail"
            fig_eq.add_trace(
                go.Scatter(
                    x=cum_pct.index,
                    y=cum_pct.values,
                    mode="lines",
                    name=STRATEGY_LABELS.get(strat_name, strat_name),
                    line=dict(
                        color=STRATEGY_COLORS.get(strat_name, "#334155"),
                        width=3.0 if is_proposed else 1.8,
                        dash="solid" if is_proposed else ("dot" if "BuyHold" in strat_name else "solid"),
                    ),
                )
            )
        fig_eq.update_layout(
            title=f"Out-of-Sample Cumulative Return (%) — {market_choice.upper()}",
            yaxis_title="Cumulative Return (%)",
            hovermode="x unified",
            height=420,
            margin=dict(l=20, r=20, t=45, b=20),
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5, font=dict(size=10)),
            template="plotly_white",
        )
        st.plotly_chart(fig_eq, width="stretch")

    with col_dd:
        fig_dd = go.Figure()
        for strat_name, res in sim_results.items():
            dd_pct = res.drawdown_curve * 100.0
            is_proposed = strat_name == "MultiAgent_With_CVaR_Guardrail"
            fig_dd.add_trace(
                go.Scatter(
                    x=dd_pct.index,
                    y=dd_pct.values,
                    mode="lines",
                    name=STRATEGY_LABELS.get(strat_name, strat_name),
                    line=dict(
                        color=STRATEGY_COLORS.get(strat_name, "#334155"),
                        width=2.8 if is_proposed else 1.6,
                    ),
                )
            )
        fig_dd.update_layout(
            title=f"Underwater Drawdown Curve (%) — {market_choice.upper()}",
            yaxis_title="Drawdown (%)",
            hovermode="x unified",
            height=420,
            margin=dict(l=20, r=20, t=45, b=20),
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5, font=dict(size=10)),
            template="plotly_white",
        )
        st.plotly_chart(fig_dd, width="stretch")

    st.subheader("Quantitative Performance Summary")
    table_rows = []
    for strat_name, res in sim_results.items():
        m = res.metrics
        table_rows.append({
            "Strategy": STRATEGY_LABELS.get(strat_name, strat_name),
            "Cum Return (%)": round(m.cumulative_return * 100.0, 2),
            "CAGR (%)": round(m.cagr * 100.0, 2),
            "Ann Vol (%)": round(m.annualized_volatility * 100.0, 2),
            "Sharpe": round(m.sharpe_ratio, 3),
            "Sortino": round(m.sortino_ratio, 3),
            "Max DD (%)": round(m.max_drawdown * 100.0, 2),
            "Calmar": round(m.calmar_ratio, 3),
            "Avg Turnover": round(m.avg_turnover, 3),
            "Interv (%)": round(m.intervention_rate_pct, 1),
            "API Calls": m.api_calls,
            "Tokens": m.total_tokens,
        })
    metrics_df = pd.DataFrame(table_rows)
    st.dataframe(metrics_df, width="stretch", hide_index=True)

    ci_df = load_csv_if_exists("bootstrap_ci.csv")
    if ci_df is not None:
        with st.expander("View 95% Moving-Block Bootstrap Confidence Intervals (1,000 resamples, B = 5 days)"):
            filtered_ci = ci_df[ci_df["Market"] == market_choice.upper()]
            st.dataframe(filtered_ci, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# TAB 2: Multi-Agent Debate & Guardrail Inspector
# ---------------------------------------------------------------------------

with tab2:
    inspector_res = sim_results.get("MultiAgent_With_CVaR_Guardrail")
    if inspector_res is None or not inspector_res.audit_logs:
        st.info("Select **Hybrid Multi-Agent + CVaR Guardrail (Proposed)** in the sidebar to inspect agent reasoning and guardrail projections.")
    else:
        logs = inspector_res.audit_logs
        dates_list = [entry["date"] for entry in logs]

        # Highlight dates where guardrail intervened
        intervened_dates = [e["date"] for e in logs if e.get("intervened", False)]
        col_sel, col_filter = st.columns([2, 1])
        with col_filter:
            only_intervened = st.checkbox(
                f"Show only intervened dates ({len(intervened_dates)}/{len(dates_list)})",
                value=False,
            )
        display_dates = intervened_dates if (only_intervened and intervened_dates) else dates_list
        with col_sel:
            if len(display_dates) > 1:
                selected_date = st.select_slider(
                    "Select Rebalance Date to Inspect",
                    options=display_dates,
                    value=display_dates[0],
                )
            else:
                selected_date = st.selectbox(
                    "Select Rebalance Date to Inspect",
                    options=display_dates,
                    index=0,
                )

        entry = next(e for e in logs if e["date"] == selected_date)
        regime = entry.get("regime", "normal")
        intervened = entry.get("intervened", False)
        caps = entry.get("cap_details", {})
        l1_delta = entry.get("l1_delta", 0.0)

        regime_cls = "badge-stress" if regime == "stress" else "badge-normal"
        intv_cls = "badge-warn" if intervened else "badge-normal"
        intv_text = f"GUARDRAIL INTERVENED (L1 Δ = {l1_delta:.4f})" if intervened else "FEASIBLE — NO INTERVENTION"

        st.markdown(
            f"""
            <div style="margin: 0.5rem 0 1rem 0;">
                <span class="badge {regime_cls}">REGIME: {regime.upper()}</span>
                <span class="badge {intv_cls}">{intv_text}</span>
                <span class="badge badge-cache">Solver: {entry.get('solver_status', 'N/A')}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Max Single-Stock Cap", f"{caps.get('max_weight', 0.2)*100:.0f}%")
        k2.metric("Post-Guardrail Vol", f"{entry.get('annualized_volatility', 0.0)*100:.2f}%", delta=f"Cap: {caps.get('vol_cap', 0.0)*100:.2f}%", delta_color="off")
        k3.metric(f"Post-Guardrail CVaR ({int(cvar_alpha*100)}%)", f"{entry.get('cvar_95', 0.0)*100:.2f}%", delta=f"Cap: {caps.get('cvar_cap', 0.0)*100:.2f}%", delta_color="off")
        k4.metric("Violations Triggered", str(len(entry.get("violations", []))))

        if entry.get("violations"):
            st.warning("**Constraint Violations Detected in Raw LLM Proposal:** " + " | ".join(entry["violations"]))

        # Raw vs Safe Weights Comparison Chart
        raw_w = entry.get("raw_llm_weights", {})
        safe_w = entry.get("safe_weights", {})
        tickers = list(prices_df.columns)

        fig_w = go.Figure()
        fig_w.add_trace(
            go.Bar(
                name="Raw Coordinator LLM Weights (w_llm)",
                x=tickers,
                y=[raw_w.get(t, 0.0) * 100.0 for t in tickers],
                marker_color="#94A3B8",
            )
        )
        fig_w.add_trace(
            go.Bar(
                name="Safe Projected Weights (w_safe)",
                x=tickers,
                y=[safe_w.get(t, 0.0) * 100.0 for t in tickers],
                marker_color="#4F46E5",
            )
        )
        max_cap_pct = caps.get("max_weight", 0.20) * 100.0
        fig_w.add_hline(
            y=max_cap_pct,
            line_dash="dash",
            line_color="#DC2626",
            annotation_text=f"Regime Max Stock Cap ({max_cap_pct:.0f}%)",
            annotation_position="top right",
        )
        fig_w.update_layout(
            barmode="group",
            title=f"Symbolic Projection: Raw LLM vs. Risk-Guarded Allocation ({selected_date})",
            yaxis_title="Allocation Weight (%)",
            height=360,
            margin=dict(l=20, r=20, t=45, b=20),
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        )
        st.plotly_chart(fig_w, width="stretch")

        # Coordinator Audit Log
        st.markdown("#### 🏛️ Coordinator Agent Synthesis & Audit Log")
        st.info(entry.get("audit", "No audit log available."))
        if entry.get("strategy_rationale"):
            st.caption(f"**Strategy Rationale:** {entry['strategy_rationale']}")

        # 3 Specialist Agent Perspectives
        st.markdown("#### 🔍 Specialist Agent Reports (Point-in-Time Evidence)")
        spec = entry.get("specialist_reports", {})
        spec_tabs = st.tabs(["📈 TechnicalAgent", "📑 FundamentalAgent", "📰 SentimentAgent"])

        for tab_widget, agent_key in zip(spec_tabs, ["TechnicalAgent", "FundamentalAgent", "SentimentAgent"]):
            with tab_widget:
                rep = spec.get(agent_key, {})
                if not rep:
                    st.write("No report captured.")
                else:
                    st.markdown(f"**Macro Outlook:** {rep.get('macro_outlook', '')}")
                    p_col, c_col = st.columns(2)
                    p_col.success(f"**Top Picks:** {', '.join(rep.get('top_picks', [])) or 'None'}")
                    c_col.error(f"**Cautions:** {', '.join(rep.get('cautions', [])) or 'None'}")

                    signals = rep.get("stock_signals", [])
                    if signals:
                        sig_df = pd.DataFrame(signals)
                        st.dataframe(sig_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# TAB 3: Ablation & Sensitivity Studies
# ---------------------------------------------------------------------------

with tab3:
    st.subheader("Empirical Ablation & Robustness Checks")

    res_csv = load_csv_if_exists("results_summary.csv")
    cvar_csv = load_csv_if_exists("cvar_sensitivity.csv")
    cost_csv = load_csv_if_exists("cost_sensitivity.csv")
    extra_csv = load_csv_if_exists("extra_baselines.csv")

    if all(df is None for df in (res_csv, cvar_csv, cost_csv, extra_csv)):
        st.info("Precomputed sensitivity CSVs were not found in `output/`. Run `python main.py --stage full` and `python main.py --stage extra` to populate them.")

    if res_csv is not None:
        m_res = res_csv[res_csv["Market"] == market_choice.upper()]
        fig_abl = go.Figure()
        fig_abl.add_trace(
            go.Bar(
                name="Sharpe Ratio",
                x=m_res["Strategy"],
                y=m_res["Sharpe Ratio"],
                marker_color="#4F46E5",
                yaxis="y",
                offsetgroup=1,
            )
        )
        fig_abl.add_trace(
            go.Bar(
                name="Max Drawdown (%)",
                x=m_res["Strategy"],
                y=m_res["Max Drawdown (%)"],
                marker_color="#DC2626",
                yaxis="y2",
                offsetgroup=2,
            )
        )
        fig_abl.update_layout(
            title=f"Ablation: Sharpe Ratio vs. Max Drawdown ({market_choice.upper()})",
            yaxis=dict(title="Sharpe Ratio"),
            yaxis2=dict(title="Max Drawdown (%)", overlaying="y", side="right"),
            barmode="group",
            height=380,
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        )
        st.plotly_chart(fig_abl, width="stretch")

    col_s1, col_s2 = st.columns(2)

    with col_s1:
        if cvar_csv is not None:
            m_cvar = cvar_csv[cvar_csv["Market"] == market_choice.upper()].copy()
            m_cvar["α"] = m_cvar["CVaR Confidence Level"].astype(str)
            fig_cvar = px.bar(
                m_cvar,
                x="α",
                y="Sharpe Ratio",
                text="Sharpe Ratio",
                color="Max Drawdown (%)",
                color_continuous_scale="RdYlGn_r",
                title=f"CVaR Confidence Sensitivity ({market_choice.upper()})",
                template="plotly_white",
            )
            fig_cvar.update_layout(height=360)
            st.plotly_chart(fig_cvar, width="stretch")
            st.dataframe(m_cvar.drop(columns=["α"]), width="stretch", hide_index=True)

    with col_s2:
        if cost_csv is not None:
            m_cost = cost_csv[cost_csv["Market"] == market_choice.upper()]
            fig_cost = px.line(
                m_cost,
                x="Fee Level (%)",
                y="Sharpe Ratio",
                color="Strategy",
                color_discrete_map=STRATEGY_COLORS,
                markers=True,
                title=f"Transaction Cost Sensitivity (Sharpe Decay — {market_choice.upper()})",
                template="plotly_white",
            )
            fig_cost.update_layout(height=360, legend=dict(font=dict(size=9)))
            st.plotly_chart(fig_cost, width="stretch")
            st.dataframe(m_cost, width="stretch", hide_index=True)

    if extra_csv is not None:
        st.markdown("#### Additional Pure-Math Quantitative Baselines")
        st.dataframe(extra_csv[extra_csv["Market"] == market_choice.upper()], width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# TAB 4: Live Guardrail Sandbox
# ---------------------------------------------------------------------------

with tab4:
    st.subheader("Interactive Deterministic Risk Guardrail Sandbox")
    st.caption(
        "Test the convex SLSQP projection layer in real time. "
        "Load a cached LLM proposal or intentionally violate concentration/tail-risk limits to observe the mathematical projection."
    )

    sb_col1, sb_col2 = st.columns([1.5, 1])
    sb_date_str = sb_col1.selectbox(
        "Point-in-Time Market Snapshot Date",
        options=[str(d.date()) for d in rebalance_dates],
        index=0,
    )
    preset_mode = sb_col2.selectbox(
        "Weight Proposal Preset",
        options=[
            "Concentrated Violation (50% / 30% Top-2)",
            "Load Cached Multi-Agent Proposal",
            "Equal Weight (1/N)",
        ],
    )

    tickers = list(prices_df.columns)
    n_assets = len(tickers)

    if preset_mode == "Concentrated Violation (50% / 30% Top-2)":
        default_w = [0.50, 0.30, 0.10, 0.05, 0.05] + [0.0] * max(0, n_assets - 5)
        default_w = default_w[:n_assets]
    elif preset_mode == "Load Cached Multi-Agent Proposal":
        inspector_res = sim_results.get("MultiAgent_With_CVaR_Guardrail")
        matched = None
        if inspector_res and inspector_res.audit_logs:
            matched = next((e for e in inspector_res.audit_logs if e["date"] == sb_date_str), None)
        if matched and matched.get("raw_llm_weights"):
            default_w = [float(matched["raw_llm_weights"].get(t, 1.0 / n_assets)) for t in tickers]
        else:
            default_w = [1.0 / n_assets] * n_assets
    else:
        default_w = [1.0 / n_assets] * n_assets

    edit_df = pd.DataFrame({"Ticker": tickers, "Proposed Weight": default_w})
    edited = st.data_editor(
        edit_df,
        column_config={
            "Ticker": st.column_config.TextColumn(disabled=True),
            "Proposed Weight": st.column_config.NumberColumn(min_value=-0.5, max_value=1.5, step=0.01, format="%.3f"),
        },
        width="stretch",
        hide_index=True,
        key=f"sandbox_editor_{market_choice}_{sb_date_str}_{preset_mode}",
    )

    if st.button("🛡️ Enforce Risk Guardrail (Run SLSQP Projection)", type="primary"):
        w_raw = np.nan_to_num(edited["Proposed Weight"].to_numpy(dtype=float), nan=0.0, posinf=1.0, neginf=0.0)
        ts_date = pd.Timestamp(sb_date_str)

        guardrail = DeterministicRiskGuardrail(
            max_single_stock_weight=CONFIG.max_single_stock_weight,
            min_single_stock_weight=CONFIG.min_single_stock_weight,
            trading_days=252,
            cvar_confidence_level=cvar_alpha,
        )

        p_slice = prices_df.loc[:ts_date]
        b_slice = bench_series.loc[:ts_date]
        ret_mat = p_slice[tickers].pct_change().dropna().to_numpy()
        cov_mat = p_slice[tickers].pct_change().dropna().cov().to_numpy()

        raw_vol = compute_annualized_volatility(w_raw, cov_mat, 252)
        raw_cvar = compute_historical_cvar(w_raw, ret_mat, cvar_alpha)

        gres = guardrail.project(
            w_proposed=w_raw,
            asset_names=tickers,
            price_data=p_slice,
            benchmark_data=b_slice,
            rebalance_date=ts_date,
        )

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Detected Regime", gres.regime.upper())
        r2.metric("Intervened?", "YES" if gres.intervened else "NO", delta=f"L1 Δ = {gres.l1_adjustment:.4f}", delta_color="off")
        r3.metric("Portfolio Vol (Ann.)", f"{gres.annualized_volatility*100:.2f}%", delta=f"Raw: {raw_vol*100:.2f}% (Cap: {gres.cap_details['vol_cap']*100:.2f}%)", delta_color="off")
        r4.metric(f"CVaR ({int(cvar_alpha*100)}%)", f"{gres.cvar_95*100:.2f}%", delta=f"Raw: {raw_cvar*100:.2f}% (Cap: {gres.cap_details['cvar_cap']*100:.2f}%)", delta_color="off")

        if gres.violations:
            st.error("**Detected Violations:** " + " | ".join(gres.violations))
        else:
            st.success("Proposed portfolio satisfies all budget, concentration, volatility, and CVaR constraints!")

        fig_sb = go.Figure()
        fig_sb.add_trace(go.Bar(name="Input Proposal (w_raw)", x=tickers, y=w_raw * 100.0, marker_color="#94A3B8"))
        fig_sb.add_trace(go.Bar(name="Projected Safe (w_safe)", x=tickers, y=gres.weights * 100.0, marker_color="#4F46E5"))
        fig_sb.add_hline(
            y=gres.cap_details["max_weight"] * 100.0,
            line_dash="dash",
            line_color="#DC2626",
            annotation_text=f"Max Weight Cap ({gres.cap_details['max_weight']*100:.0f}%)",
        )
        fig_sb.update_layout(
            barmode="group",
            title="Live SLSQP Projection Result",
            yaxis_title="Weight (%)",
            height=350,
            template="plotly_white",
        )
        st.plotly_chart(fig_sb, width="stretch")
