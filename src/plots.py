"""IEEE Publication Quality Visualization and Results Export Module.

Generates 300-DPI publication-ready charts and structured CSV tables:
1. `equity_curves.png`: Out-of-sample portfolio growth across all 6 strategies and benchmarks.
2. `drawdown_comparison.png`: Underwater drawdown curves over the evaluation window.
3. `ablation_sharpe_mdd.png`: Risk-Return Trade-Off analysis comparing Sharpe Ratio vs Maximum Drawdown.
4. `results_summary.csv`: Formatted quantitative performance metrics table.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Dict, List

# Set MPLCONFIGDIR before importing matplotlib to avoid Windows permissions issues
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from src.backtester import BacktestResult
from src.config import OUTPUT_DIR

# Professional IEEE styling
plt.rcParams.update({
    "font.size": 10.5,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

# Consistent research color palette
STRATEGY_COLORS = {
    "Index_BuyHold": "#555555",                  # Neutral Charcoal Gray
    "EqualWeight_1N": "#1f77b4",                # Classic Blue
    "Rolling_Markowitz_MVO": "#2ca02c",         # Forest Green
    "SinglePrompt_LLM": "#ff7f0e",              # Orange
    "MultiAgent_NoGuardrail": "#d62728",        # Crimson Red
    "MultiAgent_With_CVaR_Guardrail": "#9467bd",# Deep Purple (Proposed Hybrid)
}

STRATEGY_STYLES = {
    "Index_BuyHold": ":",
    "EqualWeight_1N": "--",
    "Rolling_Markowitz_MVO": "-.",
    "SinglePrompt_LLM": "--",
    "MultiAgent_NoGuardrail": "--",
    "MultiAgent_With_CVaR_Guardrail": "-",      # Solid thick line for proposed
}


def plot_equity_curves(
    results_by_market: Dict[str, List[BacktestResult]],
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    """Plots 300-DPI out-of-sample portfolio equity growth curves across markets."""
    markets = list(results_by_market.keys())
    n_markets = len(markets)

    fig, axes = plt.subplots(
        nrows=n_markets,
        ncols=1,
        figsize=(10, 4.5 * n_markets),
        squeeze=False,
        sharex=False,
    )

    for idx, market in enumerate(markets):
        ax = axes[idx, 0]
        results = results_by_market[market]

        for res in results:
            color = STRATEGY_COLORS.get(res.strategy_name, "#333333")
            style = STRATEGY_STYLES.get(res.strategy_name, "-")
            lw = 2.0

            # Normalized cumulative return (%)
            cum_ret = ((res.equity_curve / res.equity_curve.iloc[0]) - 1.0) * 100.0
            label = res.strategy_name.replace("_", " ")
            if "CVaR_Guardrail" in res.strategy_name:
                label += " [PROPOSED]"

            ax.plot(
                cum_ret.index,
                cum_ret.values,
                label=label,
                color=color,
                linestyle=style,
                linewidth=lw,
            )

        ax.set_title(f"Portfolio Cumulative Returns — {market.upper()}", fontsize=14, fontweight="bold", pad=10)
        ax.set_ylabel("Cumulative Return (%)", fontsize=12, fontweight="bold")
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())
        ax.tick_params(labelsize=10.5)
        ax.legend(loc="upper left", fontsize=10, frameon=True, framealpha=0.9)
        ax.set_xlabel("Date", fontsize=12, fontweight="bold")

    plt.tight_layout()
    out_path = output_dir / "equity_curves.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_drawdown_curves(
    results_by_market: Dict[str, List[BacktestResult]],
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    """Plots 300-DPI underwater drawdown curves over the out-of-sample period."""
    markets = list(results_by_market.keys())
    n_markets = len(markets)

    fig, axes = plt.subplots(
        nrows=n_markets,
        ncols=1,
        figsize=(10, 4.0 * n_markets),
        squeeze=False,
        sharex=False,
    )

    for idx, market in enumerate(markets):
        ax = axes[idx, 0]
        results = results_by_market[market]

        for res in results:
            color = STRATEGY_COLORS.get(res.strategy_name, "#333333")
            style = STRATEGY_STYLES.get(res.strategy_name, "-")
            lw = 2.0

            dd_pct = res.drawdown_curve * 100.0
            label = res.strategy_name.replace("_", " ")

            ax.plot(
                dd_pct.index,
                dd_pct.values,
                label=label,
                color=color,
                linestyle=style,
                linewidth=lw,
            )

        ax.set_title(f"Underwater Drawdown Curves — {market.upper()}", fontsize=14, fontweight="bold", pad=10)
        ax.set_ylabel("Drawdown (%)", fontsize=12, fontweight="bold")
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())
        ax.set_ylim(-35.0, 2.0)
        ax.tick_params(labelsize=10.5)
        ax.legend(loc="lower left", fontsize=10, frameon=True, framealpha=0.9)
        ax.set_xlabel("Date", fontsize=12, fontweight="bold")

    plt.tight_layout()
    out_path = output_dir / "drawdown_comparison.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_ablation_sharpe_mdd(
    results_by_market: Dict[str, List[BacktestResult]],
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    """Plots 300-DPI comparative ablation chart evaluating Sharpe Ratio vs Maximum Drawdown."""
    markets = list(results_by_market.keys())
    n_markets = len(markets)

    fig, axes = plt.subplots(
        nrows=1,
        ncols=n_markets,
        figsize=(6.5 * n_markets, 5.0),
        squeeze=False,
    )

    for idx, market in enumerate(markets):
        ax = axes[0, idx]
        results = results_by_market[market]

        strat_names = []
        sharpes = []
        mdds = []
        colors = []

        for res in results:
            short_name = (
                res.strategy_name.replace("MultiAgent_", "MA_")
                .replace("Rolling_Markowitz_", "Roll_")
                .replace("SinglePrompt_", "SP_")
            )
            strat_names.append(short_name)
            sharpes.append(res.metrics.sharpe_ratio)
            mdds.append(res.metrics.max_drawdown * 100.0)
            colors.append(STRATEGY_COLORS.get(res.strategy_name, "#333333"))

        x = np.arange(len(strat_names))
        width = 0.38

        # Dual axis for Sharpe and MDD
        ax2 = ax.twinx()

        rects1 = ax.bar(x - width / 2, sharpes, width, label="Sharpe Ratio", color="#2b5c8f", alpha=0.9)
        rects2 = ax2.bar(x + width / 2, mdds, width, label="Max Drawdown (%)", color="#b53b3b", alpha=0.85)

        ax.set_title(f"Ablation Analysis: Sharpe vs MDD ({market.upper()})", fontsize=14, fontweight="bold", pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels(strat_names, rotation=35, ha="right", fontsize=10.5)
        ax.set_ylabel("Sharpe Ratio (Annualized)", color="#2b5c8f", fontsize=12, fontweight="bold")
        ax2.set_ylabel("Maximum Drawdown (%)", color="#b53b3b", fontsize=12, fontweight="bold")
        ax.tick_params(axis="y", labelsize=10.5)
        ax2.tick_params(axis="y", labelsize=10.5)
        ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
        ax.grid(axis="y", linestyle="--", alpha=0.3)

        # Unified legend
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=10, framealpha=0.9)

    plt.tight_layout()
    out_path = output_dir / "ablation_sharpe_mdd.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def export_results_summary_table(
    all_results: List[BacktestResult],
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    """Exports structured IEEE publication summary table to CSV."""
    rows = []
    for res in all_results:
        m = res.metrics
        rows.append({
            "Market": m.market.upper(),
            "Strategy": m.strategy_name,
            "Cumulative Return (%)": round(m.cumulative_return * 100.0, 2),
            "CAGR (%)": round(m.cagr * 100.0, 2),
            "Annualized Volatility (%)": round(m.annualized_volatility * 100.0, 2),
            "Sharpe Ratio": round(m.sharpe_ratio, 3),
            "Sortino Ratio": round(m.sortino_ratio, 3),
            "Max Drawdown (%)": round(m.max_drawdown * 100.0, 2),
            "Calmar Ratio": round(m.calmar_ratio, 3),
            "Avg Turnover per Rebalance": round(m.avg_turnover, 3),
            "Total Transaction Cost ($)": round(m.total_transaction_costs, 2),
            "Guardrail Intervention Rate (%)": round(m.intervention_rate_pct, 1),
            "Mean L1 Adjustment": round(m.mean_l1_adjustment, 4),
            "LLM API Calls": m.api_calls,
            "Total Tokens": m.total_tokens,
        })

    summary_df = pd.DataFrame(rows)
    out_path = output_dir / "results_summary.csv"
    summary_df.to_csv(out_path, index=False)
    return out_path
