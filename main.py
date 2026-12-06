"""Main CLI Execution Entry Point for Hybrid Neuro-Symbolic Portfolio Management Pipeline.

Paper: "Hybrid Neuro-Symbolic Multi-Agent Portfolio Management with Deterministic Risk Guardrails"
Supports:
    --stage baselines : Runs free quantitative baselines only (EqualWeight_1N, Index_BuyHold, Rolling_Markowitz_MVO).
    --stage full      : Runs all 6 strategies and ablations across both markets (US & India).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List

# Setup root logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("StockAgent")

import pandas as pd

from src.agents import LLMClient
from src.backtester import (
    BacktestResult,
    PortfolioBacktester,
    compute_and_save_bootstrap_ci,
)
from src.config import CONFIG, MARKETS, OUTPUT_DIR
from src.data_loader import DataLoader
from src.extra_experiments import run_all_extra_experiments
from src.plots import (
    export_results_summary_table,
    plot_ablation_sharpe_mdd,
    plot_drawdown_curves,
    plot_equity_curves,
)


BASELINES_STRATEGIES = [
    "EqualWeight_1N",
    "Index_BuyHold",
    "Rolling_Markowitz_MVO",
]

FULL_STRATEGIES = [
    "EqualWeight_1N",
    "Index_BuyHold",
    "Rolling_Markowitz_MVO",
    "SinglePrompt_LLM",
    "MultiAgent_NoGuardrail",
    "MultiAgent_With_CVaR_Guardrail",
]


def print_banner(stage: str, markets: List[str]):
    print("\n" + "=" * 80)
    print("  IEEE RESEARCH EVALUATION PIPELINE")
    print("  Title: 'Hybrid Neuro-Symbolic Multi-Agent Portfolio Management")
    print("          with Deterministic Risk Guardrails'")
    print(f"  Stage:   {stage.upper()}")
    print(f"  Markets: {', '.join(m.upper() for m in markets)}")
    print(f"  Window:  {CONFIG.backtest_start_date} to {CONFIG.backtest_end_date}")
    print(f"  Cost:    {CONFIG.transaction_cost * 100:.2f}% per trade | Rebalance: every {CONFIG.rebalance_freq_days} trading days")
    print("=" * 80 + "\n")


def print_summary_table(results: List[BacktestResult]):
    """Prints a clean ASCII summary table to standard output."""
    header = (
        f"{'Market':<8} | {'Strategy':<32} | {'Cum Ret':<8} | {'CAGR':<7} | {'Vol':<6} | "
        f"{'Sharpe':<6} | {'MDD':<6} | {'Calmar':<6} | {'Turnover':<8} | {'Interv%':<7} | {'Calls':<5} | {'Tokens':<8}"
    )
    separator = "-" * len(header)
    print("\n" + separator)
    print(header)
    print(separator)

    for res in results:
        m = res.metrics
        strat_display = m.strategy_name
        if "CVaR_Guardrail" in strat_display:
            strat_display += " (*)"

        print(
            f"{m.market.upper():<8} | {strat_display:<32} | "
            f"{m.cumulative_return*100:>7.2f}% | {m.cagr*100:>6.2f}% | {m.annualized_volatility*100:>5.1f}% | "
            f"{m.sharpe_ratio:>6.2f} | {m.max_drawdown*100:>5.1f}% | {m.calmar_ratio:>6.2f} | "
            f"{m.avg_turnover:>8.3f} | {m.intervention_rate_pct:>6.1f}% | {m.api_calls:>5} | {m.total_tokens:>8}"
        )
    print(separator)
    print("(*) Proposed Hybrid System: Multi-Agent + Deterministic CVaR Guardrail\n")


def run_pipeline(
    stage: str = "baselines",
    market_arg: str = "both",
    force_download: bool = False,
    output_dir: Path = OUTPUT_DIR,
    provider: str = CONFIG.llm_provider,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    loader = DataLoader()

    # Determine target markets
    if market_arg.lower() == "both":
        target_markets = ["india", "us"]
    elif market_arg.lower() in MARKETS:
        target_markets = [market_arg.lower()]
    else:
        raise ValueError(f"Unknown market '{market_arg}'. Choose 'india', 'us', or 'both'.")

    # Handle dedicated extra experiments stage
    if stage.lower() == "extra":
        print_banner(stage, ["india", "us"] if market_arg.lower() == "both" else [market_arg.lower()])
        run_all_extra_experiments(output_dir=output_dir, market_arg=market_arg)
        return

    # Determine strategy suite
    strategies_to_run = BASELINES_STRATEGIES if stage.lower() == "baselines" else FULL_STRATEGIES

    print_banner(stage, target_markets)

    # Initialize LLM client if running full stage
    llm_client = None
    if stage.lower() == "full":
        llm_client = LLMClient(provider=provider)

    results_by_market: Dict[str, List[BacktestResult]] = {}
    all_results: List[BacktestResult] = []

    for m_key in target_markets:
        logger.info(f">>> Processing Market: {m_key.upper()} <<<")
        prices_df, bench_series, fundamentals, news = loader.download_and_cache(
            market_key=m_key,
            force_download=force_download,
        )

        # Get aligned rebalance dates (every 10 trading days in out-of-sample window)
        rebalance_dates = loader.get_rebalance_dates(prices_df)
        logger.info(
            f"Generated {len(rebalance_dates)} rebalance dates between "
            f"{CONFIG.backtest_start_date} and {CONFIG.backtest_end_date}"
        )

        backtester = PortfolioBacktester(
            prices_df=prices_df,
            benchmark_series=bench_series,
            fundamentals=fundamentals,
            news=news,
            market_key=m_key,
            transaction_cost=CONFIG.transaction_cost,
            risk_free_rate=CONFIG.risk_free_rate,
        )

        market_results: List[BacktestResult] = []

        for strat in strategies_to_run:
            logger.info(f"Running strategy: {strat} on {m_key.upper()}...")
            res = backtester.run_strategy(
                strategy_name=strat,
                rebalance_dates=rebalance_dates,
                start_date=CONFIG.backtest_start_date,
                end_date=CONFIG.backtest_end_date,
                llm_client=llm_client,
            )
            market_results.append(res)
            all_results.append(res)

        results_by_market[m_key] = market_results

    # Print summary performance metrics
    print_summary_table(all_results)

    # Generate 300-DPI publication charts and tables
    logger.info("Generating 300-DPI IEEE figures and results CSV...")
    p1 = plot_equity_curves(results_by_market, output_dir)
    p2 = plot_drawdown_curves(results_by_market, output_dir)
    p3 = plot_ablation_sharpe_mdd(results_by_market, output_dir)
    csv_path = export_results_summary_table(all_results, output_dir)
    ci_path = compute_and_save_bootstrap_ci(all_results, output_dir)

    print("\n" + "=" * 80)
    print("  EVALUATION COMPLETE — ARTIFACTS GENERATED:")
    print(f"  [1] Cumulative Equity Curves : {p1}")
    print(f"  [2] Drawdown Comparisons     : {p2}")
    print(f"  [3] Ablation Sharpe vs MDD   : {p3}")
    print(f"  [4] Summary Metrics CSV      : {csv_path}")
    print(f"  [5] Bootstrap CI (95%) CSV   : {ci_path}")
    print("=" * 80 + "\n")


def parse_args():
    parser = argparse.ArgumentParser(
        description="IEEE Portfolio Management Backtesting and Evaluation Pipeline"
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="baselines",
        choices=["baselines", "full", "extra"],
        help="Evaluation stage: 'baselines' (quant baselines only), 'full' (all 6 strategies + ablations), or 'extra' (3 sensitivity and extra baseline suites)",
    )
    parser.add_argument(
        "--market",
        type=str,
        default="both",
        choices=["both", "india", "us"],
        help="Target market: 'india', 'us', or 'both'",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force re-download of market prices and fundamentals from yfinance",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=CONFIG.llm_provider,
        choices=["gemini", "openai"],
        help="LLM provider: 'gemini' or 'openai'",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(OUTPUT_DIR),
        help="Directory to save plots and CSV summary table",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        stage=args.stage,
        market_arg=args.market,
        force_download=args.force_download,
        output_dir=Path(args.output_dir),
        provider=args.provider,
    )
