"""Extra Experiments for IEEE Publication Evaluation.

Implements three supplementary empirical investigations:
1. Extra Pure-Math Baselines (`output/extra_baselines.csv`):
   - Rolling_MinVariance (60-day rolling minimum-variance portfolio)
   - Rolling_RiskParity (60-day rolling equal risk contribution / ERC portfolio)
2. CVaR Tail-Risk Sensitivity Analysis (`output/cvar_sensitivity.csv`):
   - MultiAgent_With_CVaR_Guardrail evaluated at alpha in {0.90, 0.95, 0.99}.
3. Transaction Cost / Fee Sensitivity Analysis (`output/cost_sensitivity.csv`):
   - All 6 main strategies evaluated at fee levels in {0.05%, 0.10%, 0.20%, 0.50%}.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src.agents import LLMClient
from src.backtester import PortfolioBacktester
from src.config import CONFIG, MARKETS, OUTPUT_DIR
from src.data_loader import DataLoader
from src.risk_guardrail import DeterministicRiskGuardrail

logger = logging.getLogger(__name__)


def run_extra_baselines(
    output_dir: Path = OUTPUT_DIR,
    target_markets: Optional[List[str]] = None,
) -> Path:
    """Evaluates Rolling_MinVariance and Rolling_RiskParity baselines across markets."""
    target_markets = target_markets or ["india", "us"]
    loader = DataLoader()
    rows = []

    logger.info(">>> Running Extra Baselines: Rolling_MinVariance & Rolling_RiskParity <<<")

    for m_key in target_markets:
        prices_df, bench_series, fundamentals, news = loader.download_and_cache(
            market_key=m_key, force_download=False
        )
        rebalance_dates = loader.get_rebalance_dates(prices_df)

        backtester = PortfolioBacktester(
            prices_df=prices_df,
            benchmark_series=bench_series,
            fundamentals=fundamentals,
            news=news,
            market_key=m_key,
            transaction_cost=CONFIG.transaction_cost,
            risk_free_rate=CONFIG.risk_free_rate,
        )

        for strat_name in ["Rolling_MinVariance", "Rolling_RiskParity"]:
            logger.info(f"Evaluating {strat_name} on {m_key.upper()}...")
            res = backtester.run_strategy(
                strategy_name=strat_name,
                rebalance_dates=rebalance_dates,
                start_date=CONFIG.backtest_start_date,
                end_date=CONFIG.backtest_end_date,
            )
            m = res.metrics
            rows.append({
                "Market": m.market.upper(),
                "Strategy": m.strategy_name,
                "Cumulative Return (%)": round(m.cumulative_return * 100.0, 2),
                "CAGR (%)": round(m.cagr * 100.0, 2),
                "Annualized Volatility (%)": round(m.annualized_volatility * 100.0, 2),
                "Sharpe Ratio": round(m.sharpe_ratio, 3),
                "Max Drawdown (%)": round(m.max_drawdown * 100.0, 2),
                "Calmar Ratio": round(m.calmar_ratio, 3),
                "Avg Turnover per Rebalance": round(m.avg_turnover, 3),
            })

    df = pd.DataFrame(rows)
    out_path = output_dir / "extra_baselines.csv"
    df.to_csv(out_path, index=False)
    logger.info(f"Saved extra baselines summary to {out_path}")
    return out_path


def run_cvar_sensitivity(
    output_dir: Path = OUTPUT_DIR,
    target_markets: Optional[List[str]] = None,
    llm_client: Optional[LLMClient] = None,
    confidence_levels: Optional[List[float]] = None,
) -> Path:
    """Re-runs MultiAgent_With_CVaR_Guardrail using cached w_LLM across CVaR confidence levels."""
    target_markets = target_markets or ["india", "us"]
    confidence_levels = confidence_levels or [0.90, 0.95, 0.99]
    loader = DataLoader()
    rows = []

    logger.info(">>> Running CVaR Sensitivity Analysis for Proposed Guardrail <<<")

    for m_key in target_markets:
        prices_df, bench_series, fundamentals, news = loader.download_and_cache(
            market_key=m_key, force_download=False
        )
        rebalance_dates = loader.get_rebalance_dates(prices_df)

        for alpha in confidence_levels:
            logger.info(f"Testing CVaR confidence alpha={alpha:.2f} on {m_key.upper()}...")
            guardrail = DeterministicRiskGuardrail(
                max_single_stock_weight=CONFIG.max_single_stock_weight,
                min_single_stock_weight=CONFIG.min_single_stock_weight,
                trading_days=252,
                cvar_confidence_level=alpha,
            )

            backtester = PortfolioBacktester(
                prices_df=prices_df,
                benchmark_series=bench_series,
                fundamentals=fundamentals,
                news=news,
                market_key=m_key,
                transaction_cost=CONFIG.transaction_cost,
                risk_free_rate=CONFIG.risk_free_rate,
                guardrail=guardrail,
                cvar_confidence_level=alpha,
            )

            res = backtester.run_strategy(
                strategy_name="MultiAgent_With_CVaR_Guardrail",
                rebalance_dates=rebalance_dates,
                start_date=CONFIG.backtest_start_date,
                end_date=CONFIG.backtest_end_date,
                llm_client=llm_client,
            )
            m = res.metrics
            rows.append({
                "Market": m.market.upper(),
                "CVaR Confidence Level": alpha,
                "Cumulative Return (%)": round(m.cumulative_return * 100.0, 2),
                "Annualized Volatility (%)": round(m.annualized_volatility * 100.0, 2),
                "Sharpe Ratio": round(m.sharpe_ratio, 3),
                "Max Drawdown (%)": round(m.max_drawdown * 100.0, 2),
                "Guardrail Intervention Rate (%)": round(m.intervention_rate_pct, 1),
            })

    df = pd.DataFrame(rows)
    out_path = output_dir / "cvar_sensitivity.csv"
    df.to_csv(out_path, index=False)
    logger.info(f"Saved CVaR sensitivity analysis to {out_path}")
    return out_path


def run_cost_sensitivity(
    output_dir: Path = OUTPUT_DIR,
    target_markets: Optional[List[str]] = None,
    llm_client: Optional[LLMClient] = None,
    fee_levels: Optional[List[float]] = None,
) -> Path:
    """Evaluates all 6 main strategies across varying transaction fee levels."""
    target_markets = target_markets or ["india", "us"]
    fee_levels = fee_levels or [0.0005, 0.0010, 0.0020, 0.0050]
    strategies = [
        "EqualWeight_1N",
        "Index_BuyHold",
        "Rolling_Markowitz_MVO",
        "SinglePrompt_LLM",
        "MultiAgent_NoGuardrail",
        "MultiAgent_With_CVaR_Guardrail",
    ]

    loader = DataLoader()
    rows = []

    logger.info(">>> Running Transaction Cost Sensitivity Analysis <<<")

    for m_key in target_markets:
        prices_df, bench_series, fundamentals, news = loader.download_and_cache(
            market_key=m_key, force_download=False
        )
        rebalance_dates = loader.get_rebalance_dates(prices_df)

        for fee in fee_levels:
            fee_label = f"{fee * 100:.2f}%"
            logger.info(f"Evaluating fee={fee_label} on {m_key.upper()}...")

            backtester = PortfolioBacktester(
                prices_df=prices_df,
                benchmark_series=bench_series,
                fundamentals=fundamentals,
                news=news,
                market_key=m_key,
                transaction_cost=fee,
                risk_free_rate=CONFIG.risk_free_rate,
            )

            for strat in strategies:
                res = backtester.run_strategy(
                    strategy_name=strat,
                    rebalance_dates=rebalance_dates,
                    start_date=CONFIG.backtest_start_date,
                    end_date=CONFIG.backtest_end_date,
                    llm_client=llm_client,
                )
                m = res.metrics
                rows.append({
                    "Market": m.market.upper(),
                    "Fee Level (%)": fee_label,
                    "Strategy": m.strategy_name,
                    "Cumulative Return (%)": round(m.cumulative_return * 100.0, 2),
                    "Sharpe Ratio": round(m.sharpe_ratio, 3),
                })

    df = pd.DataFrame(rows)
    out_path = output_dir / "cost_sensitivity.csv"
    df.to_csv(out_path, index=False)
    logger.info(f"Saved transaction cost sensitivity analysis to {out_path}")
    return out_path


def run_all_extra_experiments(
    output_dir: Path = OUTPUT_DIR,
    market_arg: str = "both",
) -> Dict[str, Path]:
    """Runs all three supplementary experiment suites and prints formatted tables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if market_arg.lower() == "both":
        target_markets = ["india", "us"]
    elif market_arg.lower() in MARKETS:
        target_markets = [market_arg.lower()]
    else:
        raise ValueError(f"Unknown market '{market_arg}'. Choose 'india', 'us', or 'both'.")

    # LLM client uses cache only
    llm_client = LLMClient()

    p_baselines = run_extra_baselines(output_dir=output_dir, target_markets=target_markets)
    p_cvar = run_cvar_sensitivity(output_dir=output_dir, target_markets=target_markets, llm_client=llm_client)
    p_cost = run_cost_sensitivity(output_dir=output_dir, target_markets=target_markets, llm_client=llm_client)

    print("\n" + "=" * 80)
    print("  EXTRA EXPERIMENTS COMPLETE — ARTIFACTS GENERATED:")
    print(f"  [1] Extra Baselines CSV           : {p_baselines}")
    print(f"  [2] CVaR Sensitivity CSV          : {p_cvar}")
    print(f"  [3] Transaction Cost Sensitivity  : {p_cost}")
    print("=" * 80 + "\n")

    return {
        "extra_baselines": p_baselines,
        "cvar_sensitivity": p_cvar,
        "cost_sensitivity": p_cost,
    }
