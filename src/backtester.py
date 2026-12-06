"""Portfolio Backtester and Evaluation Engine.

Simulates portfolio equity progression over time incorporating:
- Realistic 0.1% (10 bps) transaction costs applied to asset turnover at rebalances.
- Point-in-time weight drift between rebalances.
- Strict zero look-ahead bias: only historical data up to rebalance_date is passed to strategies.
- Comprehensive IEEE-standard quantitative performance and risk metrics:
  * Cumulative Return
  * Compound Annual Growth Rate (CAGR)
  * Annualized Volatility
  * Sharpe Ratio (relative to annualized risk-free rate)
  * Sortino Ratio (downside deviation risk-adjusted return)
  * Maximum Drawdown (MDD)
  * Calmar Ratio (CAGR / MDD)
  * Average Turnover per rebalance event
  * Deterministic Guardrail Intervention Rate (%) & Mean L1 Adjustment
  * Computational / Token Cost
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.agents import LLMClient, MultiAgentSystem, SinglePromptLLM
from src.baselines import (
    EqualWeightStrategy,
    RollingMarkowitzMVO,
    RollingMinVariance,
    RollingRiskParity,
)
from src.config import CONFIG
from src.risk_guardrail import DeterministicRiskGuardrail, GuardrailResult

logger = logging.getLogger(__name__)


@dataclass
class BacktestMetrics:
    strategy_name: str
    market: str
    cumulative_return: float
    cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    avg_turnover: float
    total_transaction_costs: float
    intervention_rate_pct: float
    mean_l1_adjustment: float
    api_calls: int = 0
    total_tokens: int = 0


@dataclass
class BacktestResult:
    strategy_name: str
    market: str
    metrics: BacktestMetrics
    equity_curve: pd.Series
    drawdown_curve: pd.Series
    daily_returns: pd.Series
    weights_history: pd.DataFrame
    rebalance_dates: List[pd.Timestamp]
    audit_logs: List[Dict[str, Any]] = field(default_factory=list)


def compute_performance_metrics(
    equity_curve: pd.Series,
    rf_annual: float = CONFIG.risk_free_rate,
    trading_days: int = 252,
    turnover_history: Optional[List[float]] = None,
    total_tc: float = 0.0,
    interventions: int = 0,
    total_rebalances: int = 0,
    l1_adjustments: Optional[List[float]] = None,
    strategy_name: str = "",
    market: str = "",
    api_calls: int = 0,
    total_tokens: int = 0,
) -> BacktestMetrics:
    """Computes comprehensive quantitative performance and risk metrics from an equity curve."""
    if len(equity_curve) < 2:
        return BacktestMetrics(
            strategy_name=strategy_name,
            market=market,
            cumulative_return=0.0,
            cagr=0.0,
            annualized_volatility=0.0,
            sharpe_ratio=0.0,
            sortino_ratio=0.0,
            max_drawdown=0.0,
            calmar_ratio=0.0,
            avg_turnover=0.0,
            total_transaction_costs=0.0,
            intervention_rate_pct=0.0,
            mean_l1_adjustment=0.0,
            api_calls=api_calls,
            total_tokens=total_tokens,
        )

    daily_returns = equity_curve.pct_change().dropna()
    total_days = len(daily_returns)
    years = max(total_days / trading_days, 1e-4)

    # Cumulative Return & CAGR
    start_val = float(equity_curve.iloc[0])
    end_val = float(equity_curve.iloc[-1])
    cum_ret = (end_val / start_val) - 1.0

    if end_val > 0 and start_val > 0:
        cagr = (end_val / start_val) ** (1.0 / years) - 1.0
    else:
        cagr = -1.0

    # Volatility
    ann_vol = float(daily_returns.std() * np.sqrt(trading_days)) if len(daily_returns) > 1 else 0.0

    # Sharpe Ratio
    rf_daily = rf_annual / trading_days
    excess_daily = daily_returns - rf_daily
    if ann_vol > 1e-6:
        sharpe = (cagr - rf_annual) / ann_vol
    else:
        sharpe = 0.0

    # Sortino Ratio (Downside deviation)
    negative_returns = daily_returns[daily_returns < 0.0]
    if len(negative_returns) > 0:
        downside_std = float(np.sqrt(np.mean(negative_returns**2)) * np.sqrt(trading_days))
        sortino = (cagr - rf_annual) / downside_std if downside_std > 1e-6 else 0.0
    else:
        sortino = sharpe

    # Drawdown Curve & Maximum Drawdown (MDD)
    running_max = equity_curve.cummax()
    drawdowns = (equity_curve - running_max) / running_max
    mdd = float(abs(drawdowns.min()))

    # Calmar Ratio
    calmar = (cagr / mdd) if mdd > 1e-6 else (cagr if cagr > 0 else 0.0)

    # Turnover & Interventions
    avg_turnover = float(np.mean(turnover_history)) if turnover_history else 0.0
    intervention_rate = (interventions / total_rebalances * 100.0) if total_rebalances > 0 else 0.0
    mean_l1 = float(np.mean(l1_adjustments)) if (l1_adjustments and len(l1_adjustments) > 0) else 0.0

    return BacktestMetrics(
        strategy_name=strategy_name,
        market=market,
        cumulative_return=cum_ret,
        cagr=cagr,
        annualized_volatility=ann_vol,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=mdd,
        calmar_ratio=calmar,
        avg_turnover=avg_turnover,
        total_transaction_costs=total_tc,
        intervention_rate_pct=intervention_rate,
        mean_l1_adjustment=mean_l1,
        api_calls=api_calls,
        total_tokens=total_tokens,
    )


class PortfolioBacktester:
    """Execution simulator for portfolio allocation strategies."""

    def __init__(
        self,
        prices_df: pd.DataFrame,
        benchmark_series: pd.Series,
        fundamentals: Dict[str, Any],
        news: Dict[str, Any],
        market_key: str,
        transaction_cost: float = CONFIG.transaction_cost,
        risk_free_rate: float = CONFIG.risk_free_rate,
        guardrail: Optional[DeterministicRiskGuardrail] = None,
        cvar_confidence_level: float = 0.95,
    ):
        self.prices_df = prices_df
        self.benchmark_series = benchmark_series
        self.fundamentals = fundamentals
        self.news = news
        self.market_key = market_key
        self.tickers = list(prices_df.columns)
        self.n_assets = len(self.tickers)
        self.tc = transaction_cost
        self.rf = risk_free_rate

        self.guardrail = guardrail or DeterministicRiskGuardrail(
            max_single_stock_weight=CONFIG.max_single_stock_weight,
            min_single_stock_weight=CONFIG.min_single_stock_weight,
            trading_days=252,
            cvar_confidence_level=cvar_confidence_level,
        )

    def run_strategy(
        self,
        strategy_name: str,
        rebalance_dates: List[pd.Timestamp],
        start_date: str = CONFIG.backtest_start_date,
        end_date: str = CONFIG.backtest_end_date,
        llm_client: Optional[LLMClient] = None,
    ) -> BacktestResult:
        """Executes a backtest for a specific strategy across aligned trading days."""
        # 1. Filter simulation window
        eval_mask = (self.prices_df.index >= pd.Timestamp(start_date)) & (
            self.prices_df.index <= pd.Timestamp(end_date)
        )
        trading_dates = self.prices_df.index[eval_mask]
        if len(trading_dates) == 0:
            raise ValueError(f"No trading dates in backtest window [{start_date}, {end_date}]")

        # 2. Special Case: Benchmark Buy-and-Hold
        if strategy_name == "Index_BuyHold":
            bench_window = self.benchmark_series.loc[trading_dates].copy()
            norm_bench = (bench_window / bench_window.iloc[0]) * 10000.0
            daily_ret = norm_bench.pct_change().fillna(0.0)
            running_max = norm_bench.cummax()
            dd = (norm_bench - running_max) / running_max

            metrics = compute_performance_metrics(
                equity_curve=norm_bench,
                rf_annual=self.rf,
                strategy_name=strategy_name,
                market=self.market_key,
            )
            dummy_weights = pd.DataFrame(
                0.0, index=trading_dates, columns=self.tickers
            )
            return BacktestResult(
                strategy_name=strategy_name,
                market=self.market_key,
                metrics=metrics,
                equity_curve=norm_bench,
                drawdown_curve=dd,
                daily_returns=daily_ret,
                weights_history=dummy_weights,
                rebalance_dates=rebalance_dates,
                audit_logs=[],
            )

        # 3. Initialize Strategies
        eq_strat = EqualWeightStrategy(self.tickers)
        mvo_strat = RollingMarkowitzMVO(
            self.tickers,
            lookback_days=CONFIG.rolling_lookback_days,
            risk_free_rate=self.rf,
            max_stock_weight=CONFIG.max_single_stock_weight,
        )
        minvar_strat = RollingMinVariance(
            self.tickers,
            lookback_days=CONFIG.rolling_lookback_days,
            max_stock_weight=CONFIG.max_single_stock_weight,
        )
        riskparity_strat = RollingRiskParity(
            self.tickers,
            lookback_days=CONFIG.rolling_lookback_days,
            max_stock_weight=CONFIG.max_single_stock_weight,
        )
        single_llm = SinglePromptLLM(llm_client)
        multi_agent = MultiAgentSystem(llm_client)

        from src.data_loader import DataLoader
        loader = DataLoader()

        # Simulation State
        current_equity = 10000.0  # Initial portfolio capital
        current_weights = np.zeros(self.n_assets)  # Initial unallocated cash
        weights_records = []
        equity_records = []
        turnover_history = []
        l1_adjustments = []
        interventions_count = 0
        total_tc_paid = 0.0
        audit_logs = []

        # Record start baseline for API calls and token counters
        start_api_calls = llm_client.api_calls_count if llm_client else 0
        start_tokens = (
            (llm_client.prompt_tokens_used + llm_client.completion_tokens_used) if llm_client else 0
        )

        rebalance_set = set(rebalance_dates)
        full_returns_df = self.prices_df.pct_change()
        is_llm_strategy = strategy_name in {
            "SinglePrompt_LLM",
            "MultiAgent_NoGuardrail",
            "MultiAgent_With_CVaR_Guardrail",
        }

        # Iterate day by day through out-of-sample trading calendar
        for i, date in enumerate(trading_dates):
            # Check if today is a scheduled rebalance day
            if date in rebalance_set or i == 0:
                # Strictly point-in-time feature extraction (no look-ahead bias)
                features = (
                    loader.get_point_in_time_features(
                        prices_df=self.prices_df,
                        rebalance_date=date,
                        fundamentals=self.fundamentals,
                        news=self.news,
                        lookback_days=CONFIG.rolling_lookback_days,
                    )
                    if is_llm_strategy
                    else {}
                )

                proposed_weights_dict: Dict[str, float] = {}
                log_entry: Dict[str, Any] = {"date": str(date.date()), "strategy": strategy_name}

                # Strategy Decision Logic
                if strategy_name == "EqualWeight_1N":
                    proposed_weights_dict = eq_strat.allocate(date, full_returns_df)

                elif strategy_name == "Rolling_Markowitz_MVO":
                    proposed_weights_dict = mvo_strat.allocate(date, full_returns_df)

                elif strategy_name == "Rolling_MinVariance":
                    proposed_weights_dict = minvar_strat.allocate(date, full_returns_df)

                elif strategy_name == "Rolling_RiskParity":
                    proposed_weights_dict = riskparity_strat.allocate(date, full_returns_df)

                elif strategy_name == "SinglePrompt_LLM":
                    alloc = single_llm.propose_allocation(features, self.market_key)
                    proposed_weights_dict = alloc.get("weights", {})
                    log_entry["audit"] = alloc.get("audit_log", "")

                elif strategy_name == "MultiAgent_NoGuardrail":
                    alloc = multi_agent.propose_allocation(features, self.market_key)
                    proposed_weights_dict = alloc.get("weights", {})
                    log_entry["audit"] = alloc.get("audit_log", "")
                    log_entry["strategy_rationale"] = alloc.get("strategy_rationale", "")
                    log_entry["specialist_reports"] = alloc.get("specialist_reports", {})
                    log_entry["raw_llm_weights"] = proposed_weights_dict

                elif strategy_name == "MultiAgent_With_CVaR_Guardrail":
                    alloc = multi_agent.propose_allocation(features, self.market_key)
                    raw_weights_dict = alloc.get("weights", {})
                    log_entry["raw_llm_weights"] = raw_weights_dict
                    log_entry["audit"] = alloc.get("audit_log", "")
                    log_entry["strategy_rationale"] = alloc.get("strategy_rationale", "")
                    log_entry["top_overweight"] = alloc.get("top_overweight", [])
                    log_entry["top_underweight"] = alloc.get("top_underweight", [])
                    log_entry["specialist_reports"] = alloc.get("specialist_reports", {})

                    # Apply Deterministic Mathematical Risk Guardrail Projection
                    raw_vec = np.array([raw_weights_dict.get(t, 1.0 / self.n_assets) for t in self.tickers])
                    # Historical returns not needed directly; guardrail computes internally from price_data

                    guardrail_res: GuardrailResult = self.guardrail.project(
                        w_proposed=raw_vec,
                        asset_names=self.tickers,
                        price_data=self.prices_df.loc[:date],
                        benchmark_data=self.benchmark_series.loc[:date],
                        rebalance_date=date,
                    )

                    proposed_weights_dict = guardrail_res.weights_dict
                    if guardrail_res.intervened:
                        interventions_count += 1
                        l1_adjustments.append(guardrail_res.l1_adjustment)

                    log_entry["safe_weights"] = proposed_weights_dict
                    log_entry["intervened"] = guardrail_res.intervened
                    log_entry["l1_delta"] = guardrail_res.l1_adjustment
                    log_entry["violations"] = guardrail_res.violations
                    log_entry["regime"] = guardrail_res.regime
                    log_entry["cap_details"] = guardrail_res.cap_details
                    log_entry["solver_status"] = guardrail_res.solver_status
                    log_entry["annualized_volatility"] = guardrail_res.annualized_volatility
                    log_entry["cvar_95"] = guardrail_res.cvar_95

                else:
                    raise ValueError(f"Unknown strategy: {strategy_name}")

                # Format target weight vector
                target_weights = np.array([proposed_weights_dict.get(t, 0.0) for t in self.tickers])
                if np.sum(target_weights) > 0:
                    target_weights = target_weights / np.sum(target_weights)
                else:
                    target_weights = np.ones(self.n_assets) / self.n_assets

                # Compute Turnover and Deduct Transaction Cost (0.1% per trade)
                if i == 0 and np.all(current_weights == 0):
                    # Initial allocation: buying the portfolio from 100% cash
                    turnover = 1.0
                else:
                    turnover = float(np.sum(np.abs(target_weights - current_weights)))

                cost = current_equity * turnover * self.tc
                current_equity -= cost
                total_tc_paid += cost
                turnover_history.append(turnover)

                current_weights = target_weights.copy()
                audit_logs.append(log_entry)

            # Record portfolio weights at start of day
            weights_records.append(current_weights.copy())

            # Evolve equity over the trading day based on asset returns
            if i < len(trading_dates) - 1:
                next_date = trading_dates[i + 1]
                day_returns = (
                    self.prices_df.loc[next_date, self.tickers].to_numpy()
                    / self.prices_df.loc[date, self.tickers].to_numpy()
                ) - 1.0

                # Portfolio daily return
                port_day_return = float(np.dot(current_weights, day_returns))
                current_equity *= 1.0 + port_day_return

                # Asset weights drift with daily price moves: w_drifted_i = w_i * (1 + R_i) / (1 + R_port)
                drifted_weights = current_weights * (1.0 + day_returns)
                sum_drifted = np.sum(drifted_weights)
                if sum_drifted > 0:
                    current_weights = drifted_weights / sum_drifted

            equity_records.append(current_equity)

        equity_series = pd.Series(equity_records, index=trading_dates)
        weights_df = pd.DataFrame(weights_records, index=trading_dates, columns=self.tickers)
        daily_ret_series = equity_series.pct_change().fillna(0.0)

        running_max = equity_series.cummax()
        dd_series = (equity_series - running_max) / running_max

        # Token count metrics accurately calculated for this strategy run
        end_api_calls = llm_client.api_calls_count if llm_client else 0
        end_tokens = (
            (llm_client.prompt_tokens_used + llm_client.completion_tokens_used) if llm_client else 0
        )
        strat_api_calls = end_api_calls - start_api_calls
        strat_tokens = end_tokens - start_tokens

        metrics = compute_performance_metrics(
            equity_curve=equity_series,
            rf_annual=self.rf,
            turnover_history=turnover_history,
            total_tc=total_tc_paid,
            interventions=interventions_count,
            total_rebalances=len(rebalance_dates),
            l1_adjustments=l1_adjustments,
            strategy_name=strategy_name,
            market=self.market_key,
            api_calls=strat_api_calls,
            total_tokens=strat_tokens,
        )

        return BacktestResult(
            strategy_name=strategy_name,
            market=self.market_key,
            metrics=metrics,
            equity_curve=equity_series,
            drawdown_curve=dd_series,
            daily_returns=daily_ret_series,
            weights_history=weights_df,
            rebalance_dates=rebalance_dates,
            audit_logs=audit_logs,
        )


def compute_and_save_bootstrap_ci(
    results: List[BacktestResult],
    output_dir: Path,
    n_resamples: int = 1000,
    block_size: int = 5,
    seed: int = 42,
    rf_annual: float = CONFIG.risk_free_rate,
    trading_days: int = 252,
) -> Path:
    """Computes 95% block-bootstrap confidence intervals for Sharpe Ratio and Cumulative Return.

    Parameters:
    - results: List of BacktestResult objects across markets and strategies.
    - output_dir: Directory to save bootstrap_ci.csv.
    - n_resamples: Number of bootstrap iterations (default 1000).
    - block_size: Block size in trading days (default 5 days to preserve autocorrelation).
    - seed: Random seed for exact reproducibility.
    """
    rng = np.random.default_rng(seed)
    rows = []

    for res in results:
        daily_returns = res.equity_curve.pct_change().dropna().to_numpy()
        N = len(daily_returns)

        if N < block_size * 2:
            logger.warning(f"Not enough return observations ({N}) for block bootstrap on {res.strategy_name}.")
            continue

        # Extract moving blocks of length block_size
        M = N - block_size + 1
        blocks = np.array([daily_returns[i : i + block_size] for i in range(M)])
        k = int(np.ceil(N / block_size))
        years = max(N / trading_days, 1e-4)

        boot_sharpes = []
        boot_cum_rets = []

        for _ in range(n_resamples):
            rand_indices = rng.integers(0, M, size=k)
            resampled = blocks[rand_indices].flatten()[:N]

            # Cumulative Return
            cum_ret = float(np.prod(1.0 + resampled) - 1.0)
            boot_cum_rets.append(cum_ret)

            # CAGR
            if cum_ret > -1.0:
                cagr = float((1.0 + cum_ret) ** (1.0 / years) - 1.0)
            else:
                cagr = -1.0

            # Annualized Volatility and Sharpe Ratio
            ann_vol = float(np.std(resampled, ddof=1) * np.sqrt(trading_days)) if len(resampled) > 1 else 0.0
            if ann_vol > 1e-6:
                sharpe = (cagr - rf_annual) / ann_vol
            else:
                sharpe = 0.0

            boot_sharpes.append(sharpe)

        sharpe_ci_low = float(np.percentile(boot_sharpes, 2.5))
        sharpe_ci_high = float(np.percentile(boot_sharpes, 97.5))
        cum_ret_ci_low = float(np.percentile(boot_cum_rets, 2.5))
        cum_ret_ci_high = float(np.percentile(boot_cum_rets, 97.5))

        rows.append({
            "Market": res.market.upper(),
            "Strategy": res.strategy_name,
            "Metric": "Sharpe Ratio",
            "Point Estimate": round(res.metrics.sharpe_ratio, 3),
            "95% CI Lower": round(sharpe_ci_low, 3),
            "95% CI Upper": round(sharpe_ci_high, 3),
        })
        rows.append({
            "Market": res.market.upper(),
            "Strategy": res.strategy_name,
            "Metric": "Cumulative Return (%)",
            "Point Estimate": round(res.metrics.cumulative_return * 100.0, 2),
            "95% CI Lower": round(cum_ret_ci_low * 100.0, 2),
            "95% CI Upper": round(cum_ret_ci_high * 100.0, 2),
        })

    ci_df = pd.DataFrame(rows)
    out_path = output_dir / "bootstrap_ci.csv"
    ci_df.to_csv(out_path, index=False)
    logger.info(f"Saved 95% block-bootstrap confidence intervals to {out_path}")
    return out_path

