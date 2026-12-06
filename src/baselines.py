"""Quantitative Baseline Strategies for Portfolio Management.

Implements standard benchmark and quantitative portfolio allocation baselines:
1. 1/N Equal-Weight Portfolio (rebalanced every rebalance interval)
2. Index Buy-and-Hold (tracks benchmark index: ^NSEI or ^GSPC)
3. Rolling Markowitz Mean-Variance Optimization (MVO) using SLSQP
   with 60-day rolling lookback, long-only bounds (0 <= w_i <= 0.20),
   and sum(w) == 1.0.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from scipy.optimize import minimize

logger = logging.getLogger(__name__)


class EqualWeightStrategy:
    """1/N Equal-Weight baseline strategy."""

    def __init__(self, tickers: List[str]):
        self.tickers = tickers
        self.n = len(tickers)
        self.name = "EqualWeight_1N"

    def allocate(self, rebalance_date: pd.Timestamp, returns_history: pd.DataFrame) -> Dict[str, float]:
        """Returns 1/N allocation across all tickers."""
        w = 1.0 / self.n
        return {ticker: w for ticker in self.tickers}


class RollingMarkowitzMVO:
    """Rolling Markowitz Mean-Variance Optimization (MVO) strategy.

    Maximizes the Sharpe ratio over a rolling lookback window of daily returns:
        max_w (mu.T @ w - rf) / sqrt(w.T @ Sigma @ w)
    subject to:
        sum(w_i) = 1.0
        0.0 <= w_i <= max_stock_weight (e.g. 0.20)
    """

    def __init__(
        self,
        tickers: List[str],
        lookback_days: int = 60,
        risk_free_rate: float = 0.04,
        max_stock_weight: float = 0.20,
        min_stock_weight: float = 0.00,
        trading_days: int = 252,
    ):
        self.tickers = tickers
        self.lookback_days = lookback_days
        self.rf = risk_free_rate
        self.max_weight = max_stock_weight
        self.min_weight = min_stock_weight
        self.trading_days = trading_days
        self.name = "Rolling_Markowitz_MVO"

    def allocate(
        self,
        rebalance_date: pd.Timestamp,
        returns_history: pd.DataFrame,
    ) -> Dict[str, float]:
        """Computes optimal MVO weights using strictly point-in-time returns up to rebalance_date."""
        n = len(self.tickers)

        # Slice returns strictly up to rebalance_date
        past_returns = returns_history.loc[:rebalance_date, self.tickers].dropna()
        if len(past_returns) < min(20, self.lookback_days):
            # Not enough data: fallback to equal weight
            return {ticker: 1.0 / n for ticker in self.tickers}

        # Take the most recent lookback_days
        window_returns = past_returns.tail(self.lookback_days)

        # Compute sample annualized mean returns and covariance matrix
        mean_daily = window_returns.mean().to_numpy()
        cov_daily = window_returns.cov().to_numpy()

        # Regularize covariance matrix slightly for numerical stability
        cov_daily = cov_daily + np.eye(n) * 1e-6

        mean_ann = mean_daily * self.trading_days
        cov_ann = cov_daily * self.trading_days

        rf = self.rf

        # Objective: Negative Sharpe Ratio
        def neg_sharpe(w: np.ndarray) -> float:
            port_ret = float(np.dot(w, mean_ann))
            port_vol = float(np.sqrt(np.dot(w.T, np.dot(cov_ann, w))))
            if port_vol < 1e-6:
                return 1e6
            return -(port_ret - rf) / port_vol

        # Constraints & bounds
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
        bounds = [(self.min_weight, self.max_weight) for _ in range(n)]
        w0 = np.ones(n) / n

        res = minimize(
            fun=neg_sharpe,
            x0=w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 300, "ftol": 1e-7, "disp": False},
        )

        if res.success and not np.any(np.isnan(res.x)):
            weights = res.x
        else:
            # Fallback: Minimum Variance Portfolio
            def min_var(w: np.ndarray) -> float:
                return float(np.dot(w.T, np.dot(cov_ann, w)))

            res_mv = minimize(
                fun=min_var,
                x0=w0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 200, "ftol": 1e-6, "disp": False},
            )
            weights = res_mv.x if res_mv.success else w0

        # Enforce exact bounds and normalize sum to 1.0
        weights = np.clip(weights, self.min_weight, self.max_weight)
        w_sum = float(np.sum(weights))
        weights = (weights / w_sum) if w_sum > 0 else (np.ones(n) / n)

        return {self.tickers[i]: float(weights[i]) for i in range(n)}


class RollingMinVariance:
    """Rolling Minimum-Variance Portfolio baseline strategy.

    Minimizes portfolio variance over a 60-day rolling lookback:
        min_w w.T @ Sigma @ w
    subject to:
        sum(w_i) = 1.0
        0.0 <= w_i <= max_stock_weight (0.20)
    """

    def __init__(
        self,
        tickers: List[str],
        lookback_days: int = 60,
        max_stock_weight: float = 0.20,
        min_stock_weight: float = 0.00,
        trading_days: int = 252,
    ):
        self.tickers = tickers
        self.lookback_days = lookback_days
        self.max_weight = max_stock_weight
        self.min_weight = min_stock_weight
        self.trading_days = trading_days
        self.name = "Rolling_MinVariance"

    def allocate(
        self,
        rebalance_date: pd.Timestamp,
        returns_history: pd.DataFrame,
    ) -> Dict[str, float]:
        """Computes point-in-time minimum variance weights up to rebalance_date."""
        n = len(self.tickers)
        past_returns = returns_history.loc[:rebalance_date, self.tickers].dropna()
        if len(past_returns) < min(20, self.lookback_days):
            return {ticker: 1.0 / n for ticker in self.tickers}

        window_returns = past_returns.tail(self.lookback_days)
        cov_daily = window_returns.cov().to_numpy() + np.eye(n) * 1e-6
        cov_ann = cov_daily * self.trading_days

        def min_var(w: np.ndarray) -> float:
            return float(np.dot(w.T, np.dot(cov_ann, w)))

        def grad_min_var(w: np.ndarray) -> np.ndarray:
            return 2.0 * np.dot(cov_ann, w)

        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
        bounds = [(self.min_weight, self.max_weight) for _ in range(n)]
        w0 = np.ones(n) / n

        res = minimize(
            fun=min_var,
            x0=w0,
            jac=grad_min_var,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 300, "ftol": 1e-7, "disp": False},
        )

        weights = res.x if res.success and not np.any(np.isnan(res.x)) else w0
        weights = np.clip(weights, self.min_weight, self.max_weight)
        w_sum = float(np.sum(weights))
        weights = (weights / w_sum) if w_sum > 0 else (np.ones(n) / n)

        return {self.tickers[i]: float(weights[i]) for i in range(n)}


class RollingRiskParity:
    """Rolling Equal Risk Contribution (ERC) / Risk Parity baseline strategy.

    Each asset contributes equally to the total portfolio variance:
        min_w sum_{i=1}^n (w_i * (Sigma @ w)_i - w.T @ Sigma @ w / n)^2
    subject to:
        sum(w_i) = 1.0
        0.0 <= w_i <= max_stock_weight (0.20)
    """

    def __init__(
        self,
        tickers: List[str],
        lookback_days: int = 60,
        max_stock_weight: float = 0.20,
        min_stock_weight: float = 0.00,
        trading_days: int = 252,
    ):
        self.tickers = tickers
        self.lookback_days = lookback_days
        self.max_weight = max_stock_weight
        self.min_weight = min_stock_weight
        self.trading_days = trading_days
        self.name = "Rolling_RiskParity"

    def allocate(
        self,
        rebalance_date: pd.Timestamp,
        returns_history: pd.DataFrame,
    ) -> Dict[str, float]:
        """Computes point-in-time risk parity (ERC) weights up to rebalance_date."""
        n = len(self.tickers)
        past_returns = returns_history.loc[:rebalance_date, self.tickers].dropna()
        if len(past_returns) < min(20, self.lookback_days):
            return {ticker: 1.0 / n for ticker in self.tickers}

        window_returns = past_returns.tail(self.lookback_days)
        cov_daily = window_returns.cov().to_numpy() + np.eye(n) * 1e-6
        cov_ann = cov_daily * self.trading_days

        def erc_objective(w: np.ndarray) -> float:
            port_var = float(np.dot(w.T, np.dot(cov_ann, w)))
            if port_var < 1e-12:
                return 0.0
            target_rc = port_var / n
            marginal_contrib = np.dot(cov_ann, w)
            risk_contrib = w * marginal_contrib
            diff = risk_contrib - target_rc
            return float(np.sum(diff ** 2))

        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
        bounds = [(self.min_weight, self.max_weight) for _ in range(n)]

        # Initial point: inverse-volatility weights
        vols = np.sqrt(np.maximum(np.diag(cov_ann), 1e-8))
        inv_vols = 1.0 / vols
        w0 = np.clip(inv_vols / np.sum(inv_vols), self.min_weight, self.max_weight)
        w0 = w0 / np.sum(w0)

        res = minimize(
            fun=erc_objective,
            x0=w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 300, "ftol": 1e-8, "disp": False},
        )

        weights = res.x if res.success and not np.any(np.isnan(res.x)) else w0
        weights = np.clip(weights, self.min_weight, self.max_weight)
        w_sum = float(np.sum(weights))
        weights = (weights / w_sum) if w_sum > 0 else (np.ones(n) / n)

        return {self.tickers[i]: float(weights[i]) for i in range(n)}

