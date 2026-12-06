"""Deterministic Risk Guardrail Layer with Regime‑aware Caps.

Implements a projection of LLM‑proposed portfolio weights onto a convex feasible set
that respects long‑only, fully‑invested, concentration, volatility and CVaR limits.
The caps are market‑calibrated and regime‑aware using only data up to the rebalance
date (zero look‑ahead).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

logger = logging.getLogger(__name__)


@dataclass
class GuardrailResult:
    """Output summary of the deterministic risk guardrail projection."""

    weights: np.ndarray
    weights_dict: Dict[str, float]
    intervened: bool
    l1_adjustment: float
    annualized_volatility: float
    cvar_95: float
    violations: List[str] = field(default_factory=list)
    solver_status: str = "optimal"
    regime: str = ""
    cap_details: Dict[str, float] = field(default_factory=dict)


def compute_annualized_volatility(weights: np.ndarray, cov_matrix: np.ndarray, trading_days: int = 252) -> float:
    variance = float(np.dot(weights.T, np.dot(cov_matrix, weights)))
    variance = max(variance, 1e-12)
    return float(np.sqrt(trading_days * variance))


def compute_historical_cvar(weights: np.ndarray, returns_matrix: np.ndarray, alpha: float = 0.95) -> float:
    port_returns = np.dot(returns_matrix, weights)
    losses = -port_returns
    var_threshold = np.percentile(losses, alpha * 100.0)
    tail_losses = losses[losses >= var_threshold]
    if len(tail_losses) == 0:
        return float(var_threshold)
    return float(np.mean(tail_losses))


def compute_minimum_variance_portfolio(
    cov_matrix: np.ndarray,
    returns_matrix: np.ndarray,
    min_weight: float = 0.0,
    max_weight: float = 0.20,
    alpha: float = 0.95,
    trading_days: int = 252,
) -> Tuple[np.ndarray, float, float]:
    n_assets = cov_matrix.shape[0]
    bounds = [(min_weight, max_weight) for _ in range(n_assets)]
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    w0 = np.ones(n_assets) / n_assets

    def min_var_obj(w: np.ndarray) -> float:
        return float(np.dot(w.T, np.dot(cov_matrix, w)))

    res = minimize(
        fun=min_var_obj,
        x0=w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 200, "ftol": 1e-7, "disp": False},
    )

    w_minvar = res.x if res.success and not np.any(np.isnan(res.x)) else w0
    w_minvar = np.clip(w_minvar, min_weight, max_weight)
    w_minvar = w_minvar / np.sum(w_minvar)
    min_vol = compute_annualized_volatility(w_minvar, cov_matrix, trading_days)
    min_cvar = compute_historical_cvar(w_minvar, returns_matrix, alpha)
    return w_minvar, min_vol, min_cvar


def compute_regime(
    price_series: pd.Series,
    benchmark_series: pd.Series,
) -> str:
    """Determine market regime using only historic data.

    * Stress / Bear regime if 20‑day SMA < 60‑day SMA **or** 20‑day realised vol > 1.15 * 60‑day vol.
    * Normal / Bull otherwise.
    """
    # SMA
    sma20 = price_series.rolling(window=20, min_periods=20).mean().iloc[-1]
    sma60 = price_series.rolling(window=60, min_periods=60).mean().iloc[-1]
    # realised vol (std of daily returns)
    daily_ret = price_series.pct_change().dropna()
    vol20 = daily_ret.rolling(window=20, min_periods=20).std().iloc[-1]
    vol60 = daily_ret.rolling(window=60, min_periods=60).std().iloc[-1]
    if pd.isna(sma20) or pd.isna(sma60) or pd.isna(vol20) or pd.isna(vol60):
        return "normal"
    if (sma20 < sma60) or (vol20 > 1.15 * vol60):
        return "stress"
    return "normal"


def benchmark_cvar(benchmark_returns: pd.Series, window: int = 60, alpha: float = 0.95) -> float:
    """Historical 95 % CVaR of the benchmark over the trailing *window* days."""
    returns = benchmark_returns.tail(window)
    if len(returns) == 0:
        return 0.0
    losses = -returns
    var_thr = np.percentile(losses, alpha * 100.0)
    tail = losses[losses >= var_thr]
    if len(tail) == 0:
        return float(var_thr)
    return float(np.mean(tail))


class DeterministicRiskGuardrail:
    """Risk guardrail that adapts caps per market and regime.

    Parameters are default caps; they are overridden dynamically inside `project`.
    """

    def __init__(
        self,
        max_single_stock_weight: float = 0.20,
        min_single_stock_weight: float = 0.0,
        trading_days: int = 252,
        tolerance: float = 1e-4,
        cvar_confidence_level: float = 0.95,
    ):
        self.max_stock_weight = max_single_stock_weight
        self.min_stock_weight = min_single_stock_weight
        self.trading_days = trading_days
        self.tol = tolerance
        self.cvar_confidence_level = cvar_confidence_level

    def evaluate_constraints(
        self,
        weights: np.ndarray,
        cov_matrix: np.ndarray,
        returns_matrix: np.ndarray,
        eff_vol_cap: float,
        eff_cvar_cap: float,
        max_stock_weight: float | None = None,
    ) -> Tuple[bool, List[str], float, float]:
        effective_max_weight = self.max_stock_weight if max_stock_weight is None else max_stock_weight
        violations: List[str] = []
        # 1. Fully invested
        sum_w = float(np.sum(weights))
        if abs(sum_w - 1.0) > self.tol:
            violations.append(f"Budget constraint violated: sum(w) = {sum_w:.4f} != 1.0")
        # 2. Bounds
        for i, w_i in enumerate(weights):
            if w_i < self.min_stock_weight - self.tol:
                violations.append(f"Shorting constraint violated: asset {i} weight {w_i:.4f} < {self.min_stock_weight}")
            if w_i > effective_max_weight + self.tol:
                violations.append(f"Concentration cap violated: asset {i} weight {w_i:.4f} > {effective_max_weight:.2f}")
        # 3. Volatility
        ann_vol = compute_annualized_volatility(weights, cov_matrix, self.trading_days)
        if ann_vol > eff_vol_cap + self.tol:
            violations.append(f"Volatility cap violated: {ann_vol*100:.2f}% > {eff_vol_cap*100:.2f}%")
        # 4. CVaR
        cvar_val = compute_historical_cvar(weights, returns_matrix, self.cvar_confidence_level)
        if cvar_val > eff_cvar_cap + self.tol:
            violations.append(f"CVaR({self.cvar_confidence_level*100:.0f}%) cap violated: {cvar_val*100:.2f}% > {eff_cvar_cap*100:.2f}%")
        return (len(violations) == 0), violations, ann_vol, cvar_val

    def project(
        self,
        w_proposed: np.ndarray,
        asset_names: List[str],
        price_data: pd.DataFrame,
        benchmark_data: pd.Series,
        rebalance_date: pd.Timestamp,
    ) -> GuardrailResult:
        """Project `w_proposed` onto the feasible set using regime‑aware caps.

        * `price_data` – DataFrame indexed by date with columns for each ticker containing
          daily close prices.
        * `benchmark_data` – Series of benchmark close prices indexed by date.
        * `rebalance_date` – The date for which the projection is performed (exclusive of
          any future information).
        """
        # Slice data up to rebalance_date (inclusive) – zero look‑ahead
        price_slice = price_data.loc[:rebalance_date]
        bench_slice = benchmark_data.loc[:rebalance_date]

        # Align assets order
        aligned_returns = price_slice[asset_names].pct_change().dropna()
        n_assets = len(asset_names)
        if len(aligned_returns) < 2:
            w_eq = np.ones(n_assets) / n_assets
            return GuardrailResult(
                weights=w_eq,
                weights_dict={asset: float(w_eq[i]) for i, asset in enumerate(asset_names)},
                intervened=True,
                l1_adjustment=float(np.sum(np.abs(w_eq - np.asarray(w_proposed, dtype=float)))),
                annualized_volatility=0.0,
                cvar_95=0.0,
                violations=["Insufficient return history (<2 observations); defaulted to 1/N"],
                solver_status="insufficient_history_equal_weight",
                regime="normal",
                cap_details={"vol_cap": 0.20, "cvar_cap": 0.025, "max_weight": self.max_stock_weight},
            )

        R = aligned_returns.to_numpy()
        cov = aligned_returns.cov().to_numpy()

        # Regime detection (stress vs normal) using benchmark time series up to rebalance_date
        regime = compute_regime(bench_slice, bench_slice)

        # Minimum‑variance reference for feasibility floor
        w_minvar, min_vol, min_cvar = compute_minimum_variance_portfolio(
            cov_matrix=cov,
            returns_matrix=R,
            min_weight=self.min_stock_weight,
            max_weight=self.max_stock_weight,
            alpha=self.cvar_confidence_level,
            trading_days=self.trading_days,
        )

        # Benchmark CVaR for caps
        bench_cvar = benchmark_cvar(bench_slice.pct_change().dropna(), window=60, alpha=self.cvar_confidence_level)

        # Determine caps based on regime
        if regime == "stress":
            max_weight_cap = min(0.15, self.max_stock_weight)
            vol_cap = max(min_vol * 1.10, 0.08)
            cvar_cap = max(min_cvar * 1.05, bench_cvar * 0.90)
        else:  # normal / bull
            max_weight_cap = max(0.25, self.max_stock_weight)
            vol_cap = max(min_vol * 1.05, 0.20)  # keep feasible, not too tight
            cvar_cap = max(min_cvar * 1.05, bench_cvar * 1.25)

        # Ensure caps are never below a safety floor
        vol_cap = max(vol_cap, min_vol * 1.05, 0.05)
        cvar_cap = max(cvar_cap, min_cvar * 1.05, 0.001)

        # Effective caps for evaluation (thread-safe: no instance state mutation)
        eff_vol_cap = vol_cap
        eff_cvar_cap = cvar_cap

        # Check feasibility of raw proposal
        w_raw = np.nan_to_num(np.array(w_proposed, dtype=float), nan=0.0, posinf=1.0, neginf=0.0)
        is_feasible, violations, raw_vol, raw_cvar = self.evaluate_constraints(
            w_raw, cov, R, eff_vol_cap, eff_cvar_cap, max_stock_weight=max_weight_cap
        )

        if is_feasible:
            clean_weights = np.clip(w_raw, self.min_stock_weight, max_weight_cap)
            clean_weights = clean_weights / np.sum(clean_weights)
            return GuardrailResult(
                weights=clean_weights,
                weights_dict={asset: float(clean_weights[i]) for i, asset in enumerate(asset_names)},
                intervened=False,
                l1_adjustment=0.0,
                annualized_volatility=raw_vol,
                cvar_95=raw_cvar,
                violations=[],
                solver_status="feasible_no_intervention",
                regime=regime,
                cap_details={"vol_cap": eff_vol_cap, "cvar_cap": eff_cvar_cap, "max_weight": max_weight_cap},
            )

        # Projection via SLSQP
        def objective(w: np.ndarray) -> float:
            diff = w - w_raw
            return 0.5 * float(np.dot(diff, diff))

        def grad_obj(w: np.ndarray) -> np.ndarray:
            return w - w_raw

        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "ineq", "fun": lambda w: eff_vol_cap - compute_annualized_volatility(w, cov, self.trading_days)},
            {"type": "ineq", "fun": lambda w: eff_cvar_cap - compute_historical_cvar(w, R, self.cvar_confidence_level)},
        ]
        bounds = [(self.min_stock_weight, max_weight_cap) for _ in range(n_assets)]
        w0 = np.clip(w_raw, self.min_stock_weight, max_weight_cap)
        if np.sum(w0) > 0:
            w0 = w0 / np.sum(w0)
        else:
            w0 = w_minvar.copy()

        res = minimize(
            fun=objective,
            x0=w0,
            jac=grad_obj,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 500, "ftol": 1e-7, "disp": False},
        )

        if res.success and not np.any(np.isnan(res.x)):
            w_safe = res.x
            solver_status = "optimal"
        else:
            # fallback to min‑var
            res_retry = minimize(
                fun=objective,
                x0=w_minvar,
                jac=grad_obj,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 500, "ftol": 1e-6, "disp": False},
            )
            if res_retry.success and not np.any(np.isnan(res_retry.x)):
                w_safe = res_retry.x
                solver_status = "optimal_from_minvar"
            else:
                w_safe = w_minvar
                solver_status = "projected_to_minvar"

        w_safe = np.clip(w_safe, self.min_stock_weight, max_weight_cap)
        w_sum = float(np.sum(w_safe))
        w_safe = (w_safe / w_sum) if w_sum > 0 else (np.ones(n_assets) / n_assets)
        l1_delta = float(np.sum(np.abs(w_safe - w_raw)))
        final_vol = compute_annualized_volatility(w_safe, cov, self.trading_days)
        final_cvar = compute_historical_cvar(w_safe, R, self.cvar_confidence_level)

        return GuardrailResult(
            weights=w_safe,
            weights_dict={asset: float(w_safe[i]) for i, asset in enumerate(asset_names)},
            intervened=True,
            l1_adjustment=l1_delta,
            annualized_volatility=final_vol,
            cvar_95=final_cvar,
            violations=violations,
            solver_status=solver_status,
            regime=regime,
            cap_details={"vol_cap": eff_vol_cap, "cvar_cap": eff_cvar_cap, "max_weight": max_weight_cap},
        )
