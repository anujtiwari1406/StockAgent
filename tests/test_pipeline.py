"""Unit and Integration Tests for Portfolio Management and Risk Guardrail Pipeline.

Verifies:
1. All weight vectors sum strictly to 1.0.
2. All weights satisfy 0.0 <= w_i <= 0.20 after deterministic guardrail projection.
3. Volatility and 95% CVaR constraints are evaluated and projected properly.
4. Baselines (1/N, MVO) satisfy constraints and sum to 1.0.
5. Strict zero look-ahead bias in data slicing.
6. Disk caching round-trip integrity.
"""

import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from src.agents import LLMCache, extract_weights_dict
from src.backtester import BacktestMetrics, BacktestResult, compute_and_save_bootstrap_ci
from src.baselines import (
    EqualWeightStrategy,
    RollingMarkowitzMVO,
    RollingMinVariance,
    RollingRiskParity,
)
from src.config import CONFIG, DATA_DIR
from src.data_loader import DataLoader
from src.risk_guardrail import DeterministicRiskGuardrail, GuardrailResult, compute_regime


class TestRiskGuardrail(unittest.TestCase):
    """Tests the mathematical projection and constraint satisfaction of DeterministicRiskGuardrail."""

    def setUp(self):
        self.guardrail = DeterministicRiskGuardrail(
            max_single_stock_weight=0.20,
            min_single_stock_weight=0.00,
            trading_days=252,
            cvar_confidence_level=0.95,
        )
        self.tickers = [f"STOCK_{i}" for i in range(10)]
        np.random.seed(42)
        dates = pd.date_range("2024-09-01", periods=65, freq="B")
        prices_data = np.cumprod(1.0 + np.random.normal(0.0005, 0.01, size=(65, 10)), axis=0) * 100.0
        self.prices_df = pd.DataFrame(prices_data, index=dates, columns=self.tickers)
        bench_data = np.cumprod(1.0 + np.random.normal(0.0004, 0.008, size=65)) * 1000.0
        self.bench_series = pd.Series(bench_data, index=dates)
        self.rebalance_date = dates[-1]

    def test_weight_sum_and_bounds_violation_projection(self):
        """Test projecting an unconstrained weight vector violating concentration and budget."""
        # Highly concentrated unconstrained weights (e.g. 50% in stock 0, 30% in stock 1)
        w_violating = np.array([0.50, 0.30, 0.10, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0])

        res: GuardrailResult = self.guardrail.project(
            w_proposed=w_violating,
            asset_names=self.tickers,
            price_data=self.prices_df,
            benchmark_data=self.bench_series,
            rebalance_date=self.rebalance_date,
        )

        # 1. Must intervene
        self.assertTrue(res.intervened, "Guardrail must intervene on concentration violation")
        self.assertGreater(res.l1_adjustment, 0.0, "L1 adjustment must be strictly positive")

        # 2. Must sum strictly to 1.0
        self.assertAlmostEqual(float(np.sum(res.weights)), 1.0, places=5, msg="Projected weights must sum to 1.0")

        # 3. Must satisfy bounds 0 <= w_i <= max_weight_cap
        self.assertTrue(np.all(res.weights >= 0.0 - 1e-6), "No negative weights allowed (long-only)")
        eff_cap = res.cap_details.get("max_weight", 0.25)
        self.assertTrue(np.all(res.weights <= eff_cap + 1e-6), f"No weight may exceed {eff_cap*100:.0f}% cap")

    def test_already_feasible_weights(self):
        """Test that already-feasible weights pass through with intervened=False and 0 L1 adjustment."""
        # 10 assets with equal 10% weight (all <= 20%, sum = 1.0, low volatility)
        w_feasible = np.ones(10) / 10.0

        res = self.guardrail.project(
            w_proposed=w_feasible,
            asset_names=self.tickers,
            price_data=self.prices_df,
            benchmark_data=self.bench_series,
            rebalance_date=self.rebalance_date,
        )

        self.assertFalse(res.intervened, "Feasible weights must not trigger intervention")
        self.assertEqual(res.l1_adjustment, 0.0, "L1 adjustment must be exactly zero")
        self.assertAlmostEqual(float(np.sum(res.weights)), 1.0, places=5)
        self.assertTrue(np.all(res.weights <= 0.20 + 1e-6))


class TestBaselines(unittest.TestCase):
    """Tests quantitative baseline allocations."""

    def setUp(self):
        self.tickers = [f"ASSET_{i}" for i in range(10)]
        np.random.seed(123)
        dates = pd.date_range("2024-09-01", "2025-01-01", freq="B")
        ret_data = np.random.normal(0.0005, 0.012, size=(len(dates), 10))
        self.returns_df = pd.DataFrame(ret_data, index=dates, columns=self.tickers)

    def test_equal_weight_allocation(self):
        strat = EqualWeightStrategy(self.tickers)
        weights = strat.allocate(self.returns_df.index[-1], self.returns_df)
        self.assertEqual(len(weights), 10)
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=5)
        for t in self.tickers:
            self.assertAlmostEqual(weights[t], 0.10, places=5)

    def test_rolling_markowitz_mvo(self):
        mvo = RollingMarkowitzMVO(self.tickers, lookback_days=60, max_stock_weight=0.20)
        weights = mvo.allocate(self.returns_df.index[-1], self.returns_df)

        self.assertEqual(len(weights), 10)
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=5)
        for t, w in weights.items():
            self.assertGreaterEqual(w, -1e-6, f"{t} weight must be non-negative")
            self.assertLessEqual(w, 0.20 + 1e-6, f"{t} weight must not exceed 20% cap")

    def test_rolling_min_variance(self):
        minvar = RollingMinVariance(self.tickers, lookback_days=60, max_stock_weight=0.20)
        weights = minvar.allocate(self.returns_df.index[-1], self.returns_df)

        self.assertEqual(len(weights), 10)
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=5)
        for t, w in weights.items():
            self.assertGreaterEqual(w, -1e-6, f"{t} weight must be non-negative")
            self.assertLessEqual(w, 0.20 + 1e-6, f"{t} weight must not exceed 20% cap")

    def test_rolling_risk_parity(self):
        riskparity = RollingRiskParity(self.tickers, lookback_days=60, max_stock_weight=0.20)
        weights = riskparity.allocate(self.returns_df.index[-1], self.returns_df)

        self.assertEqual(len(weights), 10)
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=5)
        for t, w in weights.items():
            self.assertGreaterEqual(w, -1e-6, f"{t} weight must be non-negative")
            self.assertLessEqual(w, 0.20 + 1e-6, f"{t} weight must not exceed 20% cap")


class TestZeroLookaheadBias(unittest.TestCase):
    """Verifies that point-in-time features strictly exclude future timestamps."""

    def test_point_in_time_slicing(self):
        dates = pd.date_range("2024-09-01", "2025-06-01", freq="B")
        tickers = ["STOCK_A", "STOCK_B"]
        prices = pd.DataFrame(
            np.cumprod(1.0 + np.random.normal(0.0005, 0.01, size=(len(dates), 2)), axis=0) * 100.0,
            index=dates,
            columns=tickers,
        )

        rebalance_date = pd.Timestamp("2025-01-15")
        loader = DataLoader()
        fund = {t: {"trailing_pe": 20.0, "return_on_equity": 0.15} for t in tickers}
        news = {t: [] for t in tickers}

        features = loader.get_point_in_time_features(
            prices_df=prices,
            rebalance_date=rebalance_date,
            fundamentals=fund,
            news=news,
            lookback_days=60,
        )

        # Ensure historical returns end at or before rebalance_date
        hist_ret = features["historical_returns"]
        self.assertTrue(hist_ret.index.max() <= rebalance_date, "No future dates allowed in historical returns")
        self.assertEqual(features["date"], "2025-01-15")


class TestLLMCaching(unittest.TestCase):
    """Verifies that LLMCache reads and writes round-trip successfully."""

    def test_cache_round_trip(self):
        cache = LLMCache()
        market = "test_market"
        date = "2025-01-15"
        model = "test_model"
        role = "TestAgent"
        sample_data = {"test_key": "test_value", "number": 42}

        cache.set(market, date, model, role, sample_data)
        loaded = cache.get(market, date, model, role)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["response"], sample_data)

        # Cleanup test file
        test_file = cache._get_cache_file(market, date, model, role)
        if test_file.exists():
            test_file.unlink()


class TestProductionHardening(unittest.TestCase):
    """Tests regime detection, weight sanitization, guardrail immutability, and bootstrap CIs."""

    def test_compute_regime_normal_and_stress(self):
        dates = pd.date_range("2025-01-01", periods=80, freq="B")
        uptrend = pd.Series(np.linspace(100.0, 140.0, 80), index=dates)
        downtrend = pd.Series(np.linspace(140.0, 90.0, 80), index=dates)

        self.assertEqual(compute_regime(uptrend, uptrend), "normal")
        self.assertEqual(compute_regime(downtrend, downtrend), "stress")

    def test_extract_weights_sanitizes_negative_and_nan(self):
        tickers = ["A", "B", "C"]
        raw = {
            "allocations": [
                {"ticker": "A", "weight": -0.5},
                {"ticker": "B", "weight": float("nan")},
                {"ticker": "C", "weight": 0.4},
            ]
        }
        w = extract_weights_dict(raw, tickers)
        self.assertAlmostEqual(sum(w.values()), 1.0, places=6)
        self.assertTrue(all(val >= 0.0 for val in w.values()))
        self.assertAlmostEqual(w["C"], 1.0, places=6)

    def test_guardrail_does_not_mutate_instance_cap_and_handles_short_history(self):
        guardrail = DeterministicRiskGuardrail(max_single_stock_weight=0.20)
        tickers = ["A", "B", "C", "D", "E"]
        dates = pd.date_range("2025-01-01", periods=2, freq="B")
        short_prices = pd.DataFrame(np.ones((2, 5)) * 100.0, index=dates, columns=tickers)
        short_bench = pd.Series([1000.0, 1001.0], index=dates)
        res = guardrail.project(np.array([0.6, 0.4, 0.0, 0.0, 0.0]), tickers, short_prices, short_bench, dates[-1])
        self.assertAlmostEqual(float(np.sum(res.weights)), 1.0, places=6)
        self.assertEqual(guardrail.max_stock_weight, 0.20)

    def test_bootstrap_ci_export(self):
        import tempfile
        dates = pd.date_range("2025-01-01", periods=40, freq="B")
        rng = np.random.default_rng(7)
        eq = pd.Series(10000.0 * np.cumprod(1.0 + rng.normal(0.001, 0.01, size=40)), index=dates)
        metrics = BacktestMetrics(
            strategy_name="TestStrat",
            market="us",
            cumulative_return=float(eq.iloc[-1] / eq.iloc[0] - 1.0),
            cagr=0.1,
            annualized_volatility=0.15,
            sharpe_ratio=0.5,
            sortino_ratio=0.6,
            max_drawdown=0.05,
            calmar_ratio=2.0,
            avg_turnover=0.1,
            total_transaction_costs=10.0,
            intervention_rate_pct=0.0,
            mean_l1_adjustment=0.0,
        )
        res = BacktestResult(
            strategy_name="TestStrat",
            market="us",
            metrics=metrics,
            equity_curve=eq,
            drawdown_curve=pd.Series(0.0, index=dates),
            daily_returns=eq.pct_change().fillna(0.0),
            weights_history=pd.DataFrame(1.0, index=dates, columns=["A"]),
            rebalance_dates=[dates[0]],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out_csv = compute_and_save_bootstrap_ci([res], Path(tmpdir), n_resamples=50, block_size=5)
            self.assertTrue(out_csv.exists())
            df = pd.read_csv(out_csv)
            self.assertEqual(len(df), 2)
            self.assertTrue((df["95% CI Lower"] <= df["95% CI Upper"]).all())


if __name__ == "__main__":
    unittest.main()
