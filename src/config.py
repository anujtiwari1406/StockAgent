"""Configuration module for Portfolio Management pipeline.

Defines stock universes, date ranges, rebalance parameters, transaction costs,
and deterministic risk guardrail constraints for US and India markets.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = BASE_DIR / "cache" / "llm_responses"
OUTPUT_DIR = BASE_DIR / "output"

# Always load environment variables explicitly from project root .env
load_dotenv(dotenv_path=BASE_DIR / ".env", override=True)

# Global flag to enforce cache-only mode (no live LLM calls), configurable via .env
USE_CACHE_ONLY = os.getenv("USE_CACHE_ONLY", "true").strip().lower() in ("1", "true", "yes")

# Ensure runtime directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class MarketConfig(BaseModel):
    """Configuration for a specific market asset universe and benchmark."""
    name: str
    tickers: List[str]
    benchmark: str
    currency: str
    trading_days_per_year: int = 252


# Market Universes
# India: NIFTY 50 subset (10 liquid stocks across sectors)
INDIA_CONFIG = MarketConfig(
    name="India_NIFTY50",
    tickers=[
        "RELIANCE.NS",
        "TCS.NS",
        "HDFCBANK.NS",
        "INFY.NS",
        "ICICIBANK.NS",
        "HINDUNILVR.NS",
        "ITC.NS",
        "LT.NS",
        "SUNPHARMA.NS",
        "BHARTIARTL.NS",
    ],
    benchmark="^NSEI",
    currency="INR",
    trading_days_per_year=252,
)

# US: S&P 500 subset (10 liquid stocks across sectors)
US_CONFIG = MarketConfig(
    name="US_SP500",
    tickers=[
        "AAPL",
        "MSFT",
        "NVDA",
        "AMZN",
        "GOOGL",
        "META",
        "JPM",
        "JNJ",
        "PG",
        "XOM",
    ],
    benchmark="^GSPC",
    currency="USD",
    trading_days_per_year=252,
)

MARKETS: Dict[str, MarketConfig] = {
    "india": INDIA_CONFIG,
    "us": US_CONFIG,
}


def get_default_llm_provider() -> str:
    return os.getenv("LLM_PROVIDER", "gemini").lower()


def get_default_llm_api_key() -> str:
    return os.getenv("LLM_API_KEY", "") or os.getenv("GEMINI_API_KEY", "") or os.getenv("OPENAI_API_KEY", "")


def get_default_llm_model() -> str:
    provider = get_default_llm_provider()
    model = os.getenv("LLM_MODEL", "")
    if model:
        # Normalize deprecated model names
        if model in ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"]:
            return "gemini-3.5-flash-lite"
        return model
    return "gemini-3.5-flash-lite" if provider == "gemini" else "gpt-4o-mini"


class PipelineConfig(BaseModel):
    """Global configuration settings for backtesting and evaluation."""
    # Date Windows
    data_start_date: str = "2024-09-01"  # Provides >=60 trading days lookback before out-of-sample start
    backtest_start_date: str = "2025-01-01"
    backtest_end_date: str = "2026-10-31"

    # Execution & Rebalancing
    rebalance_freq_days: int = 10  # Bi-weekly (every 10 trading days)
    transaction_cost: float = 0.001  # 0.1% per trade (10 bps) on turnover
    risk_free_rate: float = 0.04  # 4% annualized risk-free rate

    # Lookback Windows
    rolling_lookback_days: int = 60  # 60-day rolling lookback for covariance / metrics

    # Risk Guardrail Constraints
    max_single_stock_weight: float = 0.20  # 20% maximum single-asset exposure
    min_single_stock_weight: float = 0.00  # Long-only (no shorting)
    max_annualized_volatility: float = 0.22  # 22% annualized volatility cap (dynamic minimum-variance feasibility)
    cvar_confidence_level: float = 0.95  # 95% CVaR (Expected Shortfall)
    max_cvar_threshold: float = 0.025  # Daily 95% CVaR threshold cap (2.5%)

    # LLM Settings
    llm_provider: str = Field(default_factory=get_default_llm_provider)
    llm_api_key: str = Field(default_factory=get_default_llm_api_key)
    llm_model: str = Field(default_factory=get_default_llm_model)


# Instantiate default config
CONFIG = PipelineConfig()
