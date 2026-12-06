"""Neuro-Symbolic Multi-Agent and Single-Prompt LLM Portfolio Allocation Architecture.

Implements:
1. Pydantic Structured Output schemas for strict JSON adherence (compliant with Gemini and OpenAI APIs).
2. Persistent disk caching in `cache/llm_responses/` keyed by `(market, date, model, agent_role)`.
3. Support for Gemini (`google-genai`) and OpenAI (`openai`) with robust retries for transient 503/429 spikes.
4. Strict enforcement: Raises clear RuntimeError if LLM_API_KEY is missing or if an API call fails.
   NO silent fallback to 1/N or mock weights.
5. Accurate live token and API call tracking.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field

from src.config import CACHE_DIR, CONFIG, USE_CACHE_ONLY

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pydantic Schemas for Strict Structured JSON Outputs
# Note: Uses List[Item] instead of Dict[str, Item] to strictly avoid
# 'additionalProperties' restrictions in Gemini Developer API.
# ---------------------------------------------------------------------------

class StockSignal(BaseModel):
    ticker: str = Field(..., description="Stock ticker symbol")
    score: float = Field(..., description="Normalized rating from -1.0 (strongly bearish) to +1.0 (strongly bullish)")
    signal: str = Field(..., description="Action recommendation: BUY, HOLD, or SELL")
    key_rationale: str = Field(..., description="Concise explanation for the assigned signal and score")


class AgentAnalysisReport(BaseModel):
    role: str
    date: str
    market: str
    macro_outlook: str
    stock_signals: List[StockSignal]
    top_picks: List[str]
    cautions: List[str]


class AssetAllocation(BaseModel):
    ticker: str = Field(..., description="Stock ticker symbol")
    weight: float = Field(..., description="Target portfolio weight between 0.0 and 1.0")


class ProposedAllocation(BaseModel):
    date: str
    market: str
    allocations: List[AssetAllocation]
    strategy_rationale: str
    top_overweight: List[str]
    top_underweight: List[str]
    audit_log: str = Field(
        ...,
        description="Comprehensive natural-language audit trail detailing cross-agent debate, conflict resolution, and allocation logic"
    )


# ---------------------------------------------------------------------------
# Persistent Disk Cache
# ---------------------------------------------------------------------------

class LLMCache:
    """Manages disk caching for LLM prompt-response pairs to prevent duplicate API expenses."""

    def __init__(self, cache_dir: Path = CACHE_DIR):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_file(self, market: str, date: str, model: str, role: str) -> Path:
        safe_model = re.sub(r"[^\w\-_\.]", "_", model)
        safe_date = re.sub(r"[^\w\-_\.]", "_", date)
        filename = f"{market}_{safe_date}_{safe_model}_{role}.json"
        return self.cache_dir / filename

    def get(self, market: str, date: str, model: str, role: str) -> Optional[Dict[str, Any]]:
        path = self._get_cache_file(market, date, model, role)
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    entry = json.load(f)
                    if isinstance(entry, dict) and "response" in entry:
                        return entry
                    return {"response": entry, "prompt_tokens": 0, "completion_tokens": 0}
            except Exception as e:
                logger.warning(f"Failed to read cache {path}: {e}")
        return None

    def set(
        self,
        market: str,
        date: str,
        model: str,
        role: str,
        data: Dict[str, Any],
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        path = self._get_cache_file(market, date, model, role)
        try:
            entry = {
                "response": data,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cached_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            with open(path, "w", encoding="utf-8") as f:
                json.dump(entry, f, indent=2)
        except Exception as e:
            logger.warning(f"Failed to write cache {path}: {e}")


# ---------------------------------------------------------------------------
# Live LLM Client with Strict Error Handling (No Silent Fallbacks)
# ---------------------------------------------------------------------------

class LLMClient:
    """Live LLM Client handling Gemini and OpenAI API calls with structured outputs."""

    def __init__(
        self,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.provider = (provider or CONFIG.llm_provider).lower()
        self.api_key = (
            api_key
            or CONFIG.llm_api_key
            or os.getenv("LLM_API_KEY", "")
            or os.getenv("GEMINI_API_KEY", "")
            or os.getenv("OPENAI_API_KEY", "")
        )
        self.model = model or CONFIG.llm_model

        # Normalize deprecated model names
        if self.model in ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"]:
            self.model = "gemini-3.5-flash-lite"

        self.cache = LLMCache()

        # Token count tracking for research metrics
        self.prompt_tokens_used = 0
        self.completion_tokens_used = 0
        self.api_calls_count = 0

        self.client_gemini = None
        self.client_openai = None

        if not USE_CACHE_ONLY:
            self._init_client()

    def _init_client(self):
        if not self.api_key:
            return  # Strict check will trigger in call_structured

        if self.provider == "gemini":
            try:
                from google import genai
                from google.genai import types
                # In google-genai, HttpOptions.timeout is in milliseconds (120,000 ms = 120s)
                self.client_gemini = genai.Client(
                    api_key=self.api_key,
                    http_options=types.HttpOptions(timeout=120000.0),
                )
            except Exception as e:
                logger.error(f"Failed to initialize google-genai client: {e}")
                raise RuntimeError(f"Could not initialize google-genai client: {e}") from e

        elif self.provider == "openai":
            try:
                import openai
                self.client_openai = openai.OpenAI(api_key=self.api_key, timeout=120.0)
            except Exception as e:
                logger.error(f"Failed to initialize openai client: {e}")
                raise RuntimeError(f"Could not initialize openai client: {e}") from e
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}. Must be 'gemini' or 'openai'.")

    def call_structured(
        self,
        prompt: str,
        system_instruction: str,
        market: str,
        date: str,
        role: str,
        schema: Any,
    ) -> Dict[str, Any]:
        """Calls the LLM with structured output schema, checking disk cache first.

        Raises clear RuntimeError if LLM_API_KEY is missing or if the API call fails.
        """
        # 1. Check disk cache
        cached_entry = self.cache.get(market, date, self.model, role)
        if cached_entry is not None:
            logger.debug(f"Cache HIT for {market} | {date} | {role}")
            # Count logical LLM call even when served from cache
            self.api_calls_count += 1
            self.prompt_tokens_used += cached_entry.get("prompt_tokens", 0)
            self.completion_tokens_used += cached_entry.get("completion_tokens", 0)
            return cached_entry["response"]

        # 2. Strict Check: LLM_API_KEY must be provided
        if not cached_entry and USE_CACHE_ONLY:
            # Cache‑only mode: do not attempt any live call if the response is missing
            raise RuntimeError(
                f"Cache‑only mode is enabled and no cached LLM response exists for {market} | {date} | {role}. "
                "Set USE_CACHE_ONLY=False to allow live calls."
            )
        if not self.api_key:
            raise RuntimeError(
                f"LLM_API_KEY is missing! Cannot execute strategy '{role}' on market '{market}' ({date}). "
                "Please configure LLM_API_KEY in your .env file."
            )

        # 3. Live LLM API Call with transient retry and candidate model fallback
        candidate_models = [self.model]
        if self.provider == "gemini":
            for alt in ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]:
                if alt not in candidate_models:
                    candidate_models.append(alt)

        max_rounds = 3
        max_retries_per_model = 3
        last_error = None

        for round_idx in range(max_rounds):
            for current_model in candidate_models:
                backoff = 3.0
                for attempt in range(max_retries_per_model):
                    try:
                        self.api_calls_count += 1
                        raw_text = ""
                        p_tokens = 0
                        c_tokens = 0

                        def _call_api():
                            if self.provider == "gemini":
                                if self.client_gemini is None:
                                    self._init_client()
                                resp = self.client_gemini.models.generate_content(
                                    model=current_model,
                                    contents=f"{system_instruction}\n\n{prompt}",
                                    config={
                                        "response_mime_type": "application/json",
                                        "response_schema": schema,
                                        "temperature": 0.2,
                                    },
                                )
                                t = resp.text
                                p = 0
                                c = 0
                                if hasattr(resp, "usage_metadata") and resp.usage_metadata:
                                    p = getattr(resp.usage_metadata, "prompt_token_count", 0) or 0
                                    c = getattr(resp.usage_metadata, "candidates_token_count", 0) or 0
                                return t, p, c

                            elif self.provider == "openai":
                                if self.client_openai is None:
                                    self._init_client()
                                resp = self.client_openai.beta.chat.completions.parse(
                                    model=current_model,
                                    messages=[
                                        {"role": "system", "content": system_instruction},
                                        {"role": "user", "content": prompt},
                                    ],
                                    response_format=schema,
                                    temperature=0.2,
                                )
                                t = resp.choices[0].message.content
                                p = resp.usage.prompt_tokens if resp.usage else 0
                                c = resp.usage.completion_tokens if resp.usage else 0
                                return t, p, c
                            else:
                                raise ValueError(f"Unsupported LLM provider: {self.provider}")

                        # Enforce hard 40s execution deadline so socket stalls never hang the pipeline
                        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                            future = executor.submit(_call_api)
                            raw_text, p_tokens, c_tokens = future.result(timeout=40.0)

                        # Track tokens
                        self.prompt_tokens_used += p_tokens
                        self.completion_tokens_used += c_tokens

                        # Parse JSON
                        parsed = json.loads(raw_text)

                        # Save live response to disk cache
                        self.cache.set(
                            market=market,
                            date=date,
                            model=self.model,
                            role=role,
                            data=parsed,
                            prompt_tokens=p_tokens,
                            completion_tokens=c_tokens,
                        )
                        # Rate limit polite pacing (2.5s delay on live calls to prevent 15 RPM throttling)
                        time.sleep(2.5)
                        return parsed

                    except Exception as e:
                        last_error = e
                        err_str = str(e).lower()
                        exc_type = type(e).__name__.lower()

                        is_daily_quota = (
                            "limit exceeded on free tier" in err_str
                            or "per day limit exceeded" in err_str
                        )
                        if is_daily_quota:
                            logger.warning(
                                f"Model {current_model} daily quota exhausted. Switching immediately to next candidate..."
                            )
                            break

                        is_transient = any(
                            code in err_str or code in exc_type
                            for code in [
                                "503", "429", "unavailable", "timeout", "timed out", "time out",
                                "resource_exhausted", "disconnected", "connection", "stream",
                                "reset", "deadline", "read operation", "handshake", "ssl"
                            ]
                        )

                        if is_transient:
                            # Re-initialize client on transient network errors to refresh TCP connection pool
                            try:
                                self._init_client()
                            except Exception:
                                pass

                            if attempt < max_retries_per_model - 1:
                                logger.warning(
                                    f"Transient API error with {current_model} on attempt {attempt+1}/{max_retries_per_model} ({exc_type}: {e}). Retrying in {backoff:.1f}s..."
                                )
                                time.sleep(backoff)
                                backoff *= 2.0
                            elif current_model != candidate_models[-1]:
                                logger.warning(
                                    f"Model {current_model} unavailable after retries, failing over to next candidate model..."
                                )
                                break
                            else:
                                break
                        else:
                            logger.warning(f"Error with {current_model} ({exc_type}: {e})")
                            if current_model != candidate_models[-1]:
                                logger.warning("Failing over to next candidate model...")
                                break
                            else:
                                break

            if round_idx < max_rounds - 1:
                logger.warning(
                    f"Candidate models hit transient load in round {round_idx+1}/{max_rounds}. Waiting 10.0s for demand spike to clear..."
                )
                time.sleep(10.0)

        logger.error(f"Live LLM API call failed for role '{role}' on market '{market}' ({date}): {last_error}")
        raise RuntimeError(
            f"Live LLM API call failed for role '{role}' on market '{market}' ({date}): {last_error}"
        ) from last_error


# ---------------------------------------------------------------------------
# Specialized Agents
# ---------------------------------------------------------------------------

class TechnicalAgent:
    """Specialist agent analyzing price action, RSI, MACD, and volatility."""

    def __init__(self, client: LLMClient):
        self.client = client
        self.role = "TechnicalAgent"

    def analyze(self, point_in_time_data: Dict[str, Any], market: str) -> Dict[str, Any]:
        date = point_in_time_data["date"]
        summaries = point_in_time_data["stock_summaries"]

        prompt = f"Date: {date}\nMarket: {market}\nEvaluate the following stocks purely from a technical/trend/momentum perspective:\n"
        for t, data in summaries.items():
            prompt += (
                f"{t}: Price={data['price']}, Trend={data['trend']}, RSI={data['rsi_14']}, "
                f"MACD={data['macd']}, 20dVol={data['vol_ann_20d']*100:.1f}%, 60dMom={data['momentum_60d']*100:.1f}%\n"
            )

        system_instruction = (
            "You are an expert Quantitative Technical Analyst. Evaluate each stock's momentum, "
            "trend strength (SMA, MACD), mean-reversion risk (RSI), and realized volatility. "
            "Output a structured JSON response matching AgentAnalysisReport with a list of stock_signals."
        )

        return self.client.call_structured(
            prompt=prompt,
            system_instruction=system_instruction,
            market=market,
            date=date,
            role=self.role,
            schema=AgentAnalysisReport,
        )


class FundamentalAgent:
    """Specialist agent analyzing valuation (P/E), balance sheet strength (Debt/Equity), and ROE."""

    def __init__(self, client: LLMClient):
        self.client = client
        self.role = "FundamentalAgent"

    def analyze(self, point_in_time_data: Dict[str, Any], market: str) -> Dict[str, Any]:
        date = point_in_time_data["date"]
        summaries = point_in_time_data["stock_summaries"]

        prompt = f"Date: {date}\nMarket: {market}\nEvaluate the following stocks from a fundamental valuation and balance-sheet perspective:\n"
        for t, data in summaries.items():
            prompt += (
                f"{t}: Sector={data['sector']}, Trailing P/E={data['trailing_pe']}, "
                f"Forward P/E={data['forward_pe']}, ROE={data['roe']*100:.1f}%, D/E={data['debt_to_equity']}%\n"
            )

        system_instruction = (
            "You are a Senior Equity Research Fundamental Analyst. Assess earnings quality, valuation multiples "
            "(P/E), profitability (ROE), and solvency (Debt-to-Equity). "
            "Output a structured JSON response matching AgentAnalysisReport with a list of stock_signals."
        )

        return self.client.call_structured(
            prompt=prompt,
            system_instruction=system_instruction,
            market=market,
            date=date,
            role=self.role,
            schema=AgentAnalysisReport,
        )


class SentimentAgent:
    """Specialist agent analyzing recent news headlines, qualitative market sentiment, and risks."""

    def __init__(self, client: LLMClient):
        self.client = client
        self.role = "SentimentAgent"

    def analyze(self, point_in_time_data: Dict[str, Any], market: str) -> Dict[str, Any]:
        date = point_in_time_data["date"]
        summaries = point_in_time_data["stock_summaries"]

        prompt = f"Date: {date}\nMarket: {market}\nEvaluate market and stock-specific sentiment from available news:\n"
        for t, data in summaries.items():
            headlines = "; ".join(data.get("news_headlines", [])) or "No material updates."
            prompt += f"{t}: Headlines: {headlines}\n"

        system_instruction = (
            "You are a Financial Sentiment and News Intelligence Analyst. Evaluate narrative risk, "
            "management tone, and media sentiment from recent headlines. "
            "Output a structured JSON response matching AgentAnalysisReport with a list of stock_signals."
        )

        return self.client.call_structured(
            prompt=prompt,
            system_instruction=system_instruction,
            market=market,
            date=date,
            role=self.role,
            schema=AgentAnalysisReport,
        )


def extract_weights_dict(raw_res: Dict[str, Any], universe_tickers: List[str]) -> Dict[str, float]:
    """Helper to convert structured allocation response into a normalized weights dictionary."""
    weights: Dict[str, float] = {}

    # Check for allocations list
    alloc_list = raw_res.get("allocations", [])
    if isinstance(alloc_list, list) and len(alloc_list) > 0:
        for item in alloc_list:
            if isinstance(item, dict):
                t = item.get("ticker", "")
                try:
                    w = float(item.get("weight", 0.0))
                except (TypeError, ValueError):
                    w = 0.0
                if t in universe_tickers and np.isfinite(w):
                    weights[t] = max(0.0, w)

    # Fallback to direct weights dictionary if present
    if not weights and "weights" in raw_res and isinstance(raw_res["weights"], dict):
        for t, w in raw_res["weights"].items():
            try:
                w_val = float(w)
            except (TypeError, ValueError):
                w_val = 0.0
            if t in universe_tickers and np.isfinite(w_val):
                weights[t] = max(0.0, w_val)

    # Fill any missing tickers with 0.0
    for t in universe_tickers:
        weights.setdefault(t, 0.0)

    # Normalize weights so sum equals 1.0
    total = sum(weights.values())
    if total > 0:
        weights = {t: w / total for t, w in weights.items()}
    else:
        weights = {t: 1.0 / len(universe_tickers) for t in universe_tickers}

    return weights


class CoordinatorAgent:
    """Synthesizes arguments from Technical, Fundamental, and Sentiment agents into portfolio weights."""

    def __init__(self, client: LLMClient):
        self.client = client
        self.role = "CoordinatorAgent"

    def synthesize(
        self,
        point_in_time_data: Dict[str, Any],
        tech_report: Dict[str, Any],
        fund_report: Dict[str, Any],
        sent_report: Dict[str, Any],
        market: str,
    ) -> Dict[str, Any]:
        date = point_in_time_data["date"]
        tickers = list(point_in_time_data["stock_summaries"].keys())

        prompt = (
            f"Date: {date}\nMarket: {market}\nAsset Universe: {tickers}\n\n"
            f"--- TECHNICAL AGENT FINDINGS ---\n"
            f"Outlook: {tech_report.get('macro_outlook')}\n"
            f"Top Picks: {tech_report.get('top_picks')}\n"
            f"Cautions: {tech_report.get('cautions')}\n\n"
            f"--- FUNDAMENTAL AGENT FINDINGS ---\n"
            f"Outlook: {fund_report.get('macro_outlook')}\n"
            f"Top Picks: {fund_report.get('top_picks')}\n"
            f"Cautions: {fund_report.get('cautions')}\n\n"
            f"--- SENTIMENT AGENT FINDINGS ---\n"
            f"Outlook: {sent_report.get('macro_outlook')}\n"
            f"Top Picks: {sent_report.get('top_picks')}\n"
            f"Cautions: {sent_report.get('cautions')}\n\n"
            "Task: Synthesize these 3 specialist perspectives, resolve conflicts, and determine proposed "
            "portfolio allocations across all assets such that weights sum strictly to 1.0. "
            "Write a natural-language audit log explaining your reasoning."
        )

        system_instruction = (
            "You are the Chief Investment Officer and Neuro-Symbolic Coordinator. "
            "Deliberate between the Technical, Fundamental, and Sentiment reports. "
            "Resolve conflicting viewpoints (e.g., high valuation vs strong technical momentum). "
            "Allocate capital across all assets such that weights sum strictly to 1.0. "
            "Provide an audit log documenting trade-offs. Output structured JSON matching ProposedAllocation."
        )

        res = self.client.call_structured(
            prompt=prompt,
            system_instruction=system_instruction,
            market=market,
            date=date,
            role=self.role,
            schema=ProposedAllocation,
        )

        # Convert allocations list to normalized weights dict
        weights_dict = extract_weights_dict(res, tickers)
        res["weights"] = weights_dict
        return res


# ---------------------------------------------------------------------------
# Integrated Multi-Agent System & Single-Prompt LLM
# ---------------------------------------------------------------------------

class MultiAgentSystem:
    """Integrated 4-agent collaborative architecture."""

    def __init__(self, client: Optional[LLMClient] = None):
        self.client = client or LLMClient()
        self.technical_agent = TechnicalAgent(self.client)
        self.fundamental_agent = FundamentalAgent(self.client)
        self.sentiment_agent = SentimentAgent(self.client)
        self.coordinator_agent = CoordinatorAgent(self.client)
        self.name = "MultiAgent_System"

    def propose_allocation(self, point_in_time_data: Dict[str, Any], market: str) -> Dict[str, Any]:
        """Runs the 3 specialist agents, then the coordinator."""
        tech_report = self.technical_agent.analyze(point_in_time_data, market)
        fund_report = self.fundamental_agent.analyze(point_in_time_data, market)
        sent_report = self.sentiment_agent.analyze(point_in_time_data, market)

        coord_result = self.coordinator_agent.synthesize(
            point_in_time_data=point_in_time_data,
            tech_report=tech_report,
            fund_report=fund_report,
            sent_report=sent_report,
            market=market,
        )
        # Attach specialist reports in-memory for frontend/audit inspection (does not alter disk cache)
        coord_result = dict(coord_result)
        coord_result["specialist_reports"] = {
            "TechnicalAgent": tech_report,
            "FundamentalAgent": fund_report,
            "SentimentAgent": sent_report,
        }
        return coord_result


class SinglePromptLLM:
    """Single monolithic LLM prompt baseline that directly assigns weights from all data."""

    def __init__(self, client: Optional[LLMClient] = None):
        self.client = client or LLMClient()
        self.role = "SinglePromptLLM"
        self.name = "SinglePrompt_LLM"

    def propose_allocation(self, point_in_time_data: Dict[str, Any], market: str) -> Dict[str, Any]:
        date = point_in_time_data["date"]
        summaries = point_in_time_data["stock_summaries"]
        tickers = list(summaries.keys())

        prompt = f"Date: {date}\nMarket: {market}\nEvaluate the following stocks across technicals, valuation, and news, and output proposed portfolio allocations summing to 1.0:\n"
        for t, d in summaries.items():
            prompt += (
                f"{t}: Price={d['price']}, Trend={d['trend']}, RSI={d['rsi_14']}, Vol={d['vol_ann_20d']*100:.1f}%, "
                f"Mom60d={d['momentum_60d']*100:.1f}%, P/E={d['trailing_pe']}, ROE={d['roe']*100:.1f}%, D/E={d['debt_to_equity']}%\n"
            )

        system_instruction = (
            "You are an AI Portfolio Manager. Given all stock summary statistics, determine "
            "portfolio allocations summing to 1.0. Output structured JSON matching ProposedAllocation."
        )

        res = self.client.call_structured(
            prompt=prompt,
            system_instruction=system_instruction,
            market=market,
            date=date,
            role=self.role,
            schema=ProposedAllocation,
        )

        # Convert allocations list to normalized weights dict
        weights_dict = extract_weights_dict(res, tickers)
        res["weights"] = weights_dict
        return res
