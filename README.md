# Hybrid Neuro-Symbolic Multi-Agent Portfolio Management with Deterministic Risk Guardrails

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![IEEE Format](https://img.shields.io/badge/Publication-IEEE-00629B.svg)](https://www.ieee.org/)

A clean, modular, research-grade Python backtesting and evaluation pipeline accompanying the paper:
> **"Hybrid Neuro-Symbolic Multi-Agent Portfolio Management with Deterministic Risk Guardrails"**

---

## 1. Architecture Overview

This framework implements a **hybrid neuro-symbolic portfolio allocation system** that pairs large language model (LLM) qualitative reasoning agents with a deterministic mathematical risk guardrail.

```
                      +-----------------------------+
                      |   Point-in-Time Market      |
                      |   Data Slicing (No Leakage) |
                      +--------------+--------------+
                                     |
               +---------------------+---------------------+
               |                     |                     |
               v                     v                     v
     +-------------------+ +-------------------+ +-------------------+
     |  Technical Agent  | | Fundamental Agent | |  Sentiment Agent  |
     | (SMA, RSI, MACD,  | | (P/E, ROE, D/E,   | | (Headlines, Media |
     |  Realized Vol)    | |  Valuation)       | |  Tone, Narrative) |
     +---------+---------+ +---------+---------+ +---------+---------+
               |                     |                     |
               +---------------------+---------------------+
                                     |
                                     v
                       +---------------------------+
                       |     Coordinator Agent     |
                       |  (Synthesizes Arguments,  |
                       |   Cross-Agent Audit Log)  |
                       +-------------+-------------+
                                     |
                       Raw Weights w_llm (Sum = 1.0)
                                     |
                                     v
                  +-------------------------------------+
                  |   Deterministic Risk Guardrail      |
                  |   - SLSQP Euclidean Projection QP   |
                  |   - 20% Single-Stock Cap            |
                  |   - Long-Only (No Shorting)         |
                  |   - <= 18% Annualized Volatility    |
                  |   - <= 2.5% Daily 95% CVaR Cap      |
                  +------------------+------------------+
                                     |
                       Feasible Weights w_safe
                                     |
                                     v
                  +-------------------------------------+
                  |       Transaction Cost Engine       |
                  |      (0.1% = 10 bps on Turnover)    |
                  +------------------+------------------+
                                     |
                                     v
                  +-------------------------------------+
                  |   Equity Curve & Performance Stats  |
                  +-------------------------------------+
```

---

## 2. Deterministic Mathematical Risk Guardrail

While LLMs generate nuanced multi-factor market arguments, unconstrained neural outputs can violate risk mandates (e.g., overconcentration, excessive drawdown tail risk). The guardrail solves a convex Euclidean projection:

$$\min_{w \in \mathbb{R}^N} \frac{1}{2} \|w - w_{\text{llm}}\|_2^2$$

$$\text{subject to:}$$
1. **Fully Invested Budget:** $\sum_{i=1}^N w_i = 1.0$
2. **Box Bounds & Concentration Cap:** $0.0 \le w_i \le 0.20 \quad \forall i$
3. **Annualized Volatility Cap:** $\sigma_{\text{ann}}(w) = \sqrt{252 \cdot w^T \Sigma w} \le \sigma_{\max} \quad (18\%)$
4. **Historical 95% CVaR (Expected Shortfall) Cap:** $\text{CVaR}_{0.95}(w) \le \text{CVaR}_{\max} \quad (2.5\% \text{ daily})$

If $w_{\text{llm}}$ already satisfies all constraints, the guardrail leaves it unchanged ($L_1 \text{ adjustment} = 0.0$, $\text{intervened} = \text{False}$). If violated, the system deterministically projects to the nearest feasible point $w_{\text{safe}}$ and logs the intervention rate and adjustment magnitude.

---

## 3. Directory Layout

```
StockAgent/
├── .env.example              # Provider and model API configuration template
├── requirements.txt          # Python dependencies
├── main.py                   # CLI entrypoint for baseline & full evaluation
├── src/
│   ├── __init__.py
│   ├── config.py             # Market universes, date windows, constraints, costs
│   ├── data_loader.py        # yfinance downloader, local cache, point-in-time features
│   ├── baselines.py          # 1/N Equal Weight, Index Buy-and-Hold, Rolling MVO
│   ├── agents.py             # Technical, Fundamental, Sentiment, Coordinator, SinglePrompt
│   ├── risk_guardrail.py     # Deterministic Scipy SLSQP projection layer
│   ├── backtester.py         # Portfolio simulation, turnover, 0.1% fees, Sharpe, CVaR
│   └── plots.py              # 300-DPI publication charts and results summary CSV
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py      # Unit tests for guardrail, weights, MVO, lookahead bias
├── data/                     # Locally cached OHLCV CSVs and fundamental JSONs
├── cache/llm_responses/      # Persistent disk cache keyed by (market, date, model, role)
└── output/                   # 300-DPI IEEE figures and results_summary.csv
```

---

## 4. Evaluated Strategies & Ablations

1. **`EqualWeight_1N`**: Standard benchmark rebalancing to $w_i = 1/N$ every 10 trading days.
2. **`Index_BuyHold`**: 100% buy-and-hold passive benchmark (`^NSEI` for India, `^GSPC` for US).
3. **`Rolling_Markowitz_MVO`**: Classical rolling 60-day Mean-Variance Optimization maximizing Sharpe ratio subject to $0 \le w_i \le 0.20$ and $\sum w_i = 1.0$.
4. **`SinglePrompt_LLM`**: Monolithic single-call LLM prompt baseline.
5. **`MultiAgent_NoGuardrail`** *(Ablation)*: 4-agent collaborative system proposing raw unconstrained weights.
6. **`MultiAgent_With_CVaR_Guardrail`** *(Proposed)*: Hybrid neuro-symbolic multi-agent system combined with deterministic CVaR and volatility guardrail projection.

---

## 5. Quickstart & Usage

### 5.1 Installation
```bash
pip install -r requirements.txt
```

### 5.2 Environment Setup (Optional for Live LLM Calls)
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Configure your chosen provider (`gemini` or `openai`):
```env
LLM_PROVIDER=gemini
LLM_API_KEY=your_gemini_api_key_here
LLM_MODEL=gemini-2.5-flash
```
*Note: If no API key is set, the pipeline seamlessly switches to deterministic domain heuristic reasoning so all tests and baseline stages run out-of-the-box offline!*

### 5.3 Run Free Quantitative Baselines
Runs `EqualWeight_1N`, `Index_BuyHold`, and `Rolling_Markowitz_MVO` across both US and India markets (no API key required):
```bash
python main.py --stage baselines
```

### 5.4 Run Full Evaluation & Ablations
Runs all 6 strategies and ablations across both markets:
```bash
python main.py --stage full
```

### 5.5 Target a Single Market
```bash
python main.py --stage full --market us
python main.py --stage full --market india
```

### 5.6 Run Unit Tests
Verifies that all weights sum to 1.0, stay within $[0, 0.20]$, that the risk guardrail operates correctly, and that zero look-ahead bias is preserved:
```bash
python -m unittest tests/test_pipeline.py
```

---

## 6. Experimental Parameters

| Parameter | Value | Description |
|---|---|---|
| **Out-of-Sample Window** | `2025-01-01` to `2026-10-31` | Independent evaluation period |
| **Lookback History** | From `2024-09-01` | Sliced strictly point-in-time |
| **Rebalance Frequency** | Every 10 trading days | Bi-weekly (~46 rebalances) |
| **Transaction Cost** | `0.001` (0.10% / 10 bps) | Applied to weight turnover |
| **Risk-Free Rate** | `0.04` (4.0% annualized) | Baseline for Sharpe & Sortino |
| **Single Stock Cap** | `0.20` (20.0%) | Max concentration limit |
| **Volatility Cap** | `0.18` (18.0% annualized) | Guardrail volatility limit |
| **CVaR Threshold** | `0.025` (2.5% daily) | 95% Expected Shortfall cap |

---

## 7. Generated IEEE Research Artifacts

Running the pipeline outputs 300-DPI publication figures to `output/`:
- `output/equity_curves.png`: Cumulative returns of all strategies over time vs Benchmark.
- `output/drawdown_comparison.png`: Underwater drawdown dynamics over time.
- `output/ablation_sharpe_mdd.png`: Bar chart comparing Sharpe Ratio vs Maximum Drawdown.
- `output/results_summary.csv`: Full statistical table formatted for IEEE conference/journal publication.
