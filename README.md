# 📈 Stock Portfolio Analyzer

A self-contained [Streamlit](https://streamlit.io) app for exploring, analyzing,
and optimizing a stock portfolio — **no API keys, accounts, or internet access
required**. All price history is generated as reproducible synthetic data using a
geometric Brownian motion model with a shared market factor, so correlations and
risk/return relationships behave realistically.

## Features

The app is organized into four sections:

### 🌐 Market Overview
- Interactive price charts for a universe of 10 synthetic stocks
- Optional normalization to compare growth from a common base
- Per-stock statistics: total return, annualized return, volatility, Sharpe ratio
- Return-correlation heatmap

### 💼 Portfolio
- Build a portfolio by entering share quantities in the sidebar
- Key metrics: total value, annualized return/volatility, Sharpe, max drawdown
- Allocation donut chart and detailed holdings table
- Portfolio value over time

### ⚠️ Risk & Returns
- Drawdown curve (peak-to-trough declines)
- Rolling 30-day annualized volatility
- Daily-return distribution histogram
- Historical Value at Risk (VaR) and Conditional VaR (CVaR), in % and dollars

### 🎯 Optimizer
- Monte-Carlo simulation of thousands of random portfolios
- Efficient-frontier scatter colored by Sharpe ratio
- Highlights the **maximum-Sharpe** and **minimum-volatility** allocations
- Bar charts of the optimal weights

## How the data works

There are no external data sources. `generate_prices()` simulates each stock as:

```
daily log-return = (drift - 0.5*vol^2)*dt  +  beta * market_shock  +  idiosyncratic_shock
```

The shared `market_shock` term (scaled by each stock's `beta`) creates realistic
positive correlations, while the idiosyncratic term gives each stock its own
character. Everything is seeded, so a given **seed** + **years** combination
always reproduces the same market. Change the seed in the sidebar to explore a
different scenario.

## Running locally

```bash
# 1. (optional) create a virtual environment
python -m venv .venv && source .venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt

# 3. launch the app
streamlit run app.py
```

Then open the URL Streamlit prints (default: http://localhost:8501).

## Project structure

```
stock-portfolio-analyzer/
├── app.py            # the Streamlit application
├── requirements.txt  # Python dependencies
└── README.md         # this file
```

## Notes & disclaimer

This tool uses **synthetic data** for education and illustration only. It is not
financial advice, and the simulated performance does not represent any real
security. The modeling assumptions (normally-distributed returns, constant
drift/volatility) are deliberately simple.
