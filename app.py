"""
Stock Portfolio Analyzer
========================

A self-contained Streamlit app for exploring, analyzing, and optimizing a stock
portfolio. It requires no API keys -- all price history is generated as
reproducible synthetic data using a geometric Brownian motion model with
per-ticker drift/volatility and a shared market factor (so correlations are
realistic).

Sections:
  1. Market Overview   -- price charts, normalized performance, correlation heatmap
  2. Portfolio Builder -- set holdings, see allocation, value & risk/return stats
  3. Risk & Returns    -- drawdowns, rolling volatility, daily-return distribution
  4. Optimizer         -- efficient frontier via Monte-Carlo random portfolios
"""

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

st.set_page_config(
    page_title="Stock Portfolio Analyzer",
    page_icon="📈",
    layout="wide",
)

TRADING_DAYS = 252

# Fictional-but-plausible tickers with annualized drift and volatility. A
# shared market beta pulls them together so the correlation structure feels real.
UNIVERSE = {
    "AAPL": dict(name="Apex Apples",    drift=0.14, vol=0.26, beta=1.10, start=180),
    "MSFT": dict(name="Macrosoft",      drift=0.13, vol=0.23, beta=1.00, start=320),
    "GOOG": dict(name="Gaggle",         drift=0.12, vol=0.27, beta=1.05, start=140),
    "AMZN": dict(name="Amazonia",       drift=0.15, vol=0.31, beta=1.20, start=130),
    "TSLA": dict(name="Teslo Motors",   drift=0.20, vol=0.55, beta=1.60, start=240),
    "JPM":  dict(name="Jupiter Bank",   drift=0.09, vol=0.21, beta=0.95, start=150),
    "JNJ":  dict(name="Johnson Health", drift=0.07, vol=0.15, beta=0.55, start=160),
    "XOM":  dict(name="Exxam Energy",   drift=0.08, vol=0.24, beta=0.70, start=110),
    "PG":   dict(name="Proctor Goods",  drift=0.06, vol=0.14, beta=0.45, start=145),
    "NVDA": dict(name="Nvidium",        drift=0.28, vol=0.50, beta=1.70, start=450),
}

RISK_FREE = 0.04  # annualized risk-free rate used in Sharpe calculations


@st.cache_data(show_spinner=False)
def generate_prices(years: int, seed: int = 42) -> pd.DataFrame:
    """Generate correlated daily prices via geometric Brownian motion.

    Each ticker daily return = idiosyncratic shock + beta * a shared market
    shock, producing a realistic positive correlation structure.
    """
    rng = np.random.default_rng(seed)
    n_days = int(years * TRADING_DAYS)
    dt = 1.0 / TRADING_DAYS
    dates = pd.bdate_range(end=pd.Timestamp("2026-06-11"), periods=n_days)

    market_vol = 0.13
    market_shock = rng.normal(0, market_vol * np.sqrt(dt), size=n_days)

    prices = {}
    for ticker, cfg in UNIVERSE.items():
        mu, vol, beta, start = cfg["drift"], cfg["vol"], cfg["beta"], cfg["start"]
        idio_var = max(vol ** 2 - (beta * market_vol) ** 2, (0.05 * vol) ** 2)
        idio_shock = rng.normal(0, np.sqrt(idio_var * dt), size=n_days)
        log_ret = (mu - 0.5 * vol ** 2) * dt + beta * market_shock + idio_shock
        prices[ticker] = start * np.exp(np.cumsum(log_ret))

    return pd.DataFrame(prices, index=dates)


@st.cache_data(show_spinner=False)
def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()


def annualized_stats(returns: pd.Series):
    """Return (annual_return, annual_vol, sharpe) for a daily-return series."""
    ann_ret = returns.mean() * TRADING_DAYS
    ann_vol = returns.std() * np.sqrt(TRADING_DAYS)
    sharpe = (ann_ret - RISK_FREE) / ann_vol if ann_vol > 0 else 0.0
    return ann_ret, ann_vol, sharpe


def max_drawdown(equity: pd.Series) -> float:
    """Maximum peak-to-trough decline of an equity curve (negative pct)."""
    running_max = equity.cummax()
    return (equity / running_max - 1.0).min()


# ----------------------------- Sidebar controls ---------------------------- #

st.sidebar.title("📈 Portfolio Analyzer")
st.sidebar.caption("Synthetic data -- no API keys required.")

years = st.sidebar.slider("Years of history", 1, 10, 5)
seed = st.sidebar.number_input("Random seed", 1, 9999, 42, step=1,
                               help="Change to generate a different market scenario.")

prices = generate_prices(years, seed)
returns = compute_returns(prices)

st.sidebar.markdown("---")
st.sidebar.subheader("Holdings (shares)")
st.sidebar.caption("Set how many shares of each stock you own.")

default_holdings = {"AAPL": 50, "MSFT": 30, "NVDA": 10, "JPM": 40, "JNJ": 25}
holdings = {}
for ticker in UNIVERSE:
    label = ticker + " -- " + UNIVERSE[ticker]["name"]
    holdings[ticker] = st.sidebar.number_input(
        label,
        min_value=0, max_value=10_000,
        value=default_holdings.get(ticker, 0),
        step=5,
        key="hold_" + ticker,
    )

active = {t: q for t, q in holdings.items() if q > 0}
latest_prices = prices.iloc[-1]

if active:
    values = {t: q * latest_prices[t] for t, q in active.items()}
    total_value = sum(values.values())
    weights = {t: v / total_value for t, v in values.items()}
else:
    values, total_value, weights = {}, 0.0, {}


# ------------------------------- Page header ------------------------------- #

st.title("Stock Portfolio Analyzer")
st.markdown(
    "Explore a portfolio of synthetic stocks: track performance, measure risk, "
    "and find optimal allocations on the efficient frontier."
)

tab_overview, tab_portfolio, tab_risk, tab_opt = st.tabs(
    ["🌐 Market Overview", "💼 Portfolio", "⚠️ Risk & Returns", "🎯 Optimizer"]
)


# ---------------------------- Tab 1: Overview ------------------------------ #

with tab_overview:
    st.subheader("Market Overview")

    selected = st.multiselect(
        "Tickers to display",
        options=list(UNIVERSE.keys()),
        default=list(UNIVERSE.keys())[:5],
    )

    if not selected:
        st.info("Select at least one ticker to see charts.")
    else:
        normalize = st.checkbox("Normalize to 100 at start (compare growth)", value=True)

        sub = prices[selected]
        plot_df = (sub / sub.iloc[0] * 100) if normalize else sub
        y_title = "Indexed price (start = 100)" if normalize else "Price ($)"

        chart_df = plot_df.reset_index().melt(
            id_vars="index", var_name="Ticker", value_name="Value"
        ).rename(columns={"index": "Date"})

        line = (
            alt.Chart(chart_df)
            .mark_line()
            .encode(
                x=alt.X("Date:T", title=None),
                y=alt.Y("Value:Q", title=y_title, scale=alt.Scale(zero=False)),
                color=alt.Color("Ticker:N", legend=alt.Legend(orient="top")),
                tooltip=["Date:T", "Ticker:N", alt.Tooltip("Value:Q", format=".2f")],
            )
            .properties(height=380)
            .interactive()
        )
        st.altair_chart(line, use_container_width=True)

        st.markdown("#### Per-stock statistics")
        rows = []
        for t in selected:
            ann_ret, ann_vol, sharpe = annualized_stats(returns[t])
            total_ret = prices[t].iloc[-1] / prices[t].iloc[0] - 1
            rows.append({
                "Ticker": t,
                "Name": UNIVERSE[t]["name"],
                "Last price": latest_prices[t],
                "Total return": total_ret,
                "Annual return": ann_ret,
                "Annual vol": ann_vol,
                "Sharpe": sharpe,
            })
        stats_df = pd.DataFrame(rows).set_index("Ticker")
        st.dataframe(
            stats_df.style.format({
                "Last price": "${:,.2f}",
                "Total return": "{:+.1%}",
                "Annual return": "{:+.1%}",
                "Annual vol": "{:.1%}",
                "Sharpe": "{:.2f}",
            }),
            use_container_width=True,
        )

        st.markdown("#### Return correlation")
        corr = returns[selected].corr().round(2)
        corr_long = corr.reset_index().melt(
            id_vars="index", var_name="Ticker2", value_name="Correlation"
        ).rename(columns={"index": "Ticker1"})
        heat = (
            alt.Chart(corr_long)
            .mark_rect()
            .encode(
                x=alt.X("Ticker1:N", title=None),
                y=alt.Y("Ticker2:N", title=None),
                color=alt.Color("Correlation:Q",
                                scale=alt.Scale(scheme="redblue", domain=[-1, 1])),
                tooltip=["Ticker1", "Ticker2",
                         alt.Tooltip("Correlation:Q", format=".2f")],
            )
            .properties(height=300)
        )
        text = heat.mark_text(baseline="middle").encode(
            text=alt.Text("Correlation:Q", format=".2f"),
            color=alt.value("black"),
        )
        st.altair_chart(heat + text, use_container_width=True)


# ---------------------------- Tab 2: Portfolio ----------------------------- #

with tab_portfolio:
    st.subheader("Your Portfolio")

    if not active:
        st.warning("Set some share quantities in the sidebar to build a portfolio.")
    else:
        w = pd.Series(weights)
        port_returns = (returns[list(w.index)] * w).sum(axis=1)
        port_equity = (1 + port_returns).cumprod()
        port_equity = port_equity / port_equity.iloc[-1] * total_value

        ann_ret, ann_vol, sharpe = annualized_stats(port_returns)
        mdd = max_drawdown((1 + port_returns).cumprod())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total value", f"${total_value:,.0f}")
        c2.metric("Annual return", f"{ann_ret:+.1%}")
        c3.metric("Annual volatility", f"{ann_vol:.1%}")
        c4.metric("Sharpe ratio", f"{sharpe:.2f}")

        c5, c6, c7 = st.columns(3)
        c5.metric("Max drawdown", f"{mdd:.1%}")
        c6.metric("Positions", f"{len(active)}")
        best = max(weights, key=weights.get)
        c7.metric("Largest position", f"{best} ({weights[best]:.0%})")

        left, right = st.columns([1, 1])

        with left:
            st.markdown("#### Allocation")
            alloc_df = pd.DataFrame({
                "Ticker": list(values.keys()),
                "Value": list(values.values()),
                "Weight": [weights[t] for t in values],
            })
            pie = (
                alt.Chart(alloc_df)
                .mark_arc(innerRadius=60)
                .encode(
                    theta=alt.Theta("Value:Q"),
                    color=alt.Color("Ticker:N", legend=alt.Legend(orient="right")),
                    tooltip=["Ticker:N", alt.Tooltip("Value:Q", format="$,.0f"),
                             alt.Tooltip("Weight:Q", format=".1%")],
                )
                .properties(height=320)
            )
            st.altair_chart(pie, use_container_width=True)

        with right:
            st.markdown("#### Holdings detail")
            detail = pd.DataFrame({
                "Shares": pd.Series(active),
                "Price": latest_prices[list(active.keys())],
                "Value": pd.Series(values),
                "Weight": pd.Series(weights),
            })
            detail.index.name = "Ticker"
            st.dataframe(
                detail.style.format({
                    "Price": "${:,.2f}",
                    "Value": "${:,.0f}",
                    "Weight": "{:.1%}",
                }),
                use_container_width=True,
            )

        st.markdown("#### Portfolio value over time")
        eq_df = port_equity.reset_index()
        eq_df.columns = ["Date", "Value"]
        area = (
            alt.Chart(eq_df)
            .mark_area(opacity=0.4, line=True)
            .encode(
                x=alt.X("Date:T", title=None),
                y=alt.Y("Value:Q", title="Value ($)", scale=alt.Scale(zero=False)),
                tooltip=["Date:T", alt.Tooltip("Value:Q", format="$,.0f")],
            )
            .properties(height=320)
            .interactive()
        )
        st.altair_chart(area, use_container_width=True)


# --------------------------- Tab 3: Risk & Returns ------------------------- #

with tab_risk:
    st.subheader("Risk & Returns")

    if not active:
        st.warning("Build a portfolio in the sidebar to analyze its risk.")
    else:
        w = pd.Series(weights)
        port_returns = (returns[list(w.index)] * w).sum(axis=1)
        equity = (1 + port_returns).cumprod()

        st.markdown("#### Drawdown")
        running_max = equity.cummax()
        dd = (equity / running_max - 1.0)
        dd_df = dd.reset_index()
        dd_df.columns = ["Date", "Drawdown"]
        dd_chart = (
            alt.Chart(dd_df)
            .mark_area(color="#d62728", opacity=0.5, line=True)
            .encode(
                x=alt.X("Date:T", title=None),
                y=alt.Y("Drawdown:Q", title="Drawdown", axis=alt.Axis(format="%")),
                tooltip=["Date:T", alt.Tooltip("Drawdown:Q", format=".1%")],
            )
            .properties(height=260)
            .interactive()
        )
        st.altair_chart(dd_chart, use_container_width=True)

        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("#### Rolling 30-day volatility (annualized)")
            roll_vol = port_returns.rolling(30).std() * np.sqrt(TRADING_DAYS)
            rv_df = roll_vol.dropna().reset_index()
            rv_df.columns = ["Date", "Volatility"]
            rv_chart = (
                alt.Chart(rv_df)
                .mark_line(color="#ff7f0e")
                .encode(
                    x=alt.X("Date:T", title=None),
                    y=alt.Y("Volatility:Q", axis=alt.Axis(format="%")),
                    tooltip=["Date:T", alt.Tooltip("Volatility:Q", format=".1%")],
                )
                .properties(height=260)
                .interactive()
            )
            st.altair_chart(rv_chart, use_container_width=True)

        with col_b:
            st.markdown("#### Daily return distribution")
            hist_df = pd.DataFrame({"Return": port_returns.values})
            hist = (
                alt.Chart(hist_df)
                .mark_bar(color="#1f77b4")
                .encode(
                    x=alt.X("Return:Q", bin=alt.Bin(maxbins=50),
                            axis=alt.Axis(format="%"), title="Daily return"),
                    y=alt.Y("count()", title="Days"),
                    tooltip=[alt.Tooltip("count()", title="Days")],
                )
                .properties(height=260)
            )
            st.altair_chart(hist, use_container_width=True)

        st.markdown("#### Value at Risk (historical)")
        var95 = np.percentile(port_returns, 5)
        var99 = np.percentile(port_returns, 1)
        cvar95 = port_returns[port_returns <= var95].mean()
        v1, v2, v3 = st.columns(3)
        v1.metric("1-day VaR (95%)", f"{var95:.2%}",
                  help="On the worst 5% of days, losses exceed this.")
        v2.metric("1-day VaR (99%)", f"{var99:.2%}")
        v3.metric("1-day CVaR (95%)", f"{cvar95:.2%}",
                  help="Average loss on days worse than the 95% VaR.")
        st.caption(
            f"In dollar terms, a 95% VaR of {var95:.2%} on a "
            f"${total_value:,.0f} portfolio is about "
            f"**${abs(var95) * total_value:,.0f}** on a bad day."
        )


# ---------------------------- Tab 4: Optimizer ----------------------------- #

with tab_opt:
    st.subheader("Portfolio Optimizer")
    st.markdown(
        "Run a Monte-Carlo simulation of random portfolios over the selected "
        "stocks to trace the efficient frontier and find the max-Sharpe and "
        "minimum-volatility allocations."
    )

    opt_tickers = st.multiselect(
        "Stocks to include in optimization",
        options=list(UNIVERSE.keys()),
        default=list(active.keys()) or list(UNIVERSE.keys())[:5],
    )
    n_portfolios = st.slider("Number of random portfolios", 500, 20_000, 5_000, step=500)

    if len(opt_tickers) < 2:
        st.info("Select at least two stocks to run the optimizer.")
    else:
        rets = returns[opt_tickers]
        mean_daily = rets.mean().values
        cov_daily = rets.cov().values

        rng = np.random.default_rng(seed + 1)
        n = len(opt_tickers)
        W = rng.dirichlet(np.ones(n), size=n_portfolios)

        port_ret = (W @ mean_daily) * TRADING_DAYS
        port_var = np.einsum("ij,jk,ik->i", W, cov_daily, W) * TRADING_DAYS
        port_vol = np.sqrt(port_var)
        sharpe = (port_ret - RISK_FREE) / port_vol

        results = pd.DataFrame({
            "Return": port_ret,
            "Volatility": port_vol,
            "Sharpe": sharpe,
        })

        idx_max_sharpe = int(np.argmax(sharpe))
        idx_min_vol = int(np.argmin(port_vol))

        frontier = (
            alt.Chart(results.sample(min(len(results), 4000), random_state=0))
            .mark_circle(size=18, opacity=0.45)
            .encode(
                x=alt.X("Volatility:Q", title="Annual volatility",
                        axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
                y=alt.Y("Return:Q", title="Annual return",
                        axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
                color=alt.Color("Sharpe:Q", scale=alt.Scale(scheme="viridis"),
                                legend=alt.Legend(title="Sharpe")),
                tooltip=[alt.Tooltip("Return:Q", format=".1%"),
                         alt.Tooltip("Volatility:Q", format=".1%"),
                         alt.Tooltip("Sharpe:Q", format=".2f")],
            )
            .properties(height=420)
        )

        highlights = pd.DataFrame({
            "Volatility": [port_vol[idx_max_sharpe], port_vol[idx_min_vol]],
            "Return": [port_ret[idx_max_sharpe], port_ret[idx_min_vol]],
            "Label": ["Max Sharpe", "Min Volatility"],
        })
        marks = (
            alt.Chart(highlights)
            .mark_point(size=260, filled=True, shape="diamond")
            .encode(
                x="Volatility:Q",
                y="Return:Q",
                color=alt.Color("Label:N", scale=alt.Scale(
                    domain=["Max Sharpe", "Min Volatility"],
                    range=["#d62728", "#2ca02c"])),
                tooltip=["Label:N", alt.Tooltip("Return:Q", format=".1%"),
                         alt.Tooltip("Volatility:Q", format=".1%")],
            )
        )
        st.altair_chart(frontier + marks, use_container_width=True)

        st.markdown("#### Optimal allocations")
        oc1, oc2 = st.columns(2)

        def show_alloc(col, title, idx, color):
            with col:
                st.markdown(f"**{title}**")
                r, v, s = port_ret[idx], port_vol[idx], sharpe[idx]
                st.caption(f"Return {r:+.1%} - Vol {v:.1%} - Sharpe {s:.2f}")
                alloc = pd.DataFrame({
                    "Ticker": opt_tickers,
                    "Weight": W[idx],
                }).sort_values("Weight", ascending=False)
                bar = (
                    alt.Chart(alloc)
                    .mark_bar(color=color)
                    .encode(
                        x=alt.X("Weight:Q", axis=alt.Axis(format="%")),
                        y=alt.Y("Ticker:N", sort="-x", title=None),
                        tooltip=["Ticker:N", alt.Tooltip("Weight:Q", format=".1%")],
                    )
                    .properties(height=240)
                )
                st.altair_chart(bar, use_container_width=True)

        show_alloc(oc1, "🔴 Maximum Sharpe", idx_max_sharpe, "#d62728")
        show_alloc(oc2, "🟢 Minimum Volatility", idx_min_vol, "#2ca02c")

        st.caption(
            "Past (synthetic) performance does not guarantee future results. "
            "This tool is for education and illustration only."
        )
