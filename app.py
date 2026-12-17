
import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go
from urllib.parse import quote
from datetime import datetime

# ==========================================
# UPSTOX STOCK MARKET ANALYSIS ASSISTANT
# SIGNALS ONLY - NO AUTOMATIC ORDERS
# ==========================================

st.set_page_config(
    page_title="Upstox AI Trading Assistant",
    page_icon="📈",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: white;
}
[data-testid="stMetric"] {
    background: #172338;
    padding: 12px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

st.title("📈 UPSTOX AI TRADING ASSISTANT")
st.caption("Market Analysis | Intraday | Delivery | Risk Management")

# ==========================================
# SESSION STATE
# ==========================================

defaults = {
    "analysis_df": None,
    "analysis_result": None,
    "journal": []
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ==========================================
# SIDEBAR SETTINGS
# ==========================================

st.sidebar.header("⚙️ Trading Settings")

token = st.sidebar.text_input(
    "Upstox Access Token",
    type="password"
)

stock_name = st.sidebar.text_input(
    "Stock Name",
    value="SBIN"
).upper().strip()

instrument_key = st.sidebar.text_input(
    "Instrument Key",
    value="NSE_EQ|INE062A01020"
).strip()

timeframe = st.sidebar.selectbox(
    "Timeframe",
    ["1", "3", "5", "15", "30"],
    index=2
)

capital = st.sidebar.number_input(
    "Trading Capital ₹",
    min_value=1000,
    max_value=10000000,
    value=5000,
    step=1000
)

risk_percent = st.sidebar.slider(
    "Planned Risk %",
    min_value=0.25,
    max_value=2.0,
    value=0.5,
    step=0.25
)

st.sidebar.info(
    "यह ऐप Analysis और Signals देगा। "
    "कोई वास्तविक Order अपने आप नहीं भेजेगा।"
)

# ==========================================
# API HELPERS
# ==========================================

def api_headers(access_token):
    return {
        "Accept": "application/json",
        "Authorization": f"Bearer {access_token}"
    }


def get_candles(access_token, key, interval):

    encoded_key = quote(key, safe="")

    url = (
        "https://api.upstox.com/v3/"
        f"historical-candle/intraday/{encoded_key}/"
        f"minutes/{interval}"
    )

    response = requests.get(
        url,
        headers=api_headers(access_token),
        timeout=20
    )

    response.raise_for_status()

    result = response.json()

    if result.get("status") != "success":
        raise ValueError(str(result))

    candles = result.get(
        "data", {}
    ).get("candles", [])

    if not candles:
        raise ValueError("Market Data नहीं मिला।")

    df = pd.DataFrame(
        candles,
        columns=[
            "time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "oi"
        ]
    )

    df["time"] = pd.to_datetime(
        df["time"],
        errors="coerce"
    )

    for col in [
        "open", "high", "low", "close", "volume"
    ]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(
        subset=["time", "open", "high", "low", "close"]
    )

    return (
        df.sort_values("time")
        .drop_duplicates(subset=["time"])
        .reset_index(drop=True)
    )


# ==========================================
# TECHNICAL INDICATORS
# ==========================================

def calculate_indicators(df):

    df = df.copy()

    # EMA 9 AND EMA 20

    df["EMA_9"] = df["close"].ewm(
        span=9,
        adjust=False
    ).mean()

    df["EMA_20"] = df["close"].ewm(
        span=20,
        adjust=False
    ).mean()

    # VWAP

    df["session_date"] = df["time"].dt.date

    typical_price = (
        df["high"] + df["low"] + df["close"]
    ) / 3

    price_volume = (
        typical_price * df["volume"]
    )

    cumulative_pv = price_volume.groupby(
        df["session_date"]
    ).cumsum()

    cumulative_volume = df["volume"].groupby(
        df["session_date"]
    ).cumsum()

    df["VWAP"] = (
        cumulative_pv /
        cumulative_volume.replace(0, np.nan)
    )

    # RSI

    delta = df["close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["RSI"] = 100 - (100 / (1 + rs))

    df.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "RSI"
    ] = 100

    df.loc[
        (avg_gain == 0) & (avg_loss > 0),
        "RSI"
    ] = 0

    df["RSI"] = df["RSI"].fillna(50)

    # TRUE RANGE

    previous_close = df["close"].shift(1)

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    # ATR

    df["ATR"] = tr.ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean()

    # PLUS DI / MINUS DI

    up_move = df["high"].diff()
    down_move = -df["low"].diff()

    plus_dm = pd.Series(
        np.where(
            (up_move > down_move) & (up_move > 0),
            up_move,
            0
        ),
        index=df.index
    )

    minus_dm = pd.Series(
        np.where(
            (down_move > up_move) & (down_move > 0),
            down_move,
            0
        ),
        index=df.index
    )

    plus_smoothed = plus_dm.ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean()

    minus_smoothed = minus_dm.ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean()

    df["PLUS_DI"] = (
        100 * plus_smoothed /
        df["ATR"].replace(0, np.nan)
    )

    df["MINUS_DI"] = (
        100 * minus_smoothed /
        df["ATR"].replace(0, np.nan)
    )

    df["PLUS_DI"] = df["PLUS_DI"].fillna(0)
    df["MINUS_DI"] = df["MINUS_DI"].fillna(0)

    # ADX

    di_sum = (
        df["PLUS_DI"] + df["MINUS_DI"]
    ).replace(0, np.nan)

    dx = (
        100 *
        (df["PLUS_DI"] - df["MINUS_DI"]).abs()
        / di_sum
    )

    df["ADX"] = dx.ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean().fillna(0)

    # VOLUME AVERAGE

    df["VOL_AVG"] = df["volume"].rolling(
        20,
        min_periods=5
    ).mean()

    # SUPPORT / RESISTANCE
    # Previous candles only

    df["SUPPORT"] = df["low"].shift(1).rolling(
        20,
        min_periods=5
    ).min()

    df["RESISTANCE"] = df["high"].shift(1).rolling(
        20,
        min_periods=5
    ).max()

    return df


# ==========================================
# SIGNAL ENGINE
# ==========================================

def generate_signal(df):

    # Use previous candle to reduce incomplete-candle signals
    last = df.iloc[-2]

    values = [
        last["close"],
        last["EMA_9"],
        last["EMA_20"],
        last["VWAP"],
        last["RSI"],
        last["ADX"],
        last["ATR"],
        last["PLUS_DI"],
        last["MINUS_DI"]
    ]

    if not np.isfinite(values).all():
        raise ValueError(
            "Indicators तैयार नहीं हैं। "
            "और Market Candles की जरूरत है।"
        )

    price = float(last["close"])
    ema9 = float(last["EMA_9"])
    ema20 = float(last["EMA_20"])
    vwap = float(last["VWAP"])
    rsi = float(last["RSI"])
    adx = float(last["ADX"])
    atr = float(last["ATR"])

    plus_di = float(last["PLUS_DI"])
    minus_di = float(last["MINUS_DI"])

    volume_ok = (
        pd.notna(last["VOL_AVG"])
        and last["volume"] > last["VOL_AVG"]
    )

    bullish = (
        ema9 > ema20
        and price > vwap
        and plus_di > minus_di
        and rsi > 50
        and adx >= 20
        and volume_ok
    )

    bearish = (
        ema9 < ema20
        and price < vwap
        and minus_di > plus_di
        and rsi < 50
        and adx >= 20
        and volume_ok
    )

    if bullish:

        signal = "BUY"
        entry = price
        sl = entry - (1.5 * atr)
        target = entry + (3 * atr)

    elif bearish:

        signal = "SELL"
        entry = price
        sl = entry + (1.5 * atr)
        target = entry - (3 * atr)

    else:

        signal = "NO TRADE"
        entry = price
        sl = None
        target = None

    return {
        "signal": signal,
        "entry": entry,
        "sl": sl,
        "target": target,
        "ema9": ema9,
        "ema20": ema20,
        "vwap": vwap,
        "rsi": rsi,
        "adx": adx,
        "plus_di": plus_di,
        "minus_di": minus_di,
        "atr": atr,
        "support": last["SUPPORT"],
        "resistance": last["RESISTANCE"],
        "signal_time": last["time"]
    }


# ==========================================
# ANALYSIS SECTION
# ==========================================

st.header("📊 STOCK MARKET ANALYSIS")

if st.button(
    "🔍 ANALYZE STOCK",
    type="primary",
    use_container_width=True
):

    if not token:
        st.error("Upstox Access Token डालें।")

    elif not instrument_key:
        st.error("Instrument Key डालें।")

    else:

        try:

            with st.spinner("Market Analysis हो रहा है..."):

                raw_df = get_candles(
                    token,
                    instrument_key,
                    timeframe
                )

                if len(raw_df) < 35:
                    raise ValueError(
                        "कम से कम 35 candles चाहिए।"
                    )

                indicator_df = calculate_indicators(
                    raw_df
                )

                result = generate_signal(
                    indicator_df
                )

                st.session_state.analysis_df = indicator_df
                st.session_state.analysis_result = result
                st.session_state.analysis_stock = stock_name

            st.success("Analysis Complete")

        except Exception as e:

            st.error(f"Analysis Error: {e}")


# ==========================================
# DISPLAY RESULTS
# ==========================================

if st.session_state.analysis_result is not None:

    r = st.session_state.analysis_result
    df = st.session_state.analysis_df

    st.divider()

    st.subheader(
        f"{st.session_state.analysis_stock} - Analysis"
    )

    st.caption(
        f"Signal Candle: {r['signal_time']}"
    )

    if r["signal"] == "BUY":

        st.success("🟢 BUY SETUP")

    elif r["signal"] == "SELL":

        st.error("🔴 BEARISH / SELL SETUP")

    else:

        st.warning("🟡 NO TRADE - WAIT")

    # ENTRY / SL / TARGET

    a, b, c = st.columns(3)

    a.metric(
        "Entry",
        f"₹{r['entry']:.2f}"
    )

    b.metric(
        "Stop Loss",
        f"₹{r['sl']:.2f}"
        if r["sl"] is not None else "—"
    )

    c.metric(
        "Target",
        f"₹{r['target']:.2f}"
        if r["target"] is not None else "—"
    )

    # EMA / VWAP / RSI

    a, b, c, d = st.columns(4)

    a.metric("EMA 9", f"{r['ema9']:.2f}")
    b.metric("EMA 20", f"{r['ema20']:.2f}")
    c.metric("VWAP", f"{r['vwap']:.2f}")
    d.metric("RSI", f"{r['rsi']:.1f}")

    # ADX / DI

    a, b, c = st.columns(3)

    a.metric("ADX", f"{r['adx']:.1f}")
    b.metric("+DI", f"{r['plus_di']:.1f}")
    c.metric("-DI", f"{r['minus_di']:.1f}")

    # SUPPORT / RESISTANCE

    a, b = st.columns(2)

    a.metric(
        "Support",
        f"₹{r['support']:.2f}"
        if pd.notna(r["support"]) else "—"
    )

    b.metric(
        "Resistance",
        f"₹{r['resistance']:.2f}"
        if pd.notna(r["resistance"]) else "—"
    )

    # ======================================
    # RISK CALCULATOR
    # ======================================

    st.divider()
    st.subheader("🛡️ RISK CALCULATOR")

    if r["sl"] is not None:

        risk_per_share = abs(
            r["entry"] - r["sl"]
        )

        risk_amount = (
            capital * risk_percent / 100
        )

        risk_quantity = (
            int(risk_amount / risk_per_share)
            if risk_per_share > 0 else 0
        )

        capital_quantity = (
            int(capital / r["entry"])
            if r["entry"] > 0 else 0
        )

        safe_quantity = min(
            risk_quantity,
            capital_quantity
        )

        a, b, c = st.columns(3)

        a.metric(
            "Risk Budget",
            f"₹{risk_amount:.2f}"
        )

        b.metric(
            "Estimated Quantity",
            safe_quantity
        )

        c.metric(
            "Estimated Value",
            f"₹{safe_quantity * r['entry']:.2f}"
        )

        st.caption(
            "यह अनुमान है। Brokerage, taxes, slippage, "
            "margin और actual execution शामिल नहीं हैं।"
        )

    else:

        st.info(
            "NO TRADE है, इसलिए Quantity की गणना नहीं की गई।"
        )

    # ======================================
    # CHART
    # ======================================

    st.divider()
    st.subheader("📉 CANDLESTICK CHART")

    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=df["time"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="Price"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["time"],
            y=df["EMA_9"],
            name="EMA 9"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["time"],
            y=df["EMA_20"],
            name="EMA 20"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["time"],
            y=df["VWAP"],
            name="VWAP"
        )
    )

    fig.update_layout(
        template="plotly_dark",
        height=500,
        xaxis_rangeslider_visible=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ======================================
    # VOLUME CHART
    # ======================================

    st.subheader("📊 VOLUME ANALYSIS")

    st.bar_chart(
        df.set_index("time")[
            ["volume", "VOL_AVG"]
        ]
    )

    # ======================================
    # EXPLANATION
    # ======================================

    st.divider()
    st.subheader("🤖 SIGNAL EXPLANATION")

    if r["signal"] == "BUY":

        st.success(
            "EMA 9, EMA 20 से ऊपर है। Price VWAP के ऊपर है। "
            "+DI, -DI से ऊपर है और RSI 50 से अधिक है। "
            "ADX और Volume की शर्तें भी पूरी हुई हैं।"
        )

    elif r["signal"] == "SELL":

        st.error(
            "EMA 9, EMA 20 से नीचे है। Price VWAP के नीचे है। "
            "-DI, +DI से ऊपर है और RSI 50 से कम है। "
            "ADX और Volume की शर्तें भी पूरी हुई हैं।"
        )

    else:

        st.warning(
            "सभी Technical Confirmations नहीं मिले। "
            "अभी जल्दबाजी में Trade न करें।"
        )

    st.info(
        "BUY और SELL केवल Technical Signals हैं। "
        "SELL Signal अपने आप Short Selling की अनुमति नहीं देता। "
        "Holdings और Product Rules अलग से जाँचें।"
    )

    # ======================================
    # SAVE ANALYSIS
    # ======================================

    if st.button("💾 SAVE ANALYSIS"):

        st.session_state.journal.append({
            "Date": datetime.now().strftime(
                "%d-%m-%Y %H:%M"
            ),
            "Stock": st.session_state.analysis_stock,
            "Signal": r["signal"],
            "Entry": r["entry"],
            "Stop Loss": r["sl"],
            "Target": r["target"],
            "RSI": r["rsi"],
            "ADX": r["adx"]
        })

        st.success("Analysis Journal में Save हो गया।")


# ==========================================
# TRADING JOURNAL
# ==========================================

st.divider()
st.header("📒 TRADING JOURNAL")

if st.session_state.journal:

    journal_df = pd.DataFrame(
        st.session_state.journal
    )

    st.dataframe(
        journal_df,
        use_container_width=True
    )

    st.download_button(
        "⬇️ DOWNLOAD JOURNAL CSV",
        data=journal_df.to_csv(index=False),
        file_name="upstox_trading_journal.csv",
        mime="text/csv"
    )

else:

    st.info(
        "अभी कोई Analysis Save नहीं हुआ है।"
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "UPSTOX AI TRADING ASSISTANT | "
    "Technical Analysis Tool"
)

st.warning(
    "यह ऐप लाभ की गारंटी नहीं देता। "
    "सभी Signals को स्वयं Verify करें। "
    "पहले Paper Trading और Backtesting करें।"
)
