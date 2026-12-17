
import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go
from urllib.parse import quote
from datetime import datetime

# =========================================
# UPSTOX AI TRADING ASSISTANT
# LIVE ANALYSIS + USER CONFIRMED ORDERS
# =========================================

st.set_page_config(
    page_title="UPSTOX AI TRADING ASSISTANT",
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
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.title("📈 UPSTOX AI TRADING ASSISTANT")
st.caption("Live Analysis | Intraday | Delivery | Real Orders")

# =========================================
# SESSION STATE
# =========================================

defaults = {
    "analysis_df": None,
    "analysis_result": None,
    "journal": [],
    "order_locked": False,
    "last_order": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# =========================================
# SIDEBAR
# =========================================

st.sidebar.header("⚙️ Trading Settings")

token = st.sidebar.text_input(
    "Upstox Access Token",
    type="password"
)

stock_name = st.sidebar.text_input(
    "Stock Name",
    value="SBIN"
).upper()

instrument_key = st.sidebar.text_input(
    "Instrument Key",
    value="NSE_EQ|INE062A01020"
)

timeframe = st.sidebar.selectbox(
    "Chart Timeframe",
    ["1", "3", "5", "15", "30"],
    index=2
)

capital = st.sidebar.number_input(
    "Your Trading Capital ₹",
    min_value=1000,
    value=5000,
    step=1000
)

risk_percent = st.sidebar.slider(
    "Maximum Planned Risk %",
    0.25, 2.0, 0.5, 0.25
)

st.sidebar.info(
    "AI केवल Analysis करेगा। "
    "Real Order तुम्हारी पुष्टि के बाद ही भेजा जाएगा।"
)

# =========================================
# API HELPERS
# =========================================

def api_headers(access_token):
    return {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {access_token}"
    }


def api_get(url, access_token):
    response = requests.get(
        url,
        headers=api_headers(access_token),
        timeout=20
    )
    response.raise_for_status()
    data = response.json()

    if data.get("status") == "error":
        raise RuntimeError(str(data))

    return data


# =========================================
# MARKET CANDLES
# =========================================

@st.cache_data(ttl=30, show_spinner=False)
def get_candles(access_token, key, interval):

    encoded_key = quote(key, safe="")

    url = (
        "https://api.upstox.com/v3/"
        f"historical-candle/intraday/{encoded_key}/"
        f"minutes/{interval}"
    )

    data = api_get(url, access_token)

    candles = data.get("data", {}).get("candles", [])

    if not candles:
        raise ValueError("Market candle data नहीं मिला।")

    df = pd.DataFrame(
        candles,
        columns=[
            "time", "open", "high", "low",
            "close", "volume", "oi"
        ]
    )

    df["time"] = pd.to_datetime(df["time"])

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col])

    return df.sort_values("time").reset_index(drop=True)


# =========================================
# TECHNICAL INDICATORS
# =========================================

def calculate_indicators(df):

    df = df.copy()

    # EMA
    df["EMA_9"] = df["close"].ewm(
        span=9, adjust=False
    ).mean()

    df["EMA_20"] = df["close"].ewm(
        span=20, adjust=False
    ).mean()

    # Session VWAP
    df["session_date"] = df["time"].dt.date

    typical = (
        df["high"] + df["low"] + df["close"]
    ) / 3

    pv = typical * df["volume"]

    df["VWAP"] = (
        pv.groupby(df["session_date"]).cumsum()
        / df["volume"].groupby(
            df["session_date"]
        ).cumsum().replace(0, np.nan)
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

    df["RSI"] = (
        100 - (100 / (1 + rs))
    ).fillna(50)

    # ADX + DI
    up = df["high"].diff()
    down = -df["low"].diff()

    plus_dm = pd.Series(
        np.where(
            (up > down) & (up > 0),
            up, 0
        ), index=df.index
    )

    minus_dm = pd.Series(
        np.where(
            (down > up) & (down > 0),
            down, 0
        ), index=df.index
    )

    prev_close = df["close"].shift(1)

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs()
    ], axis=1).max(axis=1)

    atr = tr.ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean()

    plus_smoothed = plus_dm.ewm(
        alpha=1/14, adjust=False
    ).mean()

    minus_smoothed = minus_dm.ewm(
        alpha=1/14, adjust=False
    ).mean()

    df["PLUS_DI"] = (
        100 * plus_smoothed / atr.replace(0, np.nan)
    ).fillna(0)

    df["MINUS_DI"] = (
        100 * minus_smoothed / atr.replace(0, np.nan)
    ).fillna(0)

    dx = (
        100 * (df["PLUS_DI"] - df["MINUS_DI"]).abs()
        / (df["PLUS_DI"] + df["MINUS_DI"]).replace(0, np.nan)
    )

    df["ADX"] = dx.ewm(
        alpha=1/14, adjust=False
    ).mean().fillna(0)

    # ATR
    df["ATR"] = atr

    # Volume
    df["VOL_AVG"] = df["volume"].rolling(
        20, min_periods=5
    ).mean()

    # Support and Resistance
    df["SUPPORT"] = df["low"].rolling(
        20, min_periods=5
    ).min()

    df["RESISTANCE"] = df["high"].rolling(
        20, min_periods=5
    ).max()

    return df


# =========================================
# SIGNAL ENGINE
# =========================================

def generate_signal(df):

    last = df.iloc[-1]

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

    if not np.isfinite(atr) or atr <= 0:
        atr = price * 0.005

    if bullish:
        signal = "BUY"
        entry = price
        sl = entry - 1.5 * atr
        target = entry + 3 * atr

    elif bearish:
        signal = "SELL"
        entry = price
        sl = entry + 1.5 * atr
        target = entry - 3 * atr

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
        "support": float(last["SUPPORT"]),
        "resistance": float(last["RESISTANCE"])
    }


# =========================================
# ANALYSIS BUTTON
# =========================================

st.header("📊 Stock Analysis")

if st.button("🔍 ANALYZE STOCK", type="primary"):

    if not token or not instrument_key:
        st.error("Access Token और Instrument Key जरूरी हैं।")

    else:
        try:
            with st.spinner("Market Analysis हो रहा है..."):

                raw = get_candles(
                    token,
                    instrument_key,
                    timeframe
                )

                if len(raw) < 30:
                    raise ValueError(
                        "कम से कम 30 candles चाहिए।"
                    )

                df = calculate_indicators(raw)
                result = generate_signal(df)

                st.session_state.analysis_df = df
                st.session_state.analysis_result = result
                st.session_state.analysis_stock = stock_name
                st.session_state.analysis_key = instrument_key

        except Exception as e:
            st.error(f"Analysis Error: {e}")


# =========================================
# ANALYSIS RESULTS
# =========================================

if st.session_state.analysis_result is not None:

    r = st.session_state.analysis_result
    df = st.session_state.analysis_df

    st.subheader(
        f"{st.session_state.analysis_stock} - AI Analysis"
    )

    if r["signal"] == "BUY":
        st.success("🟢 BUY SETUP")

    elif r["signal"] == "SELL":
        st.error("🔴 SELL SETUP")

    else:
        st.warning("🟡 NO TRADE - WAIT")

    a, b, c = st.columns(3)

    a.metric("Entry", f"₹{r['entry']:.2f}")

    b.metric(
        "Stop Loss",
        f"₹{r['sl']:.2f}" if r["sl"] is not None else "—"
    )

    c.metric(
        "Target",
        f"₹{r['target']:.2f}" if r["target"] is not None else "—"
    )

    a, b, c, d = st.columns(4)

    a.metric("EMA 9", f"{r['ema9']:.2f}")
    b.metric("EMA 20", f"{r['ema20']:.2f}")
    c.metric("VWAP", f"{r['vwap']:.2f}")
    d.metric("RSI", f"{r['rsi']:.1f}")

    a, b, c = st.columns(3)

    a.metric("ADX", f"{r['adx']:.1f}")
    b.metric("+DI", f"{r['plus_di']:.1f}")
    c.metric("-DI", f"{r['minus_di']:.1f}")

    a, b = st.columns(2)

    a.metric("Support", f"₹{r['support']:.2f}")
    b.metric("Resistance", f"₹{r['resistance']:.2f}")

    # Risk calculation
    st.subheader("🛡️ Risk Calculator")

    if r["sl"] is not None:

        risk_per_share = abs(r["entry"] - r["sl"])

        risk_amount = capital * risk_percent / 100

        quantity = (
            int(risk_amount / risk_per_share)
            if risk_per_share > 0 else 0
        )

        quantity_by_capital = (
            int(capital / r["entry"])
            if r["entry"] > 0 else 0
        )

        safe_quantity = min(
            quantity,
            quantity_by_capital
        )

        x, y, z = st.columns(3)

        x.metric("Risk Budget", f"₹{risk_amount:.2f}")
        y.metric("Suggested Qty", safe_quantity)
        z.metric(
            "Estimated Value",
            f"₹{safe_quantity * r['entry']:.2f}"
        )

        st.caption(
            "यह अनुमान है। वास्तविक मार्जिन, चार्ज और "
            "फिलिंग कीमत अलग हो सकती है।"
        )

    # Candlestick chart
    st.subheader("📉 Candlestick Chart")

    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=df["time"],
        open=df["open"],
        high=df["high"],
        low=df["low"],
        close=df["close"],
        name="Price"
    ))

    for column, name in [
        ("EMA_9", "EMA 9"),
        ("EMA_20", "EMA 20"),
        ("VWAP", "VWAP")
    ]:
        fig.add_trace(go.Scatter(
            x=df["time"],
            y=df[column],
            name=name
        ))

    fig.update_layout(
        template="plotly_dark",
        height=500,
        xaxis_rangeslider_visible=False
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📊 Volume")
    st.bar_chart(
        df.set_index("time")[["volume", "VOL_AVG"]]
    )

    st.subheader("🤖 Analysis Explanation")

    if r["signal"] == "BUY":
        st.success(
            "EMA 9 ऊपर है, Price VWAP के ऊपर है और "
            "Momentum तथा Volume की शर्तें पूरी हुई हैं।"
        )

    elif r["signal"] == "SELL":
        st.error(
            "EMA 9 नीचे है, Price VWAP के नीचे है और "
            "Bearish Momentum तथा Volume की शर्तें पूरी हुई हैं।"
        )

    else:
        st.warning(
            "सभी Confirmation नहीं मिले। अभी ट्रेड से बचें।"
        )

    if st.button("💾 SAVE ANALYSIS"):
        st.session_state.journal.append({
            "Date": datetime.now().strftime("%d-%m-%Y %H:%M"),
            "Stock": st.session_state.analysis_stock,
            "Signal": r["signal"],
            "Entry": r["entry"],
            "Stop Loss": r["sl"],
            "Target": r["target"]
        })
        st.success("Analysis Saved")


# =========================================
# REAL ORDER API
# =========================================

def place_real_order(
    access_token,
    instrument,
    side,
    product,
    qty,
    order_type,
    price
):

    url = "https://api-hft.upstox.com/v3/order/place"

    payload = {
        "quantity": int(qty),
        "product": product,
        "validity": "DAY",
        "price": float(price) if order_type == "LIMIT" else 0,
        "tag": "AI" + datetime.now().strftime("%m%d%H%M%S"),
        "instrument_token": instrument,
        "order_type": order_type,
        "transaction_type": side,
        "disclosed_quantity": 0,
        "trigger_price": 0,
        "is_amo": False,
        "slice": False,
        "market_protection": -1
    }

    response = requests.post(
        url,
        headers=api_headers(access_token),
        json=payload,
        timeout=20
    )

    response.raise_for_status()

    data = response.json()

    if data.get("status") != "success":
        raise RuntimeError(str(data))

    return data


# =========================================
# LIVE FUNDS
# =========================================

st.divider()
st.header("💰 UPSTOX LIVE TRADING")

if token:

    if st.button("🔄 CHECK AVAILABLE FUNDS"):

        try:
            funds = api_get(
                "https://api.upstox.com/v2/user/get-funds-and-margin",
                token
            )

            equity = funds.get("data", {}).get("equity", {})

            st.metric(
                "Available Margin",
                f"₹{equity.get('available_margin', 0):,.2f}"
            )

            st.metric(
                "Used Margin",
                f"₹{equity.get('used_margin', 0):,.2f}"
            )

        except Exception as e:
            st.error(f"Funds API Error: {e}")


# =========================================
# ORDER PANEL
# =========================================

st.subheader("📝 REAL ORDER TICKET")

st.warning(
    "नीचे का Order वास्तविक पैसे का है। "
    "AI Signal अपने आप Order नहीं भेजता।"
)

order_stock = st.text_input(
    "Order Stock Name",
    value=(
        st.session_state.get("analysis_stock", stock_name)
    )
)

order_instrument = st.text_input(
    "Order Instrument Key",
    value=(
        st.session_state.get("analysis_key", instrument_key)
    )
)

col1, col2 = st.columns(2)

with col1:

    side = st.selectbox(
        "BUY / SELL",
        ["BUY", "SELL"]
    )

    product = st.selectbox(
        "Trading Product",
        ["I", "D"],
        format_func=lambda x:
            "Intraday" if x == "I" else "Delivery"
    )

    qty = st.number_input(
        "Quantity",
        min_value=1,
        max_value=10000,
        value=1
    )

with col2:

    order_type = st.selectbox(
        "Order Type",
        ["LIMIT", "MARKET"]
    )

    limit_price = st.number_input(
        "Limit Price ₹",
        min_value=0.0,
        value=0.0,
        step=0.05
    )

    if order_type == "MARKET":
        st.info("Market price पर Order भेजा जाएगा।")

# Show approximate value
if order_type == "LIMIT" and limit_price > 0:
    st.metric(
        "Approximate Order Value",
        f"₹{qty * limit_price:,.2f}"
    )

# =========================================
# FINAL CONFIRMATION
# =========================================

st.subheader("🔐 FINAL CONFIRMATION")

agree1 = st.checkbox(
    "मैंने Stock, Instrument Key और Quantity जाँच ली है।"
)

agree2 = st.checkbox(
    "मैं समझता हूँ कि यह वास्तविक पैसे का Order है।"
)

agree3 = st.checkbox(
    "मैंने Funds / Holdings और Order Type जाँच लिया है।"
)

confirmation = st.text_input(
    'Order भेजने के लिए CONFIRM ORDER लिखें'
)

valid = (
    bool(token)
    and bool(order_instrument.strip())
    and agree1
    and agree2
    and agree3
    and confirmation == "CONFIRM ORDER"
    and qty >= 1
    and (
        order_type == "MARKET"
        or limit_price > 0
    )
)

if st.session_state.order_locked:
    st.error(
        "Order attempt पहले हो चुका है। "
        "Order Book जाँचने के बाद ही नया Order Unlock करें।"
    )

if st.button(
    "🚨 PLACE REAL MONEY ORDER",
    type="primary",
    disabled=(not valid or st.session_state.order_locked)
):

    # Lock before making the network request.
    st.session_state.order_locked = True

    try:

        with st.spinner("Upstox को Order भेजा जा रहा है..."):

            result = place_real_order(
                access_token=token,
                instrument=order_instrument.strip(),
                side=side,
                product=product,
                qty=qty,
                order_type=order_type,
                price=limit_price
            )

        order_ids = result.get(
            "data", {}
        ).get("order_ids", [])

        st.session_state.last_order = {
            "stock": order_stock,
            "side": side,
            "quantity": qty,
            "order_ids": order_ids
        }

        st.success("Order Request Upstox ने स्वीकार की है।")

        for order_id in order_ids:
            st.code(f"Order ID: {order_id}")

        st.warning(
            "यह Fill Confirmation नहीं है। "
            "Order Book में वास्तविक Status जाँचें।"
        )

    except Exception as e:

        st.error(f"Order API Error: {e}")

        st.warning(
            "यह पता नहीं हो सकता कि अनुरोध Exchange तक पहुँचा "
            "या नहीं। दोबारा Order भेजने से पहले Order Book जाँचें।"
        )


# =========================================
# ORDER BOOK
# =========================================

st.divider()
st.subheader("📋 TODAY'S ORDER BOOK")

if token and st.button("🔄 REFRESH ORDER BOOK"):

    try:

        order_data = api_get(
            "https://api.upstox.com/v2/order/retrieve-all",
            token
        )

        orders = order_data.get("data", [])

        if orders:

            order_df = pd.DataFrame(orders)

            columns = [
                "trading_symbol",
                "transaction_type",
                "quantity",
                "filled_quantity",
                "average_price",
                "status",
                "order_id"
            ]

            available = [
                c for c in columns if c in order_df.columns
            ]

            st.dataframe(
                order_df[available],
                use_container_width=True
            )

        else:
            st.info("आज कोई Order नहीं मिला।")

    except Exception as e:
        st.error(f"Order Book Error: {e}")


# =========================================
# TRADING JOURNAL
# =========================================

st.divider()
st.subheader("📒 TRADING JOURNAL")

if st.session_state.journal:

    journal_df = pd.DataFrame(
        st.session_state.journal
    )

    st.dataframe(
        journal_df,
        use_container_width=True
    )

    st.download_button(
        "DOWNLOAD JOURNAL CSV",
        journal_df.to_csv(index=False),
        file_name="upstox_trading_journal.csv",
        mime="text/csv"
    )

else:
    st.info("अभी कोई Analysis Save नहीं है।")


# =========================================
# ORDER LOCK RESET
# =========================================

st.divider()

st.subheader("🔓 ORDER CONTROL")

st.caption(
    "Order Book जाँचने के बाद ही अगला Order Unlock करें।"
)

if st.button("UNLOCK
