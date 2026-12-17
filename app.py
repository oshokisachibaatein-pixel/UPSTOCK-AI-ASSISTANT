
import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go
from urllib.parse import quote
from datetime import datetime
from streamlit_autorefresh import st_autorefresh

# ==========================================
# UPSTOX AI TRADING ASSISTANT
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
st.caption("Market Analysis | Intraday | Technical Indicators | Risk Management")

# ==========================================
# SESSION STATE
# ==========================================

defaults = {
    "analysis_df": None,
    "analysis_result": None,
    "analysis_stock": "",
    "journal": [],
    "last_error": None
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
).strip()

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

auto_refresh = st.sidebar.checkbox(
    "🔄 Auto Refresh Every 5 Seconds",
    value=True
)

if auto_refresh:
    refresh_count = st_autorefresh(
        interval=5000,
        limit=None,
        key="market_refresh"
    )
    st.sidebar.success("Auto Refresh: ON")
else:
    st.sidebar.warning("Auto Refresh: OFF")

st.sidebar.info(
    "यह ऐप केवल Analysis और Signals देता है। "
    "कोई वास्तविक Order अपने आप नहीं भेजता।"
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
            "time", "open", "high", "low",
            "close", "volume", "oi"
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

    price_volume = typical_price * df["volume"]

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

    # TRUE RANGE AND ATR

    previous_close = df["close"].shift(1)

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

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
            up_move, 0
        ),
        index=df.index
    )

    minus_dm = pd.Series(
        np.where(
            (down_move > up_move) & (down_move > 0),
            down_move, 0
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

    # VOLUME

    df["VOL_AVG"] = df["volume"].rolling(
        20,
        min_periods=5
    ).mean()

    df["PREV_VOLUME"] = df["volume"].shift(1)

    df["VOL_CHANGE_PCT"] = (
        (df["volume"] - df["PREV_VOLUME"])
        / df["PREV_VOLUME"].replace(0, np.nan)
    ) * 100

    # SUPPORT / RESISTANCE

    df["SUPPORT"] = df["low"].shift(1).rolling(
        20,
        min_periods=5
    ).min()

    df["RESISTANCE"] = df["high"].shift(1).rolling(
        20,
        min_periods=5
    ).max()

    # ======================================
    # SUPERTREND
    # ======================================

    multiplier = 3.0

    hl2 = (df["high"] + df["low"]) / 2

    basic_upper = hl2 + multiplier * df["ATR"]
    basic_lower = hl2 - multiplier * df["ATR"]

    final_upper = basic_upper.copy()
    final_lower = basic_lower.copy()

    supertrend = pd.Series(
        index=df.index,
        dtype=float
    )

    trend = pd.Series(
        index=df.index,
        dtype=object
    )

    for i in range(len(df)):

        if i == 0 or pd.isna(df["ATR"].iloc[i]):
            trend.iloc[i] = "SIDEWAYS"
            supertrend.iloc[i] = np.nan
            continue

        if (
            basic_upper.iloc[i] < final_upper.iloc[i-1]
            or df["close"].iloc[i-1] > final_upper.iloc[i-1]
        ):
            final_upper.iloc[i] = basic_upper.iloc[i]
        else:
            final_upper.iloc[i] = final_upper.iloc[i-1]

        if (
            basic_lower.iloc[i] > final_lower.iloc[i-1]
            or df["close"].iloc[i-1] < final_lower.iloc[i-1]
        ):
            final_lower.iloc[i] = basic_lower.iloc[i]
        else:
            final_lower.iloc[i] = final_lower.iloc[i-1]

        previous_trend = trend.iloc[i-1]

        if previous_trend == "SIDEWAYS":
            current_trend = (
                "BULLISH"
                if df["close"].iloc[i] >= hl2.iloc[i]
                else "BEARISH"
            )

        elif previous_trend == "BULLISH":
            current_trend = (
                "BEARISH"
                if df["close"].iloc[i] < final_lower.iloc[i]
                else "BULLISH"
            )

        else:
            current_trend = (
                "BULLISH"
                if df["close"].iloc[i] > final_upper.iloc[i]
                else "BEARISH"
            )

        trend.iloc[i] = current_trend

        supertrend.iloc[i] = (
            final_lower.iloc[i]
            if current_trend == "BULLISH"
            else final_upper.iloc[i]
        )

    df["SUPERTREND"] = supertrend
    df["ST_TREND"] = trend

    # ======================================
    # EMA CROSSOVER
    # ======================================

    df["EMA_CROSS"] = "NO CROSS"

    bullish_cross = (
        (df["EMA_9"].shift(1) <= df["EMA_20"].shift(1))
        & (df["EMA_9"] > df["EMA_20"])
    )

    bearish_cross = (
        (df["EMA_9"].shift(1) >= df["EMA_20"].shift(1))
        & (df["EMA_9"] < df["EMA_20"])
    )

    df.loc[bullish_cross, "EMA_CROSS"] = "BULLISH CROSS"
    df.loc[bearish_cross, "EMA_CROSS"] = "BEARISH CROSS"

    # ======================================
    # CANDLE PATTERN
    # ======================================

    patterns = []

    for i in range(len(df)):

        o = df["open"].iloc[i]
        h = df["high"].iloc[i]
        l = df["low"].iloc[i]
        c = df["close"].iloc[i]

        body = abs(c - o)
        candle_range = max(h - l, 0.000001)

        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - l

        pattern = "Normal Candle"

        if body <= candle_range * 0.10:
            pattern = "Doji"

        elif (
            lower_wick >= body * 2
            and upper_wick <= body
            and c >= o
        ):
            pattern = "Hammer"

        elif (
            upper_wick >= body * 2
            and lower_wick <= body
        ):
            pattern = "Shooting Star"

        if i > 0:

            po = df["open"].iloc[i-1]
            pc = df["close"].iloc[i-1]

            bullish_engulfing = (
                pc < po
                and c > o
                and o <= pc
                and c >= po
            )

            bearish_engulfing = (
                pc > po
                and c < o
                and o >= pc
                and c <= po
            )

            if bullish_engulfing:
                pattern = "Bullish Engulfing"

            elif bearish_engulfing:
                pattern = "Bearish Engulfing"

        patterns.append(pattern)

    df["CANDLE_PATTERN"] = patterns

    return df


# ==========================================
# SIGNAL ENGINE
# ==========================================

def generate_signal(df):

    # Previous candle: avoid using incomplete candle

    last = df.iloc[-2]
    previous = df.iloc[-3]

    required = [
        "close", "EMA_9", "EMA_20", "VWAP",
        "RSI", "ADX", "ATR", "PLUS_DI",
        "MINUS_DI", "SUPERTREND"
    ]

    values = [last[x] for x in required]

    if not np.isfinite(values).all():
        raise ValueError(
            "Indicators तैयार नहीं हैं। "
            "अधिक Candles की जरूरत है।"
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

    volume = float(last["volume"])
    avg_volume = last["VOL_AVG"]
    previous_volume = last["PREV_VOLUME"]

    volume_ok = (
        pd.notna(avg_volume)
        and volume > avg_volume
    )

    bullish = (
        ema9 > ema20
        and price > vwap
        and plus_di > minus_di
        and rsi > 50
        and adx >= 20
        and volume_ok
        and last["ST_TREND"] == "BULLISH"
    )

    bearish = (
        ema9 < ema20
        and price < vwap
        and minus_di > plus_di
        and rsi < 50
        and adx >= 20
        and volume_ok
        and last["ST_TREND"] == "BEARISH"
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

    volume_change = (
        ((volume - previous_volume) / previous_volume * 100)
        if pd.notna(previous_volume) and previous_volume > 0
        else np.nan
    )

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
        "supertrend": last["SUPERTREND"],
        "st_trend": last["ST_TREND"],
        "ema_cross": last["EMA_CROSS"],
        "pattern": last["CANDLE_PATTERN"],
        "volume": volume,
        "avg_volume": avg_volume,
        "previous_volume": previous_volume,
        "volume_change": volume_change,
        "signal_time": last["time"]
    }


# ==========================================
# AUTOMATIC ANALYSIS
# ==========================================

st.header("📊 STOCK MARKET ANALYSIS")

if token and instrument_key:

    try:

        with st.spinner("Market Data Update हो रहा है..."):

            raw_df = get_candles(
                token,
                instrument_key,
                timeframe
            )

            if len(raw_df) < 35:
                raise ValueError(
                    "कम से कम 35 candles चाहिए।"
                )

            indicator_df = calculate_indicators(raw_df)

            result = generate_signal(indicator_df)

            st.session_state.analysis_df = indicator_df
            st.session_state.analysis_result = result
            st.session_state.analysis_stock = stock_name
            st.session_state.last_error = None

    except Exception as e:

        st.session_state.last_error = str(e)

if st.session_state.last_error:
    st.error(
        f"Market Data Error: {st.session_state.last_error}"
    )

if not token:
    st.info("Sidebar में Upstox Access Token डालें।")

elif not instrument_key:
    st.info("Instrument Key डालें।")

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
        f"Signal Candle: {r['signal_time']} | "
        f"Last Refresh: {datetime.now().strftime('%H:%M:%S')}"
    )

    if r["signal"] == "BUY":
        st.success("🟢 BUY SETUP")

    elif r["signal"] == "SELL":
        st.error("🔴 BEARISH / SELL SETUP")

    else:
        st.warning("🟡 NO TRADE - WAIT")

    # ENTRY / SL / TARGET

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

    # SUPERTREND / EMA CROSS

    a, b = st.columns(2)

    a.metric(
        "Supertrend",
        r["st_trend"]
    )

    b.metric(
        "EMA Crossover",
        r["ema_cross"]
    )

    st.caption(
        f"Supertrend Level: ₹{r['supertrend']:.2f}"
    )

    # CANDLE PATTERN

    st.subheader("🕯️ CANDLE PATTERN")

    st.info(
        f"Current Closed Candle Pattern: {r['pattern']}"
    )

    # VOLUME COMPARISON

    st.subheader("📊 VOLUME COMPARISON")

    a, b, c = st.columns(3)

    a.metric(
        "Latest Closed Volume",
        f"{r['volume']:,.0f}"
    )

    b.metric(
        "Previous Candle Volume",
        f"{r['previous_volume']:,.0f}"
        if pd.notna(r["previous_volume"]) else "—"
    )

    c.metric(
        "20 Candle Average",
        f"{r['avg_volume']:,.0f}"
        if pd.notna(r["avg_volume"]) else "—"
    )

    if pd.notna(r["volume_change"]):

        st.metric(
            "Volume vs Previous Candle",
            f"{r['volume_change']:+.1f}%",
            delta=f"{r['volume_change']:+.1f}%"
        )

    if pd.notna(r["avg_volume"]):

        if r["volume"] > r["avg_volume"]:
            st.success("Volume Average से ज्यादा है।")
        else:
            st.warning("Volume Average से कम है।")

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

        risk_amount = capital * risk_percent / 100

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

        a.metric("Risk Budget", f"₹{risk_amount:.2f}")
        b.metric("Estimated Quantity", safe_quantity)
        c.metric(
            "Estimated Value",
            f"₹{safe_quantity * r['entry']:.2f}"
        )

        st.caption(
            "अनुमान में Brokerage, taxes, slippage और "
            "actual execution शामिल नहीं हैं।"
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
  
