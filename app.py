
import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go
from urllib.parse import quote
from datetime import datetime

# =====================================================
# UPSTOX TRADING ASSISTANT
# ANALYSIS ONLY - NO AUTOMATIC ORDERS
# =====================================================

st.set_page_config(
    page_title="Upstox Trading Assistant",
    page_icon="📈",
    layout="wide"
)

st.markdown("""
<style>
.stApp {background:#0b1220;color:white;}
[data-testid="stMetric"] {
    background:#172338;
    padding:12px;
    border-radius:10px;
}
</style>
""", unsafe_allow_html=True)

st.title("📈 UPSTOX TRADING ASSISTANT")
st.caption("Stock Analysis | Options Chain | Risk Management | Signals Only")

# =====================================================
# SESSION STATE
# =====================================================

for key, default in {
    "analysis_df": None,
    "analysis_result": None,
    "analysis_stock": "",
    "journal": []
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# =====================================================
# SIDEBAR
# =====================================================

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
    "Stock Instrument Key",
    value="NSE_EQ|INE062A01020"
).strip()

timeframe = st.sidebar.selectbox(
    "Candle Timeframe",
    ["1", "3", "5", "15", "30"],
    index=2
)

capital = st.sidebar.number_input(
    "Trading Capital (₹)",
    min_value=1000,
    max_value=10000000,
    value=5000,
    step=1000
)

risk_percent = st.sidebar.slider(
    "Maximum Planned Risk (%)",
    0.25, 2.0, 0.5, 0.25
)

st.sidebar.info(
    "यह ऐप केवल Analysis और Signals देता है। "
    "यह अपने आप कोई वास्तविक Order नहीं लगाता।"
)

# =====================================================
# API HELPERS
# =====================================================

def api_headers(access_token):
    return {
        "Accept": "application/json",
        "Authorization": "Bearer " + access_token
    }


def safe_api_json(response):
    """Read API response without latin-1 encoding errors."""
    try:
        return response.json()
    except Exception:
        raw = response.content.decode(
            "utf-8", errors="replace"
        )
        raise ValueError(
            f"API Response Error {response.status_code}: "
            + raw[:700]
        )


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
        timeout=25
    )

    result = safe_api_json(response)

    if response.status_code != 200:
        raise ValueError(
            f"Upstox Error {response.status_code}: "
            f"{str(result)[:700]}"
        )

    if result.get("status") != "success":
        raise ValueError(str(result))

    candles = result.get("data", {}).get("candles", [])

    if not candles:
        raise ValueError(
            "Candles नहीं मिले। Market बंद हो सकता है "
            "या Instrument Key गलत हो सकती है।"
        )

    df = pd.DataFrame(
        candles,
        columns=[
            "time", "open", "high", "low",
            "close", "volume", "oi"
        ]
    )

    df["time"] = pd.to_datetime(
        df["time"], errors="coerce"
    )

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df = df.dropna(
        subset=["time", "open", "high", "low", "close"]
    )

    df = (
        df.sort_values("time")
        .drop_duplicates("time")
        .reset_index(drop=True)
    )

    return df


# =====================================================
# INDICATORS
# =====================================================

def calculate_indicators(data):
    df = data.copy()

    # EMA
    df["EMA_9"] = df["close"].ewm(
        span=9, adjust=False
    ).mean()

    df["EMA_20"] = df["close"].ewm(
        span=20, adjust=False
    ).mean()

    # VWAP - daily reset
    df["session_date"] = df["time"].dt.date

    typical = (
        df["high"] + df["low"] + df["close"]
    ) / 3

    pv = typical * df["volume"]

    cum_pv = pv.groupby(df["session_date"]).cumsum()
    cum_vol = df["volume"].groupby(
        df["session_date"]
    ).cumsum()

    df["VWAP"] = (
        cum_pv / cum_vol.replace(0, np.nan)
    )

    # RSI
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    df.loc[
        (avg_loss == 0) & (avg_gain > 0), "RSI"
    ] = 100

    df.loc[
        (avg_gain == 0) & (avg_loss > 0), "RSI"
    ] = 0

    df["RSI"] = df["RSI"].fillna(50)

    # ATR
    prev_close = df["close"].shift(1)

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs()
        ],
        axis=1
    ).max(axis=1)

    df["ATR"] = tr.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    # ADX and DI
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

    plus_sm = plus_dm.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    minus_sm = minus_dm.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    df["PLUS_DI"] = (
        100 * plus_sm / df["ATR"].replace(0, np.nan)
    )

    df["MINUS_DI"] = (
        100 * minus_sm / df["ATR"].replace(0, np.nan)
    )

    df["PLUS_DI"] = df["PLUS_DI"].fillna(0)
    df["MINUS_DI"] = df["MINUS_DI"].fillna(0)

    di_sum = (
        df["PLUS_DI"] + df["MINUS_DI"]
    ).replace(0, np.nan)

    dx = (
        100 * (df["PLUS_DI"] - df["MINUS_DI"]).abs()
        / di_sum
    )

    df["ADX"] = dx.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean().fillna(0)

    # VOLUME
    df["VOL_AVG"] = df["volume"].rolling(
        20, min_periods=5
    ).mean()

    df["PREV_VOLUME"] = df["volume"].shift(1)

    df["VOL_CHANGE_PCT"] = (
        (df["volume"] - df["PREV_VOLUME"])
        / df["PREV_VOLUME"].replace(0, np.nan)
    ) * 100

    # SUPPORT / RESISTANCE
    df["SUPPORT"] = df["low"].shift(1).rolling(
        20, min_periods=5
    ).min()

    df["RESISTANCE"] = df["high"].shift(1).rolling(
        20, min_periods=5
    ).max()

    # PREVIOUS DAY LEVELS
    daily = df.groupby("session_date").agg(
        day_high=("high", "max"),
        day_low=("low", "min"),
        day_close=("close", "last")
    )

    daily["PDH"] = daily["day_high"].shift(1)
    daily["PDL"] = daily["day_low"].shift(1)
    daily["PDC"] = daily["day_close"].shift(1)

    df["PDH"] = df["session_date"].map(daily["PDH"])
    df["PDL"] = df["session_date"].map(daily["PDL"])
    df["PDC"] = df["session_date"].map(daily["PDC"])

    # SUPERTREND
    multiplier = 3.0
    hl2 = (df["high"] + df["low"]) / 2

    basic_upper = hl2 + multiplier * df["ATR"]
    basic_lower = hl2 - multiplier * df["ATR"]

    final_upper = basic_upper.copy()
    final_lower = basic_lower.copy()

    supertrend = pd.Series(np.nan, index=df.index)
    trend = pd.Series(
        "SIDEWAYS", index=df.index, dtype=object
    )

    for i in range(1, len(df)):
        if pd.isna(df["ATR"].iloc[i]):
            continue

        if pd.isna(final_upper.iloc[i-1]):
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

        prev_trend = trend.iloc[i-1]

        if prev_trend == "SIDEWAYS":
            current = (
                "BULLISH"
                if df["close"].iloc[i] >= hl2.iloc[i]
                else "BEARISH"
            )
        elif prev_trend == "BULLISH":
            current = (
                "BEARISH"
                if df["close"].iloc[i] < final_lower.iloc[i]
                else "BULLISH"
            )
        else:
            current = (
                "BULLISH"
                if df["close"].iloc[i] > final_upper.iloc[i]
                else "BEARISH"
            )

        trend.iloc[i] = current

        supertrend.iloc[i] = (
            final_lower.iloc[i]
            if current == "BULLISH"
            else final_upper.iloc[i]
        )

    df["SUPERTREND"] = supertrend
    df["ST_TREND"] = trend

    # EMA CROSSOVER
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

    # CANDLE PATTERNS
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
            lower_wick >= max(body * 2, 0.000001)
            and upper_wick <= max(body, 0.000001)
            and c >= o
        ):
            pattern = "Hammer"

        elif (
            upper_wick >= max(body * 2, 0.000001)
            and lower_wick <= max(body, 0.000001)
            and c < o
        ):
            pattern = "Shooting Star"

        if i > 0:
            po = df["open"].iloc[i-1]
            pc = df["close"].iloc[i-1]

            if pc < po and c > o and o <= pc and c >= po:
                pattern = "Bullish Engulfing"

            elif pc > po and c < o and o >= pc and c <= po:
                pattern = "Bearish Engulfing"

        patterns.append(pattern)

    df["CANDLE_PATTERN"] = patterns

    # MACD
    ema12 = df["close"].ewm(
        span=12, adjust=False
    ).mean()

    ema26 = df["close"].ewm(
        span=26, adjust=False
    ).mean()

    df["MACD"] = ema12 - ema26

    df["MACD_SIGNAL"] = df["MACD"].ewm(
        span=9, adjust=False
    ).mean()

    df["MACD_HIST"] = (
        df["MACD"] - df["MACD_SIGNAL"]
    )

    # OPENING RANGE: first 15 minutes of available session
    df["OPENING_HIGH"] = np.nan
    df["OPENING_LOW"] = np.nan

    for date in df["session_date"].dropna().unique():
        mask = df["session_date"] == date
        day = df.loc[mask].sort_values("time")

        if len(day) >= 3:
            opening = day.head(3)
            df.loc[mask, "OPENING_HIGH"] = opening["high"].max()
            df.loc[mask, "OPENING_LOW"] = opening["low"].min()

    return df


# =====================================================
# SIGNAL ENGINE
# =====================================================

def generate_signal(df):
    if len(df) < 30:
        raise ValueError(
            "कम से कम 30 candles चाहिए।"
        )

    # Latest completed candle; current candle may be forming
    last = df.iloc[-2]

    required = [
        "close", "EMA_9", "EMA_20", "VWAP",
        "RSI", "ADX", "ATR", "SUPERTREND"
    ]

    for col in required:
        if pd.isna(last[col]):
            raise ValueError(
                col + " Indicator तैयार नहीं है।"
            )

    price = float(last["close"])
    atr = float(last["ATR"])

    bullish = (
        last["EMA_9"] > last["EMA_20"]
        and price > last["VWAP"]
        and last["PLUS_DI"] > last["MINUS_DI"]
        and last["RSI"] > 50
        and last["ADX"] >= 20
        and last["ST_TREND"] == "BULLISH"
        and last["volume"] > last["VOL_AVG"]
    )

    bearish = (
        last["EMA_9"] < last["EMA_20"]
        and price < last["VWAP"]
        and last["MINUS_DI"] > last["PLUS_DI"]
        and last["RSI"] < 50
        and last["ADX"] >= 20
        and last["ST_TREND"] == "BEARISH"
        and last["volume"] > last["VOL_AVG"]
    )

    if bullish:
        signal = "BUY"
        entry = price
        sl = entry - 1.5 * atr
        target1 = entry + 2 * atr
        target2 = entry + 3 * atr

    elif bearish:
        signal = "SELL"
        entry = price
        sl = entry + 1.5 * atr
        target1 = entry - 2 * atr
        target2 = entry - 3 * atr

    else:
        signal = "NO TRADE"
        entry = price
        sl = None
        target1 = None
        target2 = None

    return {
        "signal": signal,
        "entry": entry,
        "sl": sl,
        "target1": target1,
        "target2": target2,
        "price": price,
        "ema9": last["EMA_9"],
        "ema20": last["EMA_20"],
        "vwap": last["VWAP"],
        "rsi": last["RSI"],
        "adx": last["ADX"],
        "plus_di": last["PLUS_DI"],
        "minus_di": last["MINUS_DI"],
        "atr": atr,
        "support": last["SUPPORT"],
        "resistance": last["RESISTANCE"],
        "supertrend": last["SUPERTREND"],
        "st_trend": last["ST_TREND"],
        "ema_cross": last["EMA_CROSS"],
        "pattern": last["CANDLE_PATTERN"],
        "volume": last["volume"],
        "avg_volume": last["VOL_AVG"],
        "previous_volume": last["PREV_VOLUME"],
        "volume_change": last["VOL_CHANGE_PCT"],
        "macd": last["MACD"],
        "macd_signal": last["MACD_SIGNAL"],
        "macd_hist": last["MACD_HIST"],
        "pdh": last["PDH"],
        "pdl": last["PDL"],
        "pdc": last["PDC"],
        "opening_high": last["OPENING_HIGH"],
        "opening_low": last["OPENING_LOW"],
        "signal_time": last["time"]
    }


# =====================================================
# OPTIONS API
# =====================================================

def get_option_chain(access_token, key, expiry):
    url = "https://api.upstox.com/v2/option/chain"

    response = requests.get(
        url,
        headers=api_headers(access_token),
        params={
            "instrument_key": key,
            "expiry_date": expiry
        },
        timeout=25
    )

    result = safe_api_json(response)

    if response.status_code != 200:
        raise ValueError(str(result)[:700])

    if result.get("status") != "success":
        raise ValueError(str(result))

    return result.get("data", [])


# =====================================================
# STOCK ANALYSIS
# =====================================================

st.header("📊 STOCK MARKET ANALYSIS")

if st.button(
    "🔍 REFRESH / ANALYZE STOCK",
    type="primary",
    use_container_width=True
):
    if not token:
        st.error("Upstox Access Token डालें।")

    elif not instrument_key:
        st.error("Instrument Key डालें।")

    else:
        try:
            with st.spinner("Market Data और Indicators अपडेट हो रहे हैं..."):
                raw_df = get_candles(
                    token,
                    instrument_key,
                    timeframe
                )

                if len(raw_df) < 30:
                    raise ValueError(
                        "कम से कम 30 candles चाहिए।"
                    )

                indicator_df = calculate_indicators(raw_df)
                result = generate_signal(indicator_df)

                st.session_state.analysis_df = indicator_df
                st.session_state.analysis_result = result
                st.session_state.analysis_stock = stock_name

            st.success("Analysis पूरा हुआ।")

        except Exception as e:
            st.error("Analysis Error: " + str(e))


# =====================================================
# DISPLAY STOCK ANALYSIS
# =====================================================

if st.session_state.analysis_result is not None:
    r = st.session_state.analysis_result
    df = st.session_state.analysis_df

    st.divider()
    st.subheader(
        st.session_state.analysis_stock + " - Analysis"
    )

    st.caption(
        "Signal Candle: "
        + str(r["signal_time"])
        + " | Updated: "
        + datetime.now().strftime("%d-%m-%Y %H:%M:%S")
    )

    if r["signal"] == "BUY":
        st.success("🟢 BUY SETUP")
    elif r["signal"] == "SELL":
        st.error("🔴 SELL SETUP")
    else:
        st.warning("🟡 NO TRADE - WAIT")

    # ENTRY / SL / TARGET
    a, b, c, d = st.columns(4)

    a.metric("Entry", f"₹{r['entry']:.2f}")
    b.metric(
        "Stop Loss",
        f"₹{r['sl']:.2f}" if r["sl"] is not None else "—"
    )
    c.metric(
        "Target 1",
        f"₹{r['target1']:.2f}" if r["target1"] is not None else "—"
    )
    d.metric(
        "Target 2",
        f"₹{r['target2']:.2f}" if r["target2"] is not None else "—"
    )

    # TREND INDICATORS
    st.subheader("📈 Trend Indicators")

    a, b, c, d = st.columns(4)
    a.metric("EMA 9", f"{r['ema9']:.2f}")
    b.metric("EMA 20", f"{r['ema20']:.2f}")
    c.metric("VWAP", f"{r['vwap']:.2f}")
    d.metric("RSI", f"{r['rsi']:.1f}")

    # ADX
    st.subheader("📊 ADX / Directional Index")

    a, b, c = st.columns(3)
    a.metric("ADX", f"{r['adx']:.1f}")
    b.metric("+DI", f"{r['plus_di']:.1f}")
    c.metric("-DI", f"{r['minus_di']:.1f}")

    if r["adx"] >= 25:
        st.success("ADX: Trend strength मजबूत है।")
    elif r["adx"] >= 20:
        st.info("ADX: Trend बन रहा है।")
    else:
        st.warning("ADX: Trend कमजोर हो सकता है।")

    # SUPERTREND
    st.subheader("⚡ Supertrend & EMA Crossover")

    a, b = st.columns(2)
    a.metric("Supertrend", str(r["st_trend"]))
    b.metric("EMA Crossover", str(r["ema_cross"]))

    st.caption(
        "Supertrend Level: "
        + (
            f"₹{r['supertrend']:.2f}"
            if pd.notna(r["supertrend"]) else "Not Available"
        )
    )

    # CANDLE
    st.subheader("🕯️ Candle Pattern")
    st.info("Last Closed Candle: " + str(r["pattern"]))

    # VOLUME
    st.subheader("📊 Volume Analysis")

    a, b, c = st.columns(3)

    a.metric("Current Closed Volume", f"{r['volume']:,.0f}")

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
            f"{r['volume_change']:+.1f}%"
        )

    if pd.notna(r["avg_volume"]):
        if r["volume"] > r["avg_volume"]:
            st.success("Volume average से ज्यादा है।")
        else:
            st.warning("Volume average से कम है।")

    # SUPPORT RESISTANCE
    st.subheader("🧱 Support & Resistance")

    a, b = st.columns(2)

    a.metric(
        "Support",
        f"₹{r['support']:.
