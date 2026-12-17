import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go
from urllib.parse import quote
from datetime import datetime
from streamlit_autorefresh import st_autorefresh

# =========================================================
# UPSTOX MARKET ANALYSIS ASSISTANT
# Signals only. This app DOES NOT place orders.
# =========================================================

st.set_page_config(
    page_title="Upstox Trading Assistant",
    page_icon="📈",
    layout="wide"
)

st.markdown("""
<style>
.stApp { background-color: #0b1220; color: white; }
[data-testid="stMetric"] {
    background: #172338;
    padding: 12px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

st.title("📈 UPSTOX TRADING ASSISTANT")
st.caption("Intraday technical analysis | Signals only | No automatic orders")

# ------------------------- SESSION STATE ------------------

defaults = {
    "analysis_df": None,
    "analysis_result": None,
    "analysis_key": None,
    "journal": [],
    "last_error": None,
    "last_success_time": None,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ------------------------- SIDEBAR ------------------------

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
    "Upstox Instrument Key",
    value="NSE_EQ|INE062A01020"
).strip()

timeframe = st.sidebar.selectbox(
    "Candle Timeframe (minutes)",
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
    "Planned Risk (%)",
    min_value=0.25,
    max_value=2.0,
    value=0.5,
    step=0.25
)

auto_refresh = st.sidebar.checkbox(
    "Auto refresh every 5 seconds",
    value=True
)

if auto_refresh:
    st_autorefresh(
        interval=5000,
        limit=None,
        key="upstox_refresh_5s"
    )
    st.sidebar.success("Auto refresh: ON (5 sec)")
else:
    st.sidebar.info("Auto refresh: OFF")

st.sidebar.warning(
    "हर refresh पर API request जाती है। 5-second polling से "
    "API rate limit लग सकती है। यह app कोई order place नहीं करता।"
)

# ------------------------- API HELPERS --------------------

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
        timeout=15
    )

    if response.status_code == 401:
        raise ValueError("Access Token गलत या expire हो गया है। नया token डालें.")
    if response.status_code == 429:
        raise ValueError("Upstox API rate limit. कुछ समय रुकें या refresh बंद करें.")

    response.raise_for_status()
    payload = response.json()

    if payload.get("status") != "success":
        raise ValueError(str(payload))

    candles = payload.get("data", {}).get("candles", [])
    if not candles:
        raise ValueError("इस समय candle data उपलब्ध नहीं है। Market hours और Instrument Key जाँचें.")

    df = pd.DataFrame(
        candles,
        columns=["time", "open", "high", "low", "close", "volume", "oi"]
    )

    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    for col in ["open", "high", "low", "close", "volume", "oi"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["time", "open", "high", "low", "close"])
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)

    if "volume" not in df:
        df["volume"] = 0
    df["volume"] = df["volume"].fillna(0)

    return df


# ------------------------- INDICATORS ---------------------

def calculate_indicators(source):
    df = source.copy()

    # EMA
    df["EMA_9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["EMA_20"] = df["close"].ewm(span=20, adjust=False).mean()

    # Session VWAP
    df["session_date"] = df["time"].dt.date
    typical = (df["high"] + df["low"] + df["close"]) / 3
    pv = typical * df["volume"]
    cum_pv = pv.groupby(df["session_date"]).cumsum()
    cum_vol = df["volume"].groupby(df["session_date"]).cumsum()
    df["VWAP"] = cum_pv / cum_vol.replace(0, np.nan)

    # RSI
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))
    df.loc[(avg_loss == 0) & (avg_gain > 0), "RSI"] = 100
    df.loc[(avg_gain == 0) & (avg_loss > 0), "RSI"] = 0
    df["RSI"] = df["RSI"].fillna(50)

    # ATR and directional movement
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs()
    ], axis=1).max(axis=1)

    df["ATR"] = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()

    up_move = df["high"].diff()
    down_move = -df["low"].diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=df.index
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=df.index
    )

    plus_smoothed = plus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    minus_smoothed = minus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean()

    df["PLUS_DI"] = 100 * plus_smoothed / df["ATR"].replace(0, np.nan)
    df["MINUS_DI"] = 100 * minus_smoothed / df["ATR"].replace(0, np.nan)
    df["PLUS_DI"] = df["PLUS_DI"].fillna(0)
    df["MINUS_DI"] = df["MINUS_DI"].fillna(0)

    di_sum = (df["PLUS_DI"] + df["MINUS_DI"]).replace(0, np.nan)
    dx = 100 * (df["PLUS_DI"] - df["MINUS_DI"]).abs() / di_sum
    df["ADX"] = dx.ewm(alpha=1/14, adjust=False, min_periods=14).mean().fillna(0)

    # Volume comparisons
    df["VOL_AVG"] = df["volume"].rolling(20, min_periods=5).mean()
    df["PREV_VOLUME"] = df["volume"].shift(1)
    df["VOL_CHANGE_PCT"] = (
        (df["volume"] - df["PREV_VOLUME"])
        / df["PREV_VOLUME"].replace(0, np.nan)
    ) * 100

    # Rolling support/resistance from earlier candles only
    df["SUPPORT"] = df["low"].shift(1).rolling(20, min_periods=5).min()
    df["RESISTANCE"] = df["high"].shift(1).rolling(20, min_periods=5).max()

    # Supertrend (ATR-based)
    multiplier = 3.0
    hl2 = (df["high"] + df["low"]) / 2
    basic_upper = hl2 + multiplier * df["ATR"]
    basic_lower = hl2 - multiplier * df["ATR"]
    final_upper = basic_upper.copy()
    final_lower = basic_lower.copy()
    st_line = pd.Series(np.nan, index=df.index, dtype=float)
    st_direction = pd.Series("UNKNOWN", index=df.index, dtype=object)

    for i in range(len(df)):
        if pd.isna(df["ATR"].iloc[i]):
            continue

        if i == 0 or pd.isna(df["ATR"].iloc[i - 1]):
            final_upper.iloc[i] = basic_upper.iloc[i]
            final_lower.iloc[i] = basic_lower.iloc[i]
            st_direction.iloc[i] = "BULLISH" if df["close"].iloc[i] >= hl2.iloc[i] else "BEARISH"
            st_line.iloc[i] = final_lower.iloc[i] if st_direction.iloc[i] == "BULLISH" else final_upper.iloc[i]
            continue

        if (basic_upper.iloc[i] < final_upper.iloc[i - 1]) or (df["close"].iloc[i - 1] > final_upper.iloc[i - 1]):
            final_upper.iloc[i] = basic_upper.iloc[i]
        else:
            final_upper.iloc[i] = final_upper.iloc[i - 1]

        if (basic_lower.iloc[i] > final_lower.iloc[i - 1]) or (df["close"].iloc[i - 1] < final_lower.iloc[i - 1]):
            final_lower.iloc[i] = basic_lower.iloc[i]
        else:
            final_lower.iloc[i] = final_lower.iloc[i - 1]

        prev_dir = st_direction.iloc[i - 1]
        if prev_dir == "BULLISH":
            direction = "BEARISH" if df["close"].iloc[i] < final_lower.iloc[i] else "BULLISH"
        elif prev_dir == "BEARISH":
            direction = "BULLISH" if df["close"].iloc[i] > final_upper.iloc[i] else "BEARISH"
        else:
            direction = "BULLISH" if df["close"].iloc[i] >= hl2.iloc[i] else "BEARISH"

        st_direction.iloc[i] = direction
        st_line.iloc[i] = final_lower.iloc[i] if direction == "BULLISH" else final_upper.iloc[i]

    df["SUPERTREND"] = st_line
    df["ST_TREND"] = st_direction

    # EMA crossover event
    df["EMA_CROSS"] = "NO CROSS"
    bull_cross = (df["EMA_9"].shift(1) <= df["EMA_20"].shift(1)) & (df["EMA_9"] > df["EMA_20"])
    bear_cross = (df["EMA_9"].shift(1) >= df["EMA_20"].shift(1)) & (df["EMA_9"] < df["EMA_20"])
    df.loc[bull_cross, "EMA_CROSS"] = "BULLISH CROSS"
    df.loc[bear_cross, "EMA_CROSS"] = "BEARISH CROSS"

    # Basic candle pattern labels
    patterns = []
    for i in range(len(df)):
        o, h, l, c = [float(df[col].iloc[i]) for col in ["open", "high", "low", "close"]]
        body = abs(c - o)
        candle_range = max(h - l, 1e-9)
        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - l
        pattern = "Normal Candle"

        if body <= candle_range * 0.10:
            pattern = "Doji"
        elif lower_wick >= max(body * 2, 1e-9) and upper_wick <= max(body, 1e-9) and c >= o:
            pattern = "Hammer"
        elif upper_wick >= max(body * 2, 1e-9) and lower_wick <= max(body, 1e-9):
            pattern = "Shooting Star"

        if i > 0:
            po = float(df["open"].iloc[i - 1])
            pc = float(df["close"].iloc[i - 1])
            if pc < po and c > o and o <= pc and c >= po:
                pattern = "Bullish Engulfing"
            elif pc > po and c < o and o >= pc and c <= po:
                pattern = "Bearish Engulfing"

        patterns.append(pattern)

    df["CANDLE_PATTERN"] = patterns
    return df


# ------------------------- SIGNAL ENGINE ------------------

def generate_signal(df):
    if len(df) < 3:
        raise ValueError("Signal के लिए पर्याप्त candles नहीं हैं।")

    # Use last completed candle, not the potentially forming candle.
    last = df.iloc[-2]

    required = [
        "close", "EMA_9", "EMA_20", "VWAP", "RSI", "ADX",
        "ATR", "PLUS_DI", "MINUS_DI", "SUPERTREND"
    ]
    vals = [last[col] for col in required]
    if not np.isfinite(vals).all():
        raise ValueError("Indicators अभी तैयार नहीं हैं। अधिक candles आने दें।")

    price = float(last["close"])
    ema9 = float(last["EMA_9"])
    ema20 = float(last["EMA_20"])
    vwap = float(last["VWAP"])
    rsi = float(last["RSI"])
    adx = float(last["ADX"])
    atr = float(last["ATR"])
    plus_di = float(last["PLUS_DI"])
    minus_di = float(last["MINUS_DI"])

    avg_volume = last["VOL_AVG"]
    prev_volume = last["PREV_VOLUME"]
    volume = float(last["volume"])
    volume_ok = pd.notna(avg_volume) and volume > float(avg_volume)

    bullish = (
        ema9 > ema20 and price > vwap and plus_di > minus_di
        and rsi > 50 and adx >= 20 and volume_ok
        and last["ST_TREND"] == "BULLISH"
    )
    bearish = (
        ema9 < ema20 and price < vwap and minus_di > plus_di
        and rsi < 50 and adx >= 20 and volume_ok
        and last["ST_TREND"] == "BEARISH"
    )

    if bullish:
        signal = "BUY"
        entry = price
        sl = entry - (1.5 * atr)
        target = entry + (3.0 * atr)
    elif bearish:
        signal = "SELL"
        entry = price
        sl = entry + (1.5 * atr)
        target = entry - (3.0 * atr)
    else:
        signal = "NO TRADE"
        entry = price
        sl = None
        target = None

    vol_change = np.nan
    if pd.notna(prev_volume) and float(prev_volume) > 0:
        vol_change = ((volume - float(prev_volume)) / float(prev_volume)) * 100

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
        "previous_volume": prev_volume,
        "volume_change": vol_change,
        "signal_time": last["time"],
    }


# ------------------------- FETCH / REFRESH ----------------

st.header("📊 STOCK MARKET ANALYSIS")
current_key = (stock_name, instrument_key, timeframe)

if token and instrument_key:
    try:
        with st.spinner("Upstox से market data लिया जा रहा है..."):
            raw_df = get_candles(token, instrument_key, timeframe)
            if len(raw_df) < 35:
                raise ValueError(f"अभी {len(raw_df)} candles मिलीं; कम से कम 35 चाहिए।")
            ind_df = calculate_indicators(raw_df)
            result = generate_signal(ind_df)

            st.session_state.analysis_df = ind_df
            st.session_state.analysis_result = result
            st.session_state.analysis_key = current_key
            st.session_state.last_error = None
            st.session_state.last_success_time = datetime.now()
    except Exception as exc:
        st.session_state.last_error = str(exc)

if st.session_state.last_error:
    st.error(f"Market Data Error: {st.session_state.last_error}")

if not token:
    st.info("Sidebar में अपना Upstox Access Token डालें।")
elif not instrument_key:
    st.info("Sidebar में सही Instrument Key डालें।")

# Don't accidentally show previous stock's results after changing symbol/key/timeframe.
if st.session_state.analysis_key != current_key:
    st.session_state.analysis_result = None
    st.session_state.analysis_df = None

# ------------------------- DISPLAY ------------------------

if st.session_state.analysis_result is not None:
    r = st.session_state.analysis_result
    df = st.session_state.analysis_df

    st.divider()
    st.subheader(f"{stock_name} — Analysis")
    last_refresh = st.session_state.last_success_time
    st.caption(
        f"Closed signal candle: {r['signal_time']} | "
        f"Last successful refresh: {last_refresh.strftime('%H:%M:%S') if last_refresh else '—'}"
    )

    if r["signal"] == "BUY":
        st.success("🟢 BUY SETUP — सभी configured conditions मिलीं")
    elif r["signal"] == "SELL":
        st.error("🔴 SELL SETUP — सभी configured conditions मिलीं")
    else:
        st.warning("🟡 NO TRADE — confirmation पूरा नहीं है")

    a, b, c = st.columns(3)
    a.metric("Indicative Entry", f"₹{r['entry']:.2f}")
    b.metric("Stop Loss", f"₹{r['sl']:.2f}" if r["sl"] is not None else "—")
    c.metric("Target", f"₹{r['target']:.2f}" if r["target"] is not None else "—")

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
    a.metric("Supertrend", str(r["st_trend"]))
    b.metric("EMA Crossover", str(r["ema_cross"]))
    st.caption(
        f"Supertrend level: ₹{r['supertrend']:.2f}"
        if pd.notna(r["supertrend"]) else "Supertrend level: —"
    )

    st.subheader("🕯️ Candle Pattern")
    st.info(f"Last completed candle: {r['pattern']}")

    st.subheader("📊 Volume Analysis")
    a, b, c = st.columns(3)
    a.metric("Closed Candle Volume", f"{r['volume']:,.0f}")
    b.metric(
        "Previous Candle Volume",
        f"{r['previous_volume']:,.0f}" if pd.notna(r["previous_volume"]) else "—"
    )
    c.metric(
        "20-Candle Average",
        f"{r['avg_volume']:,.0f}" if pd.notna(r["avg_volume"]) else "—"
    )

    if pd.notna(r["volume_change"]):
        st.metric(
            "Volume vs Previous Candle",
            f"{r['volume_change']:+.1f}%",
            delta=f"{r['volume_change']:+.1f}%"
        )
    if pd.notna(r["avg_volume"]):
        if r["volume"] > r["avg_volume"]:
            st.success("Volume 20-candle average से ऊपर है।")
        else:
            st.warning("Volume 20-candle average से नीचे है।")

    a, b = st.columns(2)
    a.metric("Support", f"₹{r['support']:.2f}" if pd.notna(r["support"]) else "—")
    b.metric("Resistance", f"₹{r['resistance']:.2f}" if pd.notna(r["resistance"]) else "—")

    # Risk sizing estimate
    st.divider()
    st.subheader("🛡️ Risk Calculator")
    if r["sl"] is not None:
        risk_per_share = abs(r["entry"] - r["sl"])
        risk_budget = capital * risk_percent / 100
        risk_qty = int(risk_budget / risk_per_share) if risk_per_share > 0 else 0
        capital_qty = int(capital / r["entry"]) if r["entry"] > 0 else 0
        qty = max(0, min(risk_qty, capital_qty))

        a, b, c = st.columns(3)
        a.metric("Risk Budget", f"₹{risk_budget:.2f}")
        b.metric("Estimated Quantity", f"{qty}")
        c.metric("Estimated Position Value", f"₹{qty * r['entry']:.2f}")
        st.caption("यह केवल अनुमान है; charges, slippage, liquidity और broker margin शामिल नहीं हैं।")
    else:
        st.info("NO TRADE setup है, इसलिए quantity estimate नहीं दिया गया।")

    # Price chart
    st.divider()
    st.subheader("📉 Candlestick Chart")
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df["time"], open=df["open"], high=df["high"],
        low=df["low"], close=df["close"], name="Price"
    ))
    for column, label in [
        ("EMA_9", "EMA 9"),
        ("EMA_20", "EMA 20"),
        ("VWAP", "VWAP"),
        ("SUPERTREND", "Supertrend"),
    ]:
        fig.add_trace(go.Scatter(
            x=df["time"], y=df[column], name=label, mode="lines"
        ))
    fig.update_layout(
        template="plotly_dark",
        height=550,
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=30, b=10)
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📊 Volume Chart")
    volume_fig = go.Figure()
    volume_fig.add_trace(go.Bar(x=df["time"], y=df["volume"], name="Volume"))
    volume_fig.add_trace(go.Scatter(
        x=df["time"], y=df["VOL_AVG"], name="20-candle average", mode="lines"
    ))
    volume_fig.update_layout(template="plotly_dark", height=320)
    st.plotly_chart(volume_fig, use_container_width=True)

    # Explanation
    st.subheader("🤖 Signal Explanation")
    if r["signal"] == "BUY":
        st.success(
            "EMA 9 > EMA 20, price > VWAP, +DI > -DI, RSI > 50, "
            "ADX ≥ 20, volume average से ऊपर और Supertrend bullish है।"
        )
    elif r["signal"] == "SELL":
        st.error(
            "EMA 9 < EMA 20, price < VWAP, -DI > +DI, RSI < 50, "
            "ADX ≥ 20, volume average से ऊपर और Supertrend bearish है।"
        )
    else:
        st.warning(
            "BUY/SELL की सभी शर्तें एक साथ पूरी नहीं हुईं। "
            "यह sideways या mixed-condition market भी हो सकता है।"
        )

    st.info(
        "यह technical rule-based analysis है, भविष्य की गारंटी या personalised advice नहीं। "
        "SELL signal अपने-आप short selling की अनुमति नहीं देता।"
    )

    # Save journal
    if st.button("💾 Save This Analysis", use_container_width=True):
        st.session_state.journal.append({
            "Saved At": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Stock": stock_name,
            "Instrument Key": in
