
import datetime as dt
import gzip
import json
import math
from urllib.parse import quote

import pandas as pd
import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh

# ---------------- CONFIG ----------------
API = "https://api.upstox.com"
MASTER_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"

NIFTY50 = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL",
    "CIPLA", "COALINDIA", "DRREDDY", "EICHERMOT", "ETERNAL",
    "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE", "HEROMOTOCO",
    "HINDALCO", "HINDUNILVR", "ICICIBANK", "INDIGO", "INFY",
    "ITC", "JIOFIN", "JSWSTEEL", "KOTAKBANK", "LT",
    "M&M", "MARUTI", "NESTLEIND", "NTPC", "ONGC",
    "POWERGRID", "RELIANCE", "SBILIFE", "SBIN", "SHRIRAMFIN",
    "SUNPHARMA", "TATACONSUM", "TATAMOTORS", "TATASTEEL", "TCS",
    "TECHM", "TITAN", "TRENT", "ULTRACEMCO", "WIPRO"
]

INDEX_KEYS = {
    "NIFTY": "NSE_INDEX|Nifty 50",
    "BANKNIFTY": "NSE_INDEX|Nifty Bank"
}

st.set_page_config(
    page_title="Upstox AI Trading Assistant",
    page_icon="📈",
    layout="wide"
)

st.title("📈 UPSTOX AI TRADING ASSISTANT")
st.caption("Nifty 50 Scanner | Intraday | Swing | Options | Paper Signals")

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("Account Settings")

    token = st.text_input(
        "Upstox Access Token",
        type="password"
    )

    capital = st.number_input(
        "Your Capital (₹)",
        min_value=1000,
        max_value=1000000,
        value=10000,
        step=1000
    )

    risk_pct = st.number_input(
        "Risk per trade (%)",
        min_value=0.1,
        max_value=1.0,
        value=0.5,
        step=0.1
    )

    auto_refresh = st.checkbox(
        "Automatic 60-second refresh",
        value=True
    )

    if auto_refresh:
        st_autorefresh(
            interval=60 * 1000,
            key="market_refresh"
        )

    st.caption("Token ko GitHub par kabhi save mat karna.")

# ---------------- API ----------------
def api_get(path, params=None):
    if not token:
        raise ValueError("Sidebar mein Upstox token enter karo.")

    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {token}"
    }

    response = requests.get(
        API + path,
        headers=headers,
        params=params,
        timeout=30
    )

    if response.status_code != 200:
        raise RuntimeError(
            f"Upstox API Error {response.status_code}: "
            f"{response.text[:200]}"
        )

    result = response.json()

    if result.get("status") == "error":
        raise RuntimeError(str(result)[:200])

    return result.get("data", {})


# ---------------- INSTRUMENT MASTER ----------------
@st.cache_data(ttl=21600)
def load_master():
    response = requests.get(MASTER_URL, timeout=60)
    response.raise_for_status()

    content = gzip.decompress(response.content)
    records = json.loads(content.decode("utf-8"))

    return pd.DataFrame(records)


def get_nifty_stocks():
    master = load_master()

    required = {
        "segment",
        "instrument_type",
        "trading_symbol",
        "instrument_key"
    }

    if not required.issubset(master.columns):
        raise ValueError("Upstox instrument master format changed.")

    stocks = master[
        (master["segment"] == "NSE_EQ") &
        (master["instrument_type"] == "EQ")
    ]

    stocks = stocks.drop_duplicates("trading_symbol")
    stocks = stocks.set_index("trading_symbol")

    found = []
    missing = []

    for symbol in NIFTY50:
        if symbol in stocks.index:
            key = str(stocks.loc[symbol, "instrument_key"])
            found.append((symbol, key))
        else:
            missing.append(symbol)

    return found, missing


# ---------------- CANDLE DATA ----------------
def convert_candles(candles):
    if not candles:
        raise ValueError("Market candles nahi mile.")

    df = pd.DataFrame(
        candles,
        columns=[
            "time", "open", "high", "low",
            "close", "volume", "oi"
        ]
    )

    for col in [
        "open", "high", "low", "close", "volume"
    ]:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df["time"] = pd.to_datetime(
        df["time"], errors="coerce"
    )

    df = df.dropna(
        subset=["time", "open", "high", "low", "close"]
    )

    return df.sort_values("time").reset_index(drop=True)


def get_candles(key, mode, interval=1):
    encoded_key = quote(key, safe="")

    if mode == "Intraday":
        data = api_get(
            f"/v3/historical-candle/intraday/"
            f"{encoded_key}/minutes/{interval}"
        )

        df = convert_candles(data.get("candles", []))

        # Last candle may still be forming
        if len(df) > 1:
            df = df.iloc[:-1].copy()

        return df

    today = dt.date.today()
    start = today - dt.timedelta(days=260)

    data = api_get(
        f"/v3/historical-candle/"
        f"{encoded_key}/days/1/{today}/{start}"
    )

    df = convert_candles(data.get("candles", []))

    # Exclude today's incomplete daily candle
    return df[df["time"].dt.date < today].copy()


# ---------------- INDICATORS ----------------
def calculate_indicators(df):
    x = df.copy()

    close = x["close"]

    x["EMA9"] = close.ewm(
        span=9, adjust=False
    ).mean()

    x["EMA20"] = close.ewm(
        span=20, adjust=False
    ).mean()

    x["EMA50"] = close.ewm(
        span=50, adjust=False
    ).mean()

    delta = close.diff()

    gain = delta.clip(lower=0).ewm(
        alpha=1/14,
        min_periods=14,
        adjust=False
    ).mean()

    loss = (-delta.clip(upper=0)).ewm(
        alpha=1/14,
        min_periods=14,
        adjust=False
    ).mean()

    rs = gain / loss.replace(0, math.nan)

    x["RSI"] = (
        100 - 100 / (1 + rs)
    ).fillna(50)

    macd = (
        close.ewm(span=12, adjust=False).mean()
        - close.ewm(span=26, adjust=False).mean()
    )

    x["MACD"] = macd

    x["MACD_SIGNAL"] = macd.ewm(
        span=9, adjust=False
    ).mean()

    previous_close = close.shift(1)

    tr = pd.concat(
        [
            x["high"] - x["low"],
            (x["high"] - previous_close).abs(),
            (x["low"] - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    x["ATR"] = tr.rolling(14).mean()

    x["AVG_VOLUME"] = x["volume"].rolling(20).mean()

    return x


# ---------------- SUPPORT / RESISTANCE ----------------
def support_resistance(df):
    previous = df.iloc[-21:-1]

    if previous.empty:
        raise ValueError("Support resistance data kam hai.")

    support = float(previous["low"].min())
    resistance = float(previous["high"].max())

    return support, resistance


# ---------------- SIGNAL ENGINE ----------------
def get_signal(df):
    x = calculate_indicators(df)

    last = x.iloc[-1]
    previous = x.iloc[-2]

    price = float(last["close"])
    ema9 = float(last["EMA9"])
    ema20 = float(last["EMA20"])
    ema50 = float(last["EMA50"])
    rsi = float(last["RSI"])

    volume = float(last["volume"])

    avg_volume = (
        float(last["AVG_VOLUME"])
        if pd.notna(last["AVG_VOLUME"])
        else 0
    )

    support, resistance = support_resistance(df)

    if ema9 > ema20 > ema50:
        trend = "BULLISH"
    elif ema9 < ema20 < ema50:
        trend = "BEARISH"
    else:
        trend = "SIDEWAYS"

    volume_ok = avg_volume > 0 and volume > avg_volume

    if (
        price > ema20
        and ema9 > ema20
        and 50 <= rsi <= 70
        and last["MACD"] > last["MACD_SIGNAL"]
    ):
        signal = "BUY WATCH"
        reason = "EMA bullish + RSI + MACD confirmation"

    elif (
        price < ema20
        and ema9 < ema20
        and rsi < 48
        and last["MACD"] < last["MACD_SIGNAL"]
    ):
        signal = "SELL / EXIT WATCH"
        reason = "EMA bearish + RSI + MACD weakness"

    else:
        signal = "NO TRADE"
        reason = "Clear trend confirmation nahi hai"

    if signal == "BUY WATCH" and not volume_ok:
        signal = "WAIT - LOW VOLUME"
        reason += " | Volume average se kam"

    return {
        "price": price,
        "ema9": ema9,
        "ema20": ema20,
        "ema50": ema50,
        "rsi": rsi,
        "volume": volume,
        "avg_volume": avg_volume,
        "trend": trend,
        "signal": signal,
        "reason": reason,
        "support": support,
        "resistance": resistance,
        "atr": float(last["ATR"]) if pd.notna(last["ATR"]) else 0,
        "time": str(last["time"])
    }


def trade_levels(data, side):
    price = data["price"]
    atr = data["atr"]

    if atr <= 0:
        return price, 0, 0, 0

    distance = 1.5 * atr

    if side == "BUY":
        stop = price - distance
        target = price + (2 * distance)
    else:
        stop = price + distance
        target = price - (2 * distance)

    risk_amount = capital * risk_pct / 100

    qty_by_risk = math.floor(
        risk_amount / distance
    )

    qty_by_capital = math.floor(
        capital / price
    )

    quantity = max(
        0,
        min(qty_by_risk, qty_by_capital)
    )

    return price, stop, target, quantity


# ---------------- STOCK SCANNER ----------------
def run_stock_scanner(mode):
    st.subheader("NIFTY 50 STOCK SCANNER")

    if mode == "Intraday":
        interval = st.selectbox(
            "Candle interval",
            [1, 3, 5, 15, 30],
            index=0
        )
    else:
        interval = 1

    max_stocks = st.slider(
        "Kitne stocks scan karne hain?",
        5, 50, 50, 5
    )

    if st.button(
        "SCAN ALL STOCKS",
        type="primary",
        use_container_width=True
    ):
        try:
            instruments, missing = get_nifty_stocks()
            instruments = instruments[:max_stocks]

            st.write(
                f"Stocks found: {len(instruments)}"
            )

            if missing:
                st.caption(
                    "Master mein nahi mile: "
                    + ", ".join(missing)
                )

        except Exception as error:
            st.error(str(error))
            return

        results = []
        progress = st.progress(0)

        for i, (symbol, key) in enumerate(instruments):
            try:
                df = get_candles(
                    key,
                    mode,
                    interval
                )

                if len(df) < 60:
                    raise ValueError(
                        "60 candles available nahi hain."
                    )

                data = get_signal(df)

                side = (
                    "BUY"
                    if data["signal"] == "BUY WATCH"
                    else "SELL"
                )

                entry, stop, target, qty = trade_levels(
                    data, side
                )

                row = {
                    "STOCK": symbol,
                    "TREND": data["trend"],
                    "SIGNAL": data["signal"],
                    "PRICE": round(data["price"], 2),
                    "EMA 9": round(data["ema9"], 2),
                    "EMA 20": round(data["ema20"], 2),
                    "EMA 50": round(data["ema50"], 2),
                    "RSI": round(data["rsi"], 1),
                    "VOLUME": int(data["volume"]),
                    "AVG VOLUME": int(data["avg_volume"]),
                    "SUPPORT": round(data["support"], 2),
                    "RESISTANCE": round(data["resistance"], 2),
                    "ENTRY REF": round(entry, 2),
                    "STOP LOSS": round(stop, 2),
                    "TARGET": round(target, 2),
                    "QTY ESTIMATE": qty,
                    "REASON": data["reason"]
                }

                results.append(row)

            except Exception as error:
                results.append({
                    "STOCK": symbol,
                    "SIGNAL": "DATA ERROR",
                    "REASON": str(error)[:150]
                })

            progress.progress(
                (i + 1) / max(1, len(instruments))
            )

        result = pd.DataFrame(results)

        st.dataframe(
            result,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Stock Report",
            result.to_csv(index=False).encode("utf-8"),
            "nifty50_report.csv",
            "text/csv"
        )

        st.warning(
            "Entry last completed candle ka reference hai. "
            "Live price confirm kiye bina trade mat lena."
        )


# ---------------- OPTIONS ----------------
def options_analysis():
    st.subheader("NIFTY / BANKNIFTY OPTIONS")

    st.warning(
        "Options bahut risky hain. Ye paper signals hain. "
        "Koi real order place nahi hoga."
    )

    underlying = st.selectbox(
        "Index select karo",
        ["NIFTY", "BANKNIFTY"]
    )

    index_key = INDEX_KEYS[underlying]

    if st.button(
        "LOAD EXPIRY",
        type="primary"
    ):
        try:
            contracts = api_get_contracts(index_key)

            if not contracts:
                st.error("Option contracts nahi mile.")
            else:
                expiries = sorted(
                    set(
                        str(c["expiry"])
                        for c in contracts
                        if c.get("expiry")
                    )
                )

                st.session_state["expiries"] = expiries

        except Exception as error:
            st.error(str(error))

    expiries = st.session_state.get(
        "expiries", []
    )

    if not expiries:
        st.info("Pehle LOAD EXPIRY dabao.")
        return

    expiry = st.selectbox(
        "Expiry date select karo",
        expiries
    )

    if st.button("ANALYZE OPTIONS"):
        try:
            chain_data = api_get(
                "/v2/option/chain",
                {
                    "instrument_key": index_key,
                    "expiry_date": expiry
                }
            )

            if not chain_data:
                st.error("Option chain data nahi mila.")
                return

            chain = pd.DataFrame(chain_data)

            spot = float(
                chain["underlying_spot_price"].dropna().iloc[0]
            )

            chain["distance"] = (
                pd.to_numeric(chain["strike_price"]) - spot
            ).abs()

            near_atm = chain.sort_values(
                "distance"
            ).head(9)

            rows = []

            call_oi = 0
            put_oi = 0

            for _, item in chain.iterrows():
                ce = (
                    item.get("call_options") or {}
                ).get("market_data", {}) or {}

                pe = (
                    item.get("put_options") or {}
                ).get("market_data", {}) or {}

                call_oi += float(ce.get("oi") or 0)
                put_oi += float(pe.get("oi") or 0)

            for _, item in near_atm.iterrows():
                ce = (
                    item.get("call_options") or {}
                ).get("market_data", {}) or {}

                pe = (
                    item.get("put_options") or {}
                ).get("market_data", {}) or {}

                rows.append({
                    "STRIKE": item["strike_price"],
                    "CE LTP": ce.get("ltp"),
                    "CE VOLUME": ce.get("volume"),
                    "CE OI": ce.get("oi"),
                    "CE BID": ce.get("bid_price"),
                    "CE ASK": ce.get("ask_price"),
                    "PE LTP": pe.get("ltp"),
                    "PE VOLUME": pe.get("volume"),
                    "PE OI": pe.get("oi"),
                    "PE BID": pe.get("bid_price"),
                    "PE ASK": pe.get("ask_price")
                })

            pcr = (
                put_oi / call_oi
                if call_oi > 0 else 0
            )

            st.metric(
                "INDEX SPOT",
                f"₹{spot:,.2f}"
            )

            st.metric(
                "PUT / CALL OI RATIO",
                round(pcr, 2)
            )

            st.write("ATM ke aas-paas ke contracts")

            st.dataframe(
                pd.DataFrame(rows),
                use_container_width=True,
                hide_index=True
            )

            st.info(
                "Option chain load ho gayi. Sirf PCR ya OI se "
                "BUY signal nahi lena. Index trend, premium, "
                "volume aur bid-ask spread bhi check karo."
            )

            st.write("Selected expiry:", expiry)

            st.warning(
                "CE/PE BUY ya EXIT ka final paper signal tabhi "
                "banao jab index trend aur option premium dono "
                "confirm hon. Is version mein automatic option "
                "entry recommend nahi ki ja rahi."
            )

        except Exception as error:
            st.error(f"Option chain error: {error}")


def api_get_contracts(index_key):
    return api_get(
        "/v2/option/contract",
        {"instrument_key": index_key}
    )


# ---------------- MAIN MENU ----------------
menu = st.radio(
    "SELECT TRADING MODE",
    [
        "NIFTY 50 DAILY",
        "INTRADAY",
        "SWING",
        "OPTIONS"
    ],
    horizontal=True
)

if menu == "NIFTY 50 DAILY":
    run_stock_scanner("Swing")

elif menu == "INTRADAY":
    run_stock_scanner("Intraday")

elif menu == "SWING":
    run_stock_scanner("Swing")

elif menu == "OPTIONS":
    options_analysis()

st.divider()

st.caption(
    "Research and paper-trading dashboard only. "
    "No automatic orders. No guaranteed profit. "
    "Verify every signal before trading."
)
