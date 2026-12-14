import datetime as dt
import math
from urllib.parse import quote

import pandas as pd
import requests
import streamlit as st

API_BASE = "https://api.upstox.com"
st.set_page_config(page_title="Upstox AI Trading Assistant", page_icon="📈", layout="wide")
st.title("📈 Upstox AI Trading Assistant")
st.caption("Research dashboard • Signals only • You decide and place every trade")

with st.sidebar:
    st.header("Account & Risk Settings")
    token = st.text_input("Upstox access token", type="password",
                          help="Paste your token here only. Never share it or add it to GitHub.")
    capital = st.number_input("Capital (₹)", min_value=1000, max_value=1000000,
                              value=10000, step=1000)
    risk_pct = st.number_input("Maximum planned risk per trade (%)",
                               min_value=0.1, max_value=1.0, value=0.5, step=0.1)
    st.caption("Start with paper trading. Risk limits do not guarantee a maximum loss.")

mode = st.radio("Choose dashboard",
                ["Intraday", "Swing", "Options", "Long-Term Investing"], horizontal=True)

def api_get(path, access_token, params=None):
    if not access_token:
        raise ValueError("Enter your Upstox access token in the sidebar.")
    headers = {"Accept": "application/json", "Authorization": f"Bearer {access_token}"}
    response = requests.get(f"{API_BASE}{path}", headers=headers, params=params, timeout=25)
    if response.status_code != 200:
        raise RuntimeError(f"Upstox API error {response.status_code}: {response.text[:250]}")
    payload = response.json()
    if payload.get("status") == "error":
        raise RuntimeError(str(payload)[:250])
    return payload

def candles_to_df(candles):
    if not candles:
        raise ValueError("No candles returned. Check instrument key, token and market session.")
    df = pd.DataFrame(candles, columns=[
        "timestamp", "open", "high", "low", "close", "volume", "open_interest"
    ])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df.dropna(subset=["timestamp", "open", "high", "low", "close"]).sort_values("timestamp").reset_index(drop=True)

def fetch_daily(key, access_token):
    end = dt.date.today()
    start = end - dt.timedelta(days=260)
    payload = api_get(
        f"/v3/historical-candle/{quote(key, safe='')}/days/1/{end.isoformat()}/{start.isoformat()}",
        access_token
    )
    df = candles_to_df(payload.get("data", {}).get("candles", []))
    return df[df["timestamp"].dt.date < end].copy()

def fetch_intraday(key, access_token, interval):
    payload = api_get(
        f"/v3/historical-candle/intraday/{quote(key, safe='')}/minutes/{interval}",
        access_token
    )
    df = candles_to_df(payload.get("data", {}).get("candles", []))
    return df.iloc[:-1].copy() if len(df) > 1 else df

def indicators(df):
    x = df.copy()
    c = x["close"]
    x["ema9"] = c.ewm(span=9, adjust=False).mean()
    x["ema20"] = c.ewm(span=20, adjust=False).mean()
    x["ema50"] = c.ewm(span=50, adjust=False).mean()
    delta = c.diff()
    ag = delta.clip(lower=0).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    al = (-delta.clip(upper=0)).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = ag / al.replace(0, math.nan)
    x["rsi"] = (100 - 100 / (1 + rs)).fillna(50)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    x["macd"] = macd
    x["macd_signal"] = macd.ewm(span=9, adjust=False).mean()
    prev = c.shift(1)
    tr = pd.concat([x["high"] - x["low"], (x["high"] - prev).abs(),
                    (x["low"] - prev).abs()], axis=1).max(axis=1)
    x["atr14"] = tr.rolling(14).mean()
    x["vol_avg20"] = x["volume"].rolling(20).mean()
    return x

def make_plan(df, side, capital, risk_pct):
    last = indicators(df).iloc[-1]
    price = float(last["close"])
    atr = float(last["atr14"]) if pd.notna(last["atr14"]) else math.nan
    if not math.isfinite(atr) or atr <= 0:
        raise ValueError("Not enough valid ATR data.")
    distance = 1.5 * atr
    stop, target = ((price - distance, price + 2 * distance) if side == "BUY"
                    else (price + distance, price - 2 * distance))
    budget = capital * risk_pct / 100
    qty = max(0, min(math.floor(budget / distance), math.floor(capital / price)))
    return price, stop, target, qty

def stock_scanner(intraday):
    st.info("Intraday: latest potentially incomplete candle is excluded." if intraday
            else "Swing: today's potentially incomplete daily candle is excluded.")
    keys_text = st.text_area(
        "NSE instrument keys — one per line",
        "NSE_EQ|INE009A01021\nNSE_EQ|INE002A01018",
        height=100, key="intraday_keys" if intraday else "swing_keys",
        help="Sample keys only. Verify each key against Upstox's official instruments file."
    )
    interval = st.selectbox("Candle interval (minutes)", [1, 3, 5, 15, 30], index=2) if intraday else None
    if st.button("🔎 Scan stocks", type="primary", use_container_width=True,
                 key="intraday_scan" if intraday else "swing_scan"):
        keys = list(dict.fromkeys(k.strip() for k in keys_text.splitlines() if k.strip()))[:30]
        if not token:
            st.error("Enter your Upstox access token in the sidebar.")
            return
        if not keys:
            st.error("Add at least one instrument key.")
            return
        results = []
        progress = st.progress(0)
        for i, key in enumerate(keys):
            try:
                df = fetch_intraday(key, token, interval) if intraday else fetch_daily(key, token)
                if len(df) < 60:
                    raise ValueError(f"Only {len(df)} candles returned; at least 60 are required.")
                x = indicators(df)
                last = x.iloc[-1]
                if intraday:
                    buy = last["ema9"] > last["ema20"] and last["rsi"] >= 52 and last["macd"] > last["macd_signal"]
                    sell = last["ema9"] < last["ema20"] and last["rsi"] <= 48 and last["macd"] < last["macd_signal"]
                else:
                    buy = (last["close"] > last["ema20"] > last["ema50"]
                           and 50 <= last["rsi"] <= 65
                           and last["macd"] > last["macd_signal"]
                           and pd.notna(last["vol_avg20"]) and last["volume"] > last["vol_avg20"])
                    sell = False
                signal = "BUY WATCH" if buy else ("SELL WATCH" if sell else "NO TRADE")
                row = {"Instrument": key, "Signal": signal, "Last candle": str(last["timestamp"]),
                       "Close (₹)": round(float(last["close"]), 2), "RSI": round(float(last["rsi"]), 1)}
                if buy or sell:
                    price, stop, target, qty = make_plan(df, "BUY" if buy else "SELL", capital, risk_pct)
                    row.update({"Stop estimate (₹)": round(stop, 2),
                                "Target estimate (₹)": round(target, 2), "Qty estimate": qty})
                results.append(row)
            except Exception as exc:
                results.append({"Instrument": key, "Signal": "DATA ERROR", "Details": str(exc)})
            progress.progress((i + 1) / len(keys))
        out = pd.DataFrame(results)
        st.dataframe(out, use_container_width=True, hide_index=True)
        st.download_button("Download scan CSV", out.to_csv(index=False).encode("utf-8"),
                           "upstox_scan.csv", "text/csv")
        st.warning("Research alerts only. Estimates are not live execution prices; stops can slip.")

if mode == "Intraday":
    st.subheader("⚡ Intraday Stock Scanner")
    st.write("Rule-based 1/3/5/15/30-minute NSE cash-equity alerts.")
    stock_scanner(True)

elif mode == "Swing":
    st.subheader("📊 Swing Trading Scanner")
    st.write("Daily trend, momentum and volume checks for NSE cash equities.")
    stock_scanner(False)

elif mode == "Options":
    st.subheader("🧭 Options Contract Explorer")
    st.warning("High risk. This section lists contracts only; it does not give CALL/PUT buy signals or verified live premiums.")
    underlying = st.selectbox("Underlying index", ["NIFTY", "BANKNIFTY"])
    underlying_key = "NSE_INDEX|Nifty 50" if underlying == "NIFTY" else "NSE_INDEX|Nifty Bank"
    expiry = st.selectbox("Expiry", ["current_week", "next_week", "current_month", "next_month"])
    if st.button("Fetch option contracts", type="primary"):
        try:
            payload = api_get("/v2/option/contract", token,
                              {"instrument_key": underlying_key, "expiry_date": expiry})
            contracts = payload.get("data", [])
            if contracts:
                frame = pd.DataFrame(contracts)
                cols = [c for c in ["trading_symbol", "expiry", "instrument_type",
                                    "strike_price", "lot_size", "instrument_key"] if c in frame]
                st.dataframe(frame[cols], use_container_width=True, hide_index=True)
            else:
                st.info("No contracts returned for this expiry.")
        except Exception as exc:
            st.error(str(exc))

else:
    st.subheader("🪴 Long-Term Investing Research")
    st.write("Manual research worksheet — not a live rating or personalized investment recommendation.")
    symbol = st.text_input("Company / NSE symbol", placeholder="Example: INFY")
    a, b = st.columns(2)
    with a:
        revenue = st.number_input("Revenue growth (%)", value=0.0, step=1.0)
        profit = st.number_input("Profit growth (%)", value=0.0, step=1.0)
        roe = st.number_input("ROE (%)", value=0.0, step=1.0)
    with b:
        debt = st.number_input("Debt / Equity", value=0.0, step=0.1)
        pe = st.number_input("P/E ratio", value=0.0, step=1.0)
        horizon = st.selectbox("Research horizon", ["3–5 years", "5–10 years", "10+ years"])
    notes = st.text_area("Business quality, risks, valuation notes and sources")
    if st.button("Show research summary"):
        if not symbol.strip():
            st.error("Enter a company or NSE symbol.")
        else:
            st.write({"Company": symbol.upper(), "Revenue growth %": revenue,
                      "Profit growth %": profit, "ROE %": roe, "Debt/Equity": debt,
                      "P/E": pe, "Horizon": horizon, "Notes": notes})
            st.info("Figures are user-entered and are not saved permanently. Verify company filings.")

st.divider()
st.caption("No orders are placed, modified or cancelled. No guaranteed returns. Verify all data and instrument keys. Paper trade first.")
