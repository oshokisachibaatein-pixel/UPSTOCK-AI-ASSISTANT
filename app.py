import datetime as dt
import math
import requests
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Upstox AI Signal Assistant", page_icon="📈", layout="wide")

API_BASE = "https://api.upstox.com"

st.title("📈 Upstox AI Stock Signal Assistant")
st.caption("NSE Equity • Daily-candle swing-trading research • Signals only — no orders are placed")

with st.sidebar:
    st.header("Settings")
    token = st.text_input(
        "Upstox access token",
        type="password",
        help="Paste your own token from Upstox Developer Apps. Never share it. This app does not save it."
    )
    capital = st.number_input("Trading capital (₹)", min_value=1000, max_value=1000000,
                              value=10000, step=1000)
    risk_pct = st.number_input("Planned risk per trade (%)", min_value=0.1, max_value=1.0,
                               value=0.5, step=0.1)
    max_symbols = st.number_input("Maximum symbols to scan", min_value=1, max_value=30,
                                  value=10, step=1)
    st.markdown("---")
    st.caption("Use only NSE cash-equity instrument keys from Upstox. Start with paper trading.")

st.subheader("NSE instrument keys")
default_keys = "NSE_EQ|INE009A01021\nNSE_EQ|INE002A01018"
keys_text = st.text_area(
    "One Upstox instrument_key per line",
    value=default_keys,
    height=130,
    help="Replace the examples with instrument keys copied from Upstox's official instruments file."
)
st.caption("The prefilled keys are examples only. Verify every key and replace them before scanning.")

def fetch_daily_candles(instrument_key: str, access_token: str) -> pd.DataFrame:
    to_date = dt.date.today()
    from_date = to_date - dt.timedelta(days=260)
    url = (
        f"{API_BASE}/v3/historical-candle/"
        f"{instrument_key}/days/1/{to_date.isoformat()}/{from_date.isoformat()}"
    )
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {access_token}",
    }
    response = requests.get(url, headers=headers, timeout=25)
    if response.status_code != 200:
        raise RuntimeError(f"Upstox API returned HTTP {response.status_code}: {response.text[:250]}")
    payload = response.json()
    candles = payload.get("data", {}).get("candles", [])
    if not candles:
        raise RuntimeError("No candles returned. Check the instrument key and token.")
    df = pd.DataFrame(candles, columns=[
        "timestamp", "open", "high", "low", "close", "volume", "open_interest"
    ])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp", "close"]).sort_values("timestamp").reset_index(drop=True)

    # Do not use today's possibly incomplete daily candle for a signal.
    today = pd.Timestamp(dt.date.today())
    df = df[df["timestamp"].dt.date < today.date()].copy()
    return df

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, math.nan)
    df["rsi"] = 100 - (100 / (1 + rs))
    df["rsi"] = df["rsi"].fillna(100)

    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()

    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    df["atr14"] = tr.rolling(14).mean()
    df["vol_avg20"] = df["volume"].rolling(20).mean()
    return df

def evaluate(df: pd.DataFrame, capital: float, risk_pct: float):
    if len(df) < 60:
        raise RuntimeError("Need at least 60 completed daily candles.")
    d = add_indicators(df).iloc[-1]
    close = float(d["close"])
    atr = float(d["atr14"]) if pd.notna(d["atr14"]) else math.nan
    checks = {
        "Close above EMA20": close > float(d["ema20"]),
        "EMA20 above EMA50": float(d["ema20"]) > float(d["ema50"]),
        "RSI between 50 and 65": 50 <= float(d["rsi"]) <= 65,
        "MACD above signal": float(d["macd"]) > float(d["macd_signal"]),
        "Volume above 20-day average": (
            pd.notna(d["vol_avg20"]) and float(d["volume"]) > float(d["vol_avg20"])
        ),
    }
    # Conservative stop: 1.5 ATR below close. This is a planning estimate, not a guarantee.
    stop = close - 1.5 * atr if pd.notna(atr) else math.nan
    risk_per_share = close - stop if pd.notna(stop) else math.nan
    risk_budget = capital * (risk_pct / 100.0)
    qty_by_risk = math.floor(risk_budget / risk_per_share) if risk_per_share and risk_per_share > 0 else 0
    qty_by_capital = math.floor(capital / close) if close > 0 else 0
    qty = max(0, min(qty_by_risk, qty_by_capital))
    target = close + (2 * risk_per_share) if pd.notna(risk_per_share) else math.nan
    passed = sum(checks.values())
    signal = "BUY WATCH" if passed == len(checks) and qty >= 1 else "NO TRADE"
    return {
        "signal": signal, "close": close, "stop": stop, "target": target,
        "qty": qty, "risk_budget": risk_budget,
        "rsi": float(d["rsi"]), "ema20": float(d["ema20"]),
        "ema50": float(d["ema50"]), "passed": passed,
        "checks": checks, "date": d["timestamp"].date().isoformat()
    }

if st.button("🔎 Scan stocks", type="primary", use_container_width=True):
    keys = [x.strip() for x in keys_text.splitlines() if x.strip()]
    keys = list(dict.fromkeys(keys))[:int(max_symbols)]
    if not token:
        st.error("Enter your Upstox access token in the sidebar.")
    elif not keys:
        st.error("Add at least one NSE instrument key.")
    else:
        results = []
        progress = st.progress(0)
        for i, key in enumerate(keys):
            try:
                raw = fetch_daily_candles(key, token)
                result = evaluate(raw, capital, risk_pct)
                results.append({
                    "Instrument key": key,
                    "Signal": result["signal"],
                    "Last completed date": result["date"],
                    "Close (₹)": round(result["close"], 2),
                    "Stop estimate (₹)": round(result["stop"], 2) if pd.notna(result["stop"]) else None,
                    "Target estimate (₹)": round(result["target"], 2) if pd.notna(result["target"]) else None,
                    "Qty by risk & capital": result["qty"],
                    "RSI": round(result["rsi"], 1),
                    "Checks passed": f'{result["passed"]}/5',
                })
            except Exception as exc:
                results.append({"Instrument key": key, "Signal": "DATA ERROR", "Details": str(exc)})
            progress.progress((i + 1) / len(keys))
        st.session_state["scan_results"] = results

if "scan_results" in st.session_state:
    st.subheader("Scan results")
    out = pd.DataFrame(st.session_state["scan_results"])
    st.dataframe(out, use_container_width=True, hide_index=True)
    st.download_button(
        "Download results CSV",
        data=out.to_csv(index=False).encode("utf-8"),
        file_name="upstox_ai_signals.csv",
        mime="text/csv"
    )
    st.warning(
        "Signals are rule-based research alerts, not personalized investment advice. "
        "Prices may move sharply; stops can slip or fail to execute. Check liquidity, "
        "corporate actions, charges and the live quote before making any decision."
    )

with st.expander("What the rules mean"):
    st.markdown("""
    - **Trend:** closing price above EMA20 and EMA20 above EMA50.
    - **Momentum:** RSI between 50 and 65 and MACD above its signal line.
    - **Volume:** latest completed daily volume above its 20-session average.
    - **Risk plan:** stop estimate is 1.5 × ATR(14) below the latest close; target estimate is 2R.
    - **Quantity:** the smaller of the risk-budget quantity and the quantity affordable with the entered capital.

    All five checks must pass to show **BUY WATCH**. Otherwise the app shows **NO TRADE**.
    This simple strategy is experimental and must be backtested and paper-traded before risking money.
    """)
st.caption("This prototype only reads historical market candles. It cannot place, modify or cancel orders.")
