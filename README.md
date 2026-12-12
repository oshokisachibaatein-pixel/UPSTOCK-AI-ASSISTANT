# Upstox AI Stock Signal Assistant (Android-friendly dashboard)

This is a research prototype for NSE cash-equity swing-trading signals. It does **not** place orders.

## Run it from an Android phone

The easiest phone-only approach is to deploy it to Streamlit Community Cloud using GitHub:

1. Download and unzip this project.
2. Create a GitHub account (or use an existing one) and create a **private** repository.
3. Upload `app.py` and `requirements.txt` to the repository.
4. Open https://share.streamlit.io/ in your phone browser and connect GitHub.
5. Deploy the app by selecting the repository and `app.py`.
6. Open the resulting dashboard URL on your Android phone.

You can also run it locally in Termux, but cloud deployment is generally easier for a phone-only workflow.

## Upstox access token

1. Open https://developer.upstox.com/ and create a personal app.
2. Generate an access token using Upstox's supported method.
3. Paste the token into the password field in the dashboard.
4. Tokens are sensitive. Do not paste them into GitHub, screenshots, chats, or public code.
5. Upstox standard access tokens may need to be regenerated daily. Follow the current Upstox documentation.

The dashboard keeps the token only in the app session; it does not write it to a file or database. Use a trusted, private deployment. Do not make the app public.

## Instrument keys

Replace the sample keys in the dashboard with valid NSE equity instrument keys from Upstox's official instruments file. The two prefilled values are examples only and must be verified. The app scans at most 30 keys per run.

## Strategy

- Daily completed candles only (today's potentially incomplete candle is excluded).
- EMA20 > EMA50 and close > EMA20.
- RSI 50–65.
- MACD > MACD signal.
- Latest completed volume > 20-day average.
- Stop estimate: close − 1.5 × ATR(14); target estimate: 2R.
- Position size is capped by both a 0.5% (default) risk budget and available capital.

This is not a proven profitable strategy. Backtest and paper-trade for at least 8–12 weeks before considering real trades. The risk calculation does not guarantee the loss will stay within budget because of gaps, slippage, liquidity, and charges.

## Important limitations

- The prototype is a simple rule-based scanner, not a machine-learning model.
- It uses daily candles, so it is intended for swing-trading research, not intraday scalping.
- It does not fetch live quotes, execute trades, or send Telegram alerts.
- It does not account for brokerage, STT, GST, stamp duty, exchange charges, corporate actions, or circuit limits.
- Upstox API terms, market-data rules, rate limits and applicable SEBI/Exchange requirements must be followed.
