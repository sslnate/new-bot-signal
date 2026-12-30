# BTC 15-Minute Kalshi Signal Bot (Updated)

A read-only Streamlit dashboard that polls public market-data endpoints and produces rule-based signals for Kalshi's 15-minute BTC markets (`KXBTC15M`).

## What's New

- **12-minute prediction lock:** The bot does **not** issue an UP / DOWN / REVERSAL prediction until 12 minutes have elapsed in the 15-minute window (i.e., ≤ 3 minutes remaining before close). During the first 12 minutes, it stays in **WAITING** mode while showing live prices, charts, and a countdown.
- **Reversal / flip signal:** Detects early signs of a bullish or bearish flip using:
  - Recent 1m EMA9/EMA21 crossovers
  - MACD histogram / signal-line flips
  - RSI rebounds from oversold (≤ 35) or rejections from overbought (≥ 65)
  - 3m momentum opposing the 15m trend
  - Price crossing the Kalshi strike
  When a reversal is detected after the 12-minute mark, it overrides the standard signal with `REVERSAL SIGNAL: FLIPPING UP ↑` or `FLIPPING DOWN ↓`. Before 12 minutes, it appears under **Reversal Watch**.

## Install and run (Windows)

1. Install Python 3.11+ from https://www.python.org/downloads/windows/ (enable **Add Python to PATH**).
2. Extract the folder to a normal directory, such as `C:\BTC-Kalshi-Bot`.
3. Install dependencies: `pip install -r requirements.txt`
4. Run: `streamlit run app.py`
5. Streamlit opens the dashboard in your browser at `http://localhost:8501`.

## Important limits

- Read-only signal dashboard. Does not place trades or require API keys.
- Signals are heuristic, not calibrated probabilities or financial advice.
- Always confirm the market's exact strike, settlement source, and close time on Kalshi.
