"""
triangle_breakout_nifty.py

Main runner script for:
- Scanning NIFTY 50 for opportunities
- Backtesting on one stock
"""

import time
import pandas as pd
import yfinance as yf
from triangle_breakout_scanner import (
    scan_for_triangle_breakout,
    simple_backtest,
    detect_triangle,
    detect_breakout_and_build_trade
)

# -----------------------------
# CONFIG
# -----------------------------
MODE = "scan"              # "scan" or "backtest"
BACKTEST_STOCK = "RELIANCE.NS"
PERIOD = "6mo"
INTERVAL = "1d"

nifty_50_symbols = [
    "RELIANCE.NS","HDFCBANK.NS","ICICIBANK.NS","INFY.NS","TCS.NS","KOTAKBANK.NS",
    "LT.NS","ITC.NS","SBIN.NS","AXISBANK.NS","BAJFINANCE.NS","HINDUNILVR.NS",
    "BHARTIARTL.NS","WIPRO.NS","HCLTECH.NS","ADANIGREEN.NS","ONGC.NS","POWERGRID.NS",
    "NTPC.NS","ASIANPAINT.NS","MARUTI.NS","M&M.NS","SUNPHARMA.NS","ULTRACEMCO.NS",
    "BAJAJFINSV.NS","ADANIPORTS.NS","TITAN.NS","JSWSTEEL.NS","HDFCLIFE.NS","GRASIM.NS",
    "COALINDIA.NS","BRITANNIA.NS","TECHM.NS","DIVISLAB.NS","SHREECEM.NS",
    "EICHERMOT.NS","CIPLA.NS","DRREDDY.NS","NESTLEIND.NS","HEROMOTOCO.NS",
    "BPCL.NS","HINDALCO.NS","TATAMOTORS.NS","TATASTEEL.NS","SBILIFE.NS",
    "INDUSINDBK.NS","ADANIENT.NS","BAJAJ-AUTO.NS","UPL.NS","APOLLOHOSP.NS"
]

# -----------------------------
# SCANNER MODE
# -----------------------------
def run_scanner(symbols, period="6mo", interval="1d"):
    all_trades = []
    for idx, sym in enumerate(symbols, start=1):
        try:
            print(f"[{idx}/{len(symbols)}] {sym} ...")
            df = yf.download(sym, period=period, interval=interval, progress=False, auto_adjust=False)
            time.sleep(0.4)

            if df is None or df.empty:
                print(f"  Skipping {sym}: no data")
                continue
            if len(df) < 30:
                print(f"  Skipping {sym}: not enough rows ({len(df)})")
                continue

            df = df[['Open','High','Low','Close','Volume']].rename(columns=str.lower)
            result = scan_for_triangle_breakout(df, lookback=120)

            if result is None:
                continue
            trades, _ = result
            if trades:
                for t in trades:
                    t['stock'] = sym
                    all_trades.append(t)
        except Exception as e:
            print(f"  Skipping {sym}: {e}")
    return pd.DataFrame(all_trades)

# -----------------------------
# BACKTEST MODE
# -----------------------------
def run_backtest(stock, period="1y", interval="1d"):
    print(f"Backtesting {stock} ...")
    df = yf.download(stock, period=period, interval=interval, progress=False, auto_adjust=False)
    if df is None or df.empty:
        print("No data")
        return pd.DataFrame()
    df = df[['Open','High','Low','Close','Volume']].rename(columns=str.lower)
    trades_df = simple_backtest(df, detect_triangle, detect_breakout_and_build_trade, lookback=120)
    if trades_df.empty:
        print(f"No trades for {stock}")
        return trades_df
    trades_df["stock"] = stock
    win_rate = (trades_df["outcome"] == "win").mean() * 100
    print(f"Total Trades: {len(trades_df)}, Win Rate: {win_rate:.2f}%")
    return trades_df

# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    if MODE == "scan":
        print("Scanning NIFTY 50...\n")
        scan_df = run_scanner(nifty_50_symbols, period=PERIOD, interval=INTERVAL)
        if scan_df.empty:
            print("No opportunities right now.")
        else:
            print(scan_df[['stock','direction','entry','sl','target','rr','score','reasons']])
            scan_df.to_csv("nifty_triangle_opportunities.csv", index=False)
            print("\nSaved to nifty_triangle_opportunities.csv")

    elif MODE == "backtest":
        trades_df = run_backtest(BACKTEST_STOCK, period=PERIOD, interval=INTERVAL)
        if not trades_df.empty:
            trades_df.to_csv(f"{BACKTEST_STOCK}_backtest.csv", index=False)
            print(f"Saved to {BACKTEST_STOCK}_backtest.csv")
