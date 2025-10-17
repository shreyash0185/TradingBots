# nifty_breakout_options_bot_v2.1.py
# ✅ Version 2.1: with India VIX integration

import requests
import pandas as pd
import numpy as np
import time
import math
import argparse
from requests.exceptions import RequestException
from pprint import pprint

# ---------------- CONFIG ----------------
SYMBOL_DEFAULT = "NIFTY"
MIN_PRICE_LIQUID = 0.5
MIN_OI_LIQUID = 200
PCR_BULL_THRESHOLD = 1.0
IV_HIGH_REL = 1.2
SPREAD_GAP_STRIKES = 1
OUTER_WING_DISTANCE = 6
REQUEST_RETRIES = 2
REQUEST_SLEEP = 0.25

# VIX thresholds
VIX_LOW = 13
VIX_HIGH = 20
# ----------------------------------------

# ---------- Fetch option chain ----------
def fetch_option_chain(symbol="NIFTY", timeout=10):
    base = "https://www.nseindia.com"
    api_url = f"https://www.nseindia.com/api/option-chain-indices?symbol={symbol}"
    headers = {"User-Agent": "Mozilla/5.0"}
    session = requests.Session()
    for attempt in range(REQUEST_RETRIES + 1):
        try:
            session.get(base, headers=headers, timeout=timeout)
            time.sleep(REQUEST_SLEEP)
            resp = session.get(api_url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except RequestException:
            if attempt == REQUEST_RETRIES:
                raise
            time.sleep(1.0)
    raise RuntimeError("Failed to fetch option chain")

# ---------- Fetch India VIX ----------
def fetch_vix(timeout=10):
    base = "https://www.nseindia.com"
    api_url = "https://www.nseindia.com/api/quote-derivative?symbol=INDIAVIX"
    headers = {"User-Agent": "Mozilla/5.0"}
    session = requests.Session()
    session.get(base, headers=headers, timeout=timeout)
    time.sleep(0.2)
    resp = session.get(api_url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    vix_val = float(data["underlyingValue"])
    return vix_val

def interpret_vix(vix):
    if vix < VIX_LOW:
        return "LOW", "Calm market → prefer Debit spreads (buy options)"
    elif vix > VIX_HIGH:
        return "HIGH", "High volatility → prefer Credit spreads (sell options)"
    else:
        return "NORMAL", "Normal volatility → use OI/PCR + trend for strategy"

# ---------- Parse JSON -> DataFrame ----------
def json_to_dataframe(j):
    rec = j.get("records", {})
    spot = rec.get("underlyingValue")
    rows = []
    for item in rec.get("data", []):
        strike = item.get("strikePrice")
        ce = item.get("CE") or {}
        pe = item.get("PE") or {}
        rows.append({
            "strike": strike,
            "ce_oi": int(ce.get("openInterest") or 0),
            "ce_oi_ch": int(ce.get("changeinOpenInterest") or 0),
            "ce_lp": float(ce.get("lastPrice") or 0.0),
            "ce_chg": float(ce.get("change") or 0.0),
            "pe_oi": int(pe.get("openInterest") or 0),
            "pe_oi_ch": int(pe.get("changeinOpenInterest") or 0),
            "pe_lp": float(pe.get("lastPrice") or 0.0),
            "pe_chg": float(pe.get("change") or 0.0),
        })
    df = pd.DataFrame(rows).sort_values("strike").reset_index(drop=True)
    return df, spot

# ---------- Utilities ----------
def strike_step(df):
    strikes = sorted(df["strike"].unique())
    if len(strikes) <= 1:
        return 50
    return int(round(np.median(np.diff(strikes))))

def nearest_strike(df, reference):
    strikes = sorted(df["strike"].unique())
    return int(min(strikes, key=lambda x: abs(x - reference)))

def get_last_price(df, strike, side):
    row = df[df["strike"] == strike]
    if row.empty:
        return None
    col = f"{side}_lp"
    price = float(row[col].values[0])
    return price if price and price > MIN_PRICE_LIQUID else None

# ---------- Quadrant Interpreter ----------
def interpret_quadrant(oi_ch, price_ch, side):
    if price_ch > 0 and oi_ch > 0:
        return "Long Buildup (Bullish)"
    if price_ch > 0 and oi_ch < 0:
        return "Short Covering (Strong Bullish, TMG)" if side == "CE" else "Short Covering (Strong Bearish, TMJ)"
    if price_ch < 0 and oi_ch > 0:
        return "Short Buildup (Strong Bearish, TMJ)" if side == "CE" else "Short Buildup (Strong Bullish, TMG)"
    if price_ch < 0 and oi_ch < 0:
        return "Long Unwinding (Weak)"
    return "Neutral"

# ---------- Analysis ----------
def analyze_chain(df, spot):
    step = strike_step(df)
    atm = nearest_strike(df, spot)
    highest_ce_strike = int(df.loc[df["ce_oi"].idxmax(), "strike"])
    highest_pe_strike = int(df.loc[df["pe_oi"].idxmax(), "strike"])
    pcr = df["pe_oi"].sum() / max(df["ce_oi"].sum(), 1)

    ce_row = df[df["strike"] == highest_ce_strike].iloc[0]
    pe_row = df[df["strike"] == highest_pe_strike].iloc[0]
    ce_interpret = interpret_quadrant(ce_row["ce_oi_ch"], ce_row["ce_chg"], "CE")
    pe_interpret = interpret_quadrant(pe_row["pe_oi_ch"], pe_row["pe_chg"], "PE")

    reasons = [f"CE @ {highest_ce_strike}: {ce_interpret}", f"PE @ {highest_pe_strike}: {pe_interpret}"]

    bull, bear = 0, 0
    if "Bullish" in ce_interpret or "Bullish" in pe_interpret: bull += 1
    if "Bearish" in ce_interpret or "Bearish" in pe_interpret: bear += 1
    if pcr > 1: bull += 1; reasons.append(f"PCR {pcr:.2f} > 1 (Bullish)")
    else: bear += 1; reasons.append(f"PCR {pcr:.2f} < 1 (Bearish)")

    if bull - bear >= 2: signal = "Strong Bullish"
    elif bear - bull >= 2: signal = "Strong Bearish"
    elif bull > bear: signal = "Bullish"
    elif bear > bull: signal = "Bearish"
    else: signal = "Neutral"

    return {"spot": spot, "atm": atm, "signal": signal, "reasons": reasons, "step": step}

# ---------- Recommendation (simple) ----------
def recommend(summary, df, vix_flag):
    atm = summary["atm"]; step = int(summary["step"])
    rec = {"strategy": None, "legs": [], "net": None, "max_profit": None, "max_loss": None, "breakeven": None}

    # Bullish case
    if summary["signal"] in ["Bullish", "Strong Bullish"]:
        if vix_flag == "LOW":  # buy debit
            buy = atm; sell = atm + step
            bp, sp = get_last_price(df, buy, "ce"), get_last_price(df, sell, "ce")
            if bp and sp:
                net = bp - sp
                rec.update({"strategy":"Bull Call Spread (debit)",
                            "legs":[{"action":"BUY","side":"CE","strike":buy,"price":bp},
                                    {"action":"SELL","side":"CE","strike":sell,"price":sp}],
                            "net":net,"max_profit":step-net,"max_loss":net,"breakeven":buy+net})
        else:  # normal/high → credit
            short = atm - step; long = short - step
            sp, lp = get_last_price(df, short, "pe"), get_last_price(df, long, "pe")
            if sp and lp:
                net = sp - lp
                rec.update({"strategy":"Bull Put Spread (credit)",
                            "legs":[{"action":"SELL","side":"PE","strike":short,"price":sp},
                                    {"action":"BUY","side":"PE","strike":long,"price":lp}],
                            "net":net,"max_profit":net,"max_loss":step-net,"breakeven":short-net})

    # Bearish case
    elif summary["signal"] in ["Bearish", "Strong Bearish"]:
        if vix_flag == "LOW":  # buy debit
            buy = atm; sell = atm - step
            bp, sp = get_last_price(df, buy, "pe"), get_last_price(df, sell, "pe")
            if bp and sp:
                net = bp - sp
                rec.update({"strategy":"Bear Put Spread (debit)",
                            "legs":[{"action":"BUY","side":"PE","strike":buy,"price":bp},
                                    {"action":"SELL","side":"PE","strike":sell,"price":sp}],
                            "net":net,"max_profit":step-net,"max_loss":net,"breakeven":buy-net})
        else:  # normal/high → credit
            short = atm + step; long = short + step
            sc, lc = get_last_price(df, short, "ce"), get_last_price(df, long, "ce")
            if sc and lc:
                net = sc - lc
                rec.update({"strategy":"Bear Call Spread (credit)",
                            "legs":[{"action":"SELL","side":"CE","strike":short,"price":sc},
                                    {"action":"BUY","side":"CE","strike":long,"price":lc}],
                            "net":net,"max_profit":net,"max_loss":step-net,"breakeven":short+net})

    return rec

# ---------- Main ----------
def main(args):
    data = fetch_option_chain(args.symbol)
    df, spot = json_to_dataframe(data)
    summary = analyze_chain(df, spot)

    vix_val = fetch_vix()
    vix_flag, vix_note = interpret_vix(vix_val)

    print("\n--- Market Volatility (India VIX) ---")
    print(f"Current VIX: {vix_val:.2f}")
    print(f"Interpretation: {vix_flag} → {vix_note}")
    print("-------------------------------------")

    print("\n--- Option-Chain Trend Summary ---")
    print(f"Spot: {summary['spot']}  ATM: {summary['atm']}")
    print(f"Final Trend Signal: >>> {summary['signal']} <<<")
    print("Reasons:")
    for r in summary["reasons"]:
        print(" -",r)

    rec = recommend(summary, df, vix_flag)
    print("\n--- Strategy Recommendation ---")
    print("Recommended strategy:", rec["strategy"])
    for leg in rec["legs"]:
        print(f" - {leg['action']} {leg['side']} {leg['strike']} @ {leg['price']}")
    print(f"Net premium: {rec['net']}")
    print(f"Max profit: {rec['max_profit']}, Max loss: {rec['max_loss']}")
    print(f"Breakeven: {rec['breakeven']}")
    print("----------------------------------")

if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--symbol", default=SYMBOL_DEFAULT)
    args = p.parse_args()
    main(args)
