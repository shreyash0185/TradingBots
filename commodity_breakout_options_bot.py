# commodity_breakout_options_bot.py

import requests
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
import time
import math

# ------------------ Fetch MCX Option Chain HTML or JSON ------------------
def fetch_mcx_option_chain(symbol="CRUDEOIL"):
    """
    Fetch option chain page / JSON from MCX for the given commodity symbol.
    """
    # MCX option chain page URL (web interface) — using known MCX option chain page
    base = "https://www.mcxindia.com"
    # Option chain page uses query param ?Underlying=CRUDEOIL etc. (need to verify)
    url = f"{base}/market-data/option-chain?Underlying={symbol}"
    
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    return resp.text  # return HTML

# ------------------ Parse HTML Option Chain to DataFrame ------------------
def parse_mcx_option_chain(html):
    """
    Parse MCX option chain HTML to extract strikes, CE / PE OI, last price, change, etc.
    Returns DataFrame and spot price (if available).
    """
    soup = BeautifulSoup(html, "html.parser")
    # You will need to inspect the HTML structure of MCX option chain page (tables, class names)
    # Here's a skeleton — you must adapt based on actual HTML.

    # Example: find spot price
    spot = None
    # Might be in a span / label, e.g.
    sp_tag = soup.find("span", {"id": "UnderlyingValue"})
    if sp_tag:
        try:
            spot = float(sp_tag.text.strip().replace(",", ""))
        except:
            spot = None

    # parse table rows for calls & puts
    table = soup.find("table", {"id": "optionChainTable"})
    rows = []
    if table:
        for tr in table.find_all("tr")[1:]:
            cols = tr.find_all("td")
            if len(cols) < 10:
                continue
            # adapt column indices
            # For example:
            # 0: CE OI, 1: CE change OI, 2: CE LTP, 3: CE change, ... strike ... then PE columns
            try:
                ce_oi = float(cols[0].text.strip().replace(",", ""))
                ce_oi_ch = float(cols[1].text.strip().replace(",", ""))
                ce_ltp = float(cols[2].text.strip().replace(",", ""))
                ce_ch = float(cols[3].text.strip().replace(",", ""))
                strike = float(cols[4].text.strip().replace(",", ""))
                pe_ltp = float(cols[6].text.strip().replace(",", ""))
                pe_ch = float(cols[7].text.strip().replace(",", ""))
                pe_oi_ch = float(cols[8].text.strip().replace(",", ""))
                pe_oi = float(cols[9].text.strip().replace(",", ""))
            except Exception as e:
                continue

            rows.append({
                "strike": strike,
                "ce_oi": ce_oi,
                "ce_oi_change": ce_oi_ch,
                "ce_lastPrice": ce_ltp,
                "ce_price_change": ce_ch,
                "pe_oi": pe_oi,
                "pe_oi_change": pe_oi_ch,
                "pe_lastPrice": pe_ltp,
                "pe_price_change": pe_ch
            })

    df = pd.DataFrame(rows)
    return df, spot

# ------------------ Quadrant / Interpret / Analyze / Recommend / Margin functions as before ------------------
def interpret_quadrant(oi_ch, price_ch, side):
    if price_ch > 0 and oi_ch > 0:
        return "Long Buildup (Bullish)"
    if price_ch > 0 and oi_ch < 0:
        if side == "CE":
            return "Short Covering (Strong Bullish)"
        else:
            return "Short Covering (Strong Bearish)"
    if price_ch < 0 and oi_ch > 0:
        if side == "CE":
            return "Short Buildup (Strong Bearish)"
        else:
            return "Short Buildup (Strong Bullish)"
    if price_ch < 0 and oi_ch < 0:
        return "Long Unwinding (Weak)"
    return "Neutral"

def analyze(df, spot):
    strikes = sorted(df["strike"].unique())
    step = np.median(np.diff(strikes)) if len(strikes) > 1 else 100
    atm = min(strikes, key=lambda x: abs(x-spot)) if spot is not None else None
    # pick the highest OI rows
    ce_row = df.loc[df["ce_oi"].idxmax()]
    pe_row = df.loc[df["pe_oi"].idxmax()]

    ce_interpret = interpret_quadrant(ce_row["ce_oi_change"], ce_row["ce_price_change"], "CE")
    pe_interpret = interpret_quadrant(pe_row["pe_oi_change"], pe_row["pe_price_change"], "PE")

    reasons = [f"CE @ {ce_row['strike']}: {ce_interpret}", f"PE @ {pe_row['strike']}: {pe_interpret}"]

    bull, bear = 0, 0
    if "Bullish" in ce_interpret or "Bullish" in pe_interpret:
        bull += 1
    if "Bearish" in ce_interpret or "Bearish" in pe_interpret:
        bear += 1

    pcr = df["pe_oi"].sum() / max(df["ce_oi"].sum(), 1)
    if pcr > 1:
        bull += 1
        reasons.append(f"PCR {pcr:.2f} > 1 (Bullish)")
    else:
        bear += 1
        reasons.append(f"PCR {pcr:.2f} < 1 (Bearish)")

    if bull - bear >= 2:
        signal = "Strong Bullish"
    elif bear - bull >= 2:
        signal = "Strong Bearish"
    elif bull > bear:
        signal = "Bullish"
    elif bear > bull:
        signal = "Bearish"
    else:
        signal = "Neutral"

    return {"spot": spot, "atm": atm, "signal": signal, "reasons": reasons, "step": step}

def recommend(summary, df):
    atm = summary["atm"]
    step = int(summary["step"])
    rec = {"strategy": None, "legs": [], "net": None, "max_profit": None, "max_loss": None, "breakeven": None}

    if summary["signal"] in ["Bullish", "Strong Bullish"]:
        short = atm - step
        long = short - step
        sp = float(df.loc[df["strike"] == short, "pe_lastPrice"].iloc[0])
        lp = float(df.loc[df["strike"] == long, "pe_lastPrice"].iloc[0])
        net = sp - lp
        rec.update({
            "strategy": "Bull Put Spread (credit)",
            "legs": [
                {"action": "SELL", "side": "PE", "strike": short, "price": sp},
                {"action": "BUY",  "side": "PE", "strike": long,  "price": lp}
            ],
            "net": net,
            "max_profit": net,
            "max_loss": step - net,
            "breakeven": short - net
        })

    elif summary["signal"] in ["Bearish", "Strong Bearish"]:
        short = atm + step
        long = short + step
        sc = float(df.loc[df["strike"] == short, "ce_lastPrice"].iloc[0])
        lc = float(df.loc[df["strike"] == long, "ce_lastPrice"].iloc[0])
        net = sc - lc
        rec.update({
            "strategy": "Bear Call Spread (credit)",
            "legs": [
                {"action": "SELL", "side": "CE", "strike": short, "price": sc},
                {"action": "BUY",  "side": "CE", "strike": long,  "price": lc}
            ],
            "net": net,
            "max_profit": net,
            "max_loss": step - net,
            "breakeven": short + net
        })
    else:
        short_put = atm - step; long_put = short_put - step
        short_call = atm + step; long_call = short_call + step
        sp = float(df.loc[df["strike"] == short_put, "pe_lastPrice"].iloc[0])
        lp = float(df.loc[df["strike"] == long_put, "pe_lastPrice"].iloc[0])
        sc = float(df.loc[df["strike"] == short_call, "ce_lastPrice"].iloc[0])
        lc = float(df.loc[df["strike"] == long_call, "ce_lastPrice"].iloc[0])
        net = (sp - lp) + (sc - lc)
        rec.update({
            "strategy": "Iron Condor (credit)",
            "legs": [
                {"action": "SELL", "side": "PE", "strike": short_put, "price": sp},
                {"action": "BUY",  "side": "PE", "strike": long_put,  "price": lp},
                {"action": "SELL", "side": "CE", "strike": short_call, "price": sc},
                {"action": "BUY",  "side": "CE", "strike": long_call,  "price": lc}
            ],
            "net": net,
            "max_profit": net,
            "max_loss": step - net,
            "breakeven": (short_put - net, short_call + net)
        })
    return rec

def estimate_margin(rec, lot_size=100):
    if not rec or rec.get("max_loss") is None:
        return None
    return rec["max_loss"] * lot_size

# ------------------ Main ------------------
if __name__ == "__main__":
    commodity_symbol = "CRUDEOIL"  # choose appropriate MCX underlying symbol

    html = fetch_mcx_option_chain(commodity_symbol)
    df, spot = parse_mcx_option_chain(html)

    if df.empty or spot is None:
        print("Failed to parse option chain or get spot price.")
        exit(1)

    summary = analyze(df, spot)

    print(f"--- {commodity_symbol} Option Chain Trend Summary ---")
    print(f"Spot: {summary['spot']}  ATM: {summary['atm']}")
    print(f"Final Trend Signal: >>> {summary['signal']} <<<")
    print("Reasons:")
    for r in summary["reasons"]:
        print(" -", r)

    rec = recommend(summary, df)
    print("\n--- Strategy Recommendation ---")
    print("Strategy:", rec["strategy"])
    for leg in rec["legs"]:
        print(f"  {leg['action']} {leg['side']} {leg['strike']} @ {leg['price']}")
    print(f"Net premium: {rec['net']}, Max profit: {rec['max_profit']}, Max loss: {rec['max_loss']}")
    print(f"Breakeven: {rec['breakeven']}")

    margin = estimate_margin(rec, lot_size=100)
    print("\n--- Margin Check ---")
    if margin is not None:
        if margin <= 50000:
            print(f"✅ Trade possible in ₹50,000 (estimated margin = {margin:.2f})")
        else:
            print(f"❌ Requires higher margin (estimated margin = {margin:.2f})")
    else:
        print("Margin estimation not available.")
 