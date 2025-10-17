# option_chain_final_recommender.py
# Final complete version - trend + strength tags + spread recommender + excel export
# pip install requests pandas numpy openpyxl

import requests
import time
import argparse
import math
import pandas as pd
import numpy as np
from requests.exceptions import RequestException

# ---------------- CONFIG ----------------
SYMBOL_DEFAULT = "NIFTY"
MIN_PRICE_LIQUID = 0.5       # ignore strikes with lastPrice <= this
MIN_OI_LIQUID = 200         # minimum OI to treat strike as liquid for reference
PCR_BULL_THRESHOLD = 1.0
IV_HIGH_REL = 1.2
SPREAD_GAP_STRIKES = 1      # gap between short and long (in strike steps)
OUTER_WING_DISTANCE = 6     # outer wing for iron condor (in strike steps)
REQUEST_RETRIES = 2
REQUEST_SLEEP = 0.25
# ----------------------------------------

# ---------- Fetch option chain ----------
def fetch_option_chain_from_nse(symbol="NIFTY", timeout=10):
    base = "https://www.nseindia.com"
    api_url = f"https://www.nseindia.com/api/option-chain-indices?symbol={symbol}"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept": "application/json, text/plain, */*",
        "Referer": base,
    }
    session = requests.Session()
    # try a couple times (NSE sometimes blocks)
    for attempt in range(REQUEST_RETRIES + 1):
        try:
            session.get(base, headers=headers, timeout=timeout)
            time.sleep(REQUEST_SLEEP)
            resp = session.get(api_url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except RequestException as e:
            if attempt == REQUEST_RETRIES:
                raise
            time.sleep(1.0)
    raise RuntimeError("Failed to fetch option chain")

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
            "ce_iv": float(ce.get("impliedVolatility") or np.nan),
            "pe_oi": int(pe.get("openInterest") or 0),
            "pe_oi_ch": int(pe.get("changeinOpenInterest") or 0),
            "pe_lp": float(pe.get("lastPrice") or 0.0),
            "pe_chg": float(pe.get("change") or 0.0),
            "pe_iv": float(pe.get("impliedVolatility") or np.nan),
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
    """
    side = 'ce' or 'pe' (lowercase)
    Returns None if price <= MIN_PRICE_LIQUID (treat as illiquid)
    """
    row = df[df["strike"] == strike]
    if row.empty:
        return None
    price = float(row[f"{side}_lp"].values[0])
    return price if (price is not None and price > MIN_PRICE_LIQUID) else None

def is_liquid(df, strike, side):
    row = df[df["strike"] == strike]
    if row.empty:
        return False
    oi = int(row[f"{side}_oi"].values[0])
    price = float(row[f"{side}_lp"].values[0])
    return (oi >= MIN_OI_LIQUID) and (price is not None and price > MIN_PRICE_LIQUID)

def weighted_iv(df):
    ce_iv = df["ce_iv"].fillna(0).values
    pe_iv = df["pe_iv"].fillna(0).values
    oi_ce = df["ce_oi"].values
    oi_pe = df["pe_oi"].values
    denom = oi_ce.sum() + oi_pe.sum()
    if denom <= 0:
        return np.nan, np.nan
    wiv = float((ce_iv * oi_ce).sum() + (pe_iv * oi_pe).sum()) / denom
    all_ivs = np.concatenate([df["ce_iv"].dropna().values, df["pe_iv"].dropna().values]) if (df["ce_iv"].notna().any() or df["pe_iv"].notna().any()) else np.array([np.nan])
    median_iv = float(np.nanmedian(all_ivs)) if all_ivs.size>0 else np.nan
    return wiv, median_iv

def compute_max_pain(df):
    strikes = sorted(df["strike"].unique())
    K = df["strike"].values
    ce_oi = df["ce_oi"].values
    pe_oi = df["pe_oi"].values
    best_str = None
    best_val = None
    for S in strikes:
        call_intr = np.maximum(S - K, 0)
        put_intr = np.maximum(K - S, 0)
        pain = (call_intr * ce_oi + put_intr * pe_oi).sum()
        if best_val is None or pain < best_val:
            best_val = pain
            best_str = S
    return int(best_str) if best_str is not None else None

# ---------- Analysis (strength using OI+price matrix) ----------
def analyze_chain(df, spot):
    step = strike_step(df)
    atm = nearest_strike(df, spot)
    highest_ce_strike = int(df.loc[df["ce_oi"].idxmax(), "strike"])
    highest_pe_strike = int(df.loc[df["pe_oi"].idxmax(), "strike"])
    total_ce_oi = int(df["ce_oi"].sum())
    total_pe_oi = int(df["pe_oi"].sum())
    pcr = float(total_pe_oi) / total_ce_oi if total_ce_oi > 0 else float("inf")
    max_pain = compute_max_pain(df)
    wiv, median_iv = weighted_iv(df)

    ce_row = df[df["strike"] == highest_ce_strike].iloc[0]
    pe_row = df[df["strike"] == highest_pe_strike].iloc[0]

    def side_strength(oi_ch, price_ch, side_name):
        if side_name == "CE":
            if oi_ch > 0 and price_ch < 0:
                return "strong_bearish"
            if oi_ch < 0 and price_ch > 0:
                return "strong_bullish"
        else: # PE
            if oi_ch > 0 and price_ch < 0:
                return "strong_bullish"
            if oi_ch < 0 and price_ch > 0:
                return "strong_bearish"
        if oi_ch > 0:
            return "mild"
        if oi_ch < 0:
            return "mild_opposite"
        return "neutral"

    ce_strength = side_strength(int(ce_row["ce_oi_ch"]), float(ce_row["ce_chg"]), "CE")
    pe_strength = side_strength(int(pe_row["pe_oi_ch"]), float(pe_row["pe_chg"]), "PE")

    score = 0
    reasons = []
    # Interpret strengths to a numeric score
    if pe_strength == "strong_bullish":
        score += 2; reasons.append(f"PE strong bullish at {highest_pe_strike}")
    elif pe_strength == "mild":
        score += 1; reasons.append(f"PE mild buying/writing signal at {highest_pe_strike}")
    elif pe_strength == "strong_bearish":
        score -= 2; reasons.append(f"PE strong bearish at {highest_pe_strike}")
    elif pe_strength == "mild_opposite":
        score -= 1; reasons.append(f"PE mild opposite signal at {highest_pe_strike}")

    if ce_strength == "strong_bearish":
        score += 2; reasons.append(f"CE strong bearish (call writing) at {highest_ce_strike}")
    elif ce_strength == "mild":
        score += 1; reasons.append(f"CE mild call-writing signal at {highest_ce_strike}")
    elif ce_strength == "strong_bullish":
        score -= 2; reasons.append(f"CE strong bullish (call covering) at {highest_ce_strike}")
    elif ce_strength == "mild_opposite":
        score -= 1; reasons.append(f"CE mild opposite signal at {highest_ce_strike}")

    # PCR effect
    if pcr > PCR_BULL_THRESHOLD:
        reasons.append(f"PCR (OI) = {pcr:.2f} → bullish bias")
        score += 1
    elif pcr < 1.0:
        reasons.append(f"PCR (OI) = {pcr:.2f} → bearish bias")
        score -= 1

    # MaxPain proximity reduces extremeness
    if max_pain is not None:
        dist = abs(max_pain - spot) / (step if step>0 else 1)
        if dist <= 2:
            reasons.append(f"MaxPain {max_pain} close to spot → expiry magnet / sideways tendency")
            if abs(score) < 3:
                score = 0

    # IV context
    iv_flag = None
    if not np.isnan(wiv) and not np.isnan(median_iv):
        if wiv > median_iv * IV_HIGH_REL:
            iv_flag = "elevated"; reasons.append(f"Weighted IV {wiv:.2f} elevated vs median {median_iv:.2f}")
        else:
            iv_flag = "normal"; reasons.append(f"Weighted IV {wiv:.2f} vs median {median_iv:.2f}")
    else:
        iv_flag = None

    # Map score to labels
    if score >= 3:
        label = "STRONG_BULLISH"
    elif score == 2:
        label = "BULLISH"
    elif score <= -3:
        label = "STRONG_BEARISH"
    elif score == -2:
        label = "BEARISH"
    else:
        label = "NEUTRAL"

    return {
        "spot": float(spot),
        "atm": int(atm),
        "highest_ce_strike": int(highest_ce_strike),
        "highest_pe_strike": int(highest_pe_strike),
        "pcr": float(pcr),
        "max_pain": int(max_pain) if max_pain is not None else None,
        "wiv": float(wiv) if not np.isnan(wiv) else None,
        "median_iv": float(median_iv) if not np.isnan(median_iv) else None,
        "iv_flag": iv_flag,
        "label": label,
        "reasons": reasons,
        "step": int(step),
        "total_ce_oi": total_ce_oi,
        "total_pe_oi": total_pe_oi
    }

# ---------- Strike search helpers ----------
def find_liquid_strike_for_put_sell(df, start_strike, step, attempts=8):
    s = start_strike
    for i in range(attempts):
        if is_liquid(df, s, "pe"):
            return s
        s = s - step
        if s < df["strike"].min(): break
    return None

def find_liquid_strike_for_call_sell(df, start_strike, step, attempts=8):
    s = start_strike
    for i in range(attempts):
        if is_liquid(df, s, "ce"):
            return s
        s = s + step
        if s > df["strike"].max(): break
    return None

# ---------- P/L math ----------
def compute_credit_spread(df, short_strike, long_strike, side):
    short_p = get_last_price(df, short_strike, side)
    long_p = get_last_price(df, long_strike, side)
    if short_p is None or long_p is None:
        return None
    net_credit = short_p - long_p
    width = abs(long_strike - short_strike)
    max_profit = net_credit
    max_loss = width - net_credit
    breakeven = (short_strike - net_credit) if side=="pe" else (short_strike + net_credit)
    return {"short_strike": short_strike, "long_strike": long_strike, "short_p": short_p, "long_p": long_p,
            "net": net_credit, "max_profit": max_profit, "max_loss": max_loss, "breakeven": breakeven}

def compute_debit_spread(df, long_strike, short_strike, side):
    long_p = get_last_price(df, long_strike, side)
    short_p = get_last_price(df, short_strike, side)
    if long_p is None or short_p is None:
        return None
    net_debit = long_p - short_p
    width = abs(short_strike - long_strike)
    max_profit = width - net_debit
    max_loss = net_debit
    breakeven = (long_strike - net_debit) if side=="pe" else (long_strike + net_debit)
    return {"long_strike": long_strike, "short_strike": short_strike, "long_p": long_p, "short_p": short_p,
            "net": net_debit, "max_profit": max_profit, "max_loss": max_loss, "breakeven": breakeven}

# ---------- Recommender ----------
def recommend_strategy(df, analysis):
    atm = analysis["atm"]; step = analysis["step"]
    label = analysis["label"]; iv_flag = analysis["iv_flag"]
    rec = {"strategy": None, "legs": [], "net": None, "max_profit": None, "max_loss": None, "breakeven": None, "notes": []}

    # BULL case
    if label in ("STRONG_BULLISH", "BULLISH"):
        # If strongly bullish & IV normal -> prefer Bull Call (debit)
        if label == "STRONG_BULLISH" and iv_flag == "normal":
            buy_call = nearest_strike(df, atm)
            sell_call = buy_call + SPREAD_GAP_STRIKES * step
            metrics = compute_debit_spread(df, buy_call, sell_call, "ce")
            if metrics:
                rec.update({"strategy":"Bull Call Spread (debit)",
                            "legs":[{"action":"BUY","side":"CE","strike":metrics["long_strike"],"price":metrics["long_p"]},
                                    {"action":"SELL","side":"CE","strike":metrics["short_strike"],"price":metrics["short_p"]}],
                            "net":metrics["net"], "max_profit":metrics["max_profit"], "max_loss":metrics["max_loss"], "breakeven":metrics["breakeven"],
                            "notes":["Debit spread chosen because strong bullish + IV normal", "Exit: target 70% of max profit or TA exit"]})
                return rec
        # default: bull put credit (sell nearer ATM put, buy lower put)
        candidate = analysis["highest_pe_strike"] if analysis["total_pe_oi"] >= MIN_OI_LIQUID else atm - step
        short_put = find_liquid_strike_for_put_sell(df, candidate, step)
        if short_put:
            long_put = short_put - SPREAD_GAP_STRIKES * step
            metrics = compute_credit_spread(df, short_put, long_put, "pe")
            if metrics:
                rec.update({"strategy":"Bull Put Spread (credit)",
                            "legs":[{"action":"SELL","side":"PE","strike":metrics["short_strike"],"price":metrics["short_p"]},
                                    {"action":"BUY","side":"PE","strike":metrics["long_strike"],"price":metrics["long_p"]}],
                            "net":metrics["net"], "max_profit":metrics["max_profit"], "max_loss":metrics["max_loss"], "breakeven":metrics["breakeven"],
                            "notes":["Credit spread chosen (bull bias)","Exit: close if spot drops below short strike or target 70% profit"]})
                return rec
            else:
                rec["notes"].append("Could not compute prices for put spread legs.")
        else:
            rec["notes"].append("No liquid short put found for bull put suggestion.")
        return rec

    # BEAR case
    if label in ("STRONG_BEARISH", "BEARISH"):
        # If strongly bearish & IV normal -> prefer Bear Put (debit)
        if label == "STRONG_BEARISH" and iv_flag == "normal":
            buy_put = nearest_strike(df, atm)
            sell_put = buy_put - SPREAD_GAP_STRIKES * step
            metrics = compute_debit_spread(df, buy_put, sell_put, "pe")
            if metrics:
                rec.update({"strategy":"Bear Put Spread (debit)",
                            "legs":[{"action":"BUY","side":"PE","strike":metrics["long_strike"],"price":metrics["long_p"]},
                                    {"action":"SELL","side":"PE","strike":metrics["short_strike"],"price":metrics["short_p"]}],
                            "net":metrics["net"], "max_profit":metrics["max_profit"], "max_loss":metrics["max_loss"], "breakeven":metrics["breakeven"],
                            "notes":["Debit spread chosen because strong bearish + IV normal","Exit: target 70% or TA exit"]})
                return rec
        # default: bear call credit
        candidate = analysis["highest_ce_strike"] if analysis["total_ce_oi"] >= MIN_OI_LIQUID else atm + step
        short_call = find_liquid_strike_for_call_sell(df, candidate, step)
        if short_call:
            long_call = short_call + SPREAD_GAP_STRIKES * step
            metrics = compute_credit_spread(df, short_call, long_call, "ce")
            if metrics:
                rec.update({"strategy":"Bear Call Spread (credit)",
                            "legs":[{"action":"SELL","side":"CE","strike":metrics["short_strike"],"price":metrics["short_p"]},
                                    {"action":"BUY","side":"CE","strike":metrics["long_strike"],"price":metrics["long_p"]}],
                            "net":metrics["net"], "max_profit":metrics["max_profit"], "max_loss":metrics["max_loss"], "breakeven":metrics["breakeven"],
                            "notes":["Credit spread chosen (bear bias)","Exit: close if spot rises above short strike or target 70% profit"]})
                return rec
            else:
                rec["notes"].append("Could not compute prices for call spread legs.")
        else:
            rec["notes"].append("No liquid short call found for bear call suggestion.")
        return rec

    # NEUTRAL case -> Iron Condor if IV elevated, else small conservative credit spread
    rec["notes"].append("Neutral / sideways branch")
    if analysis["iv_flag"] == "elevated":
        short_put = nearest_strike(df, analysis["atm"] - SPREAD_GAP_STRIKES * step)
        long_put = nearest_strike(df, analysis["atm"] - OUTER_WING_DISTANCE * step)
        short_call = nearest_strike(df, analysis["atm"] + SPREAD_GAP_STRIKES * step)
        long_call = nearest_strike(df, analysis["atm"] + OUTER_WING_DISTANCE * step)
        sp = get_last_price(df, short_put, "pe"); lp = get_last_price(df, long_put, "pe")
        sc = get_last_price(df, short_call, "ce"); lc = get_last_price(df, long_call, "ce")
        if None not in (sp, lp, sc, lc):
            net = (sp - lp) + (sc - lc)
            width = max(abs(short_put - long_put), abs(long_call - short_call))
            max_loss = width - net
            rec.update({"strategy":"Iron Condor (credit)",
                        "legs":[{"action":"SELL","side":"PE","strike":short_put,"price":sp},
                                {"action":"BUY","side":"PE","strike":long_put,"price":lp},
                                {"action":"SELL","side":"CE","strike":short_call,"price":sc},
                                {"action":"BUY","side":"CE","strike":long_call,"price":lc}],
                        "net":net, "max_profit":net, "max_loss":max_loss, "breakeven":(short_put-net, short_call+net),
                        "notes":["IV elevated -> sell wings (Iron Condor)","Exit: if spot breaks either short strike or target 50-60%"]})
            return rec
        else:
            rec["notes"].append("Could not gather prices for iron condor legs.")
            return rec
    else:
        # small conservative bull put
        candidate = analysis["highest_pe_strike"] if analysis["total_pe_oi"] >= MIN_OI_LIQUID else analysis["atm"] - step
        short_put = find_liquid_strike_for_put_sell(df, candidate, step)
        if short_put:
            long_put = short_put - SPREAD_GAP_STRIKES * step
            metrics = compute_credit_spread(df, short_put, long_put, "pe")
            if metrics:
                rec.update({"strategy":"Small Bull Put Spread (conservative credit)",
                            "legs":[{"action":"SELL","side":"PE","strike":metrics["short_strike"],"price":metrics["short_p"]},
                                    {"action":"BUY","side":"PE","strike":metrics["long_strike"],"price":metrics["long_p"]}],
                            "net":metrics["net"], "max_profit":metrics["max_profit"], "max_loss":metrics["max_loss"], "breakeven":metrics["breakeven"],
                            "notes":["Conservative small credit spread for neutral market","Exit: spot below short strike or 60-70% target"]})
                return rec
            else:
                rec["notes"].append("Could not compute conservative spread prices.")
        else:
            rec["notes"].append("No liquid conservative short put found.")
        return rec

# ---------- Pretty printing ----------
def safe_fmt(x, fmt="{:.2f}"):
    return fmt.format(x) if x is not None and (not (isinstance(x, float) and math.isnan(x))) else "NA"

def print_summary(analysis):
    print("\n--- Option-Chain Trend Summary ---")
    print(f"Spot: {analysis['spot']:.2f}   ATM: {analysis['atm']}")
    print(f"Highest CE OI (res): {analysis['highest_ce_strike']}   Highest PE OI (sup): {analysis['highest_pe_strike']}")
    print(f"PCR (by OI): {analysis['pcr']:.2f}   Max Pain: {analysis['max_pain']}")
    print(f"Weighted IV: {safe_fmt(analysis.get('wiv'))}   Median IV: {safe_fmt(analysis.get('median_iv'))}   IV Flag: {analysis.get('iv_flag')}")
    print(f"\nFinal Label: >>> {analysis['label']} <<<")
    print("Reasons / supporting signals:")
    for r in analysis['reasons']:
        print(" -", r)
    print("----------------------------------")

def print_recommendation(rec):
    print("\n--- Strategy Recommendation ---")
    if rec.get("strategy"):
        print("Recommended strategy:", rec["strategy"])
        print("Legs:")
        for leg in rec["legs"]:
            print(f"  - {leg['action']} {leg['side']} {leg['strike']} @ {leg['price']:.2f}")
        if rec["net"] is not None:
            print(f"Net premium (credit positive / debit positive): {rec['net']:.2f}")
            print(f"Max profit: {rec['max_profit']:.2f}, Max loss: {rec['max_loss']:.2f}")
            print(f"Breakeven(s): {rec['breakeven']}")
    else:
        print("No clear recommendation.")
    if rec.get("notes"):
        print("Notes:")
        for n in rec["notes"]:
            print(" -", n)
    print("----------------------------------")

# ---------- Main ----------
def main(args):
    try:
        raw = fetch_option_chain_from_nse(args.symbol)
    except Exception as e:
        print("Failed to fetch option chain:", e)
        return

    df, spot = json_to_dataframe(raw)
    analysis = analyze_chain(df, spot)
    print_summary(analysis)
    rec = recommend_strategy(df, analysis)
    print_recommendation(rec)

    if args.save_excel:
        out = args.save_excel
        try:
            with pd.ExcelWriter(out, engine="openpyxl", mode="w") as writer:
                df.to_excel(writer, sheet_name="option_chain", index=False)
                pd.DataFrame([analysis]).to_excel(writer, sheet_name="summary", index=False)
                # convert rec dict into flat row for excel
                rec_row = {k: (str(v) if not isinstance(v, (int,float)) else v) for k,v in rec.items()}
                pd.DataFrame([rec_row]).to_excel(writer, sheet_name="recommendation", index=False)
            print("Saved option_chain, summary, recommendation to", out)
        except Exception as e:
            print("Failed to save excel:", e)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default=SYMBOL_DEFAULT, help="Index symbol (NIFTY / BANKNIFTY)")
    parser.add_argument("--save_excel", default=None, help="Save snapshot+summary+recommendation to Excel file")
    args = parser.parse_args()
    main(args)
