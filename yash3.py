#!/usr/bin/env python3
# nifty_breakout_options_bot_v2.py - Version 2 (complete)
# - Live NSE option-chain fetch
# - Trend analysis with TMJ/TMG quadrant language
# - Ideal spread recommender (credit/debit) with liquidity filters
# - Exit evaluator (profit/stop/spot-breach)
# - P&L simulation for spot moves
# - Adjustment suggestions: compound on profit, hedge on loss + simulation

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
MIN_PRICE_LIQUID = 0.5       # ignore strikes with lastPrice <= this
MIN_OI_LIQUID = 200          # minimum OI to treat strike as liquid for reference
PCR_BULL_THRESHOLD = 1.0
IV_HIGH_REL = 1.2
SPREAD_GAP_STRIKES = 1       # gap between short and long (in strike steps)
OUTER_WING_DISTANCE = 6      # outer wing for iron condor (in strike steps)
REQUEST_RETRIES = 2
REQUEST_SLEEP = 0.25

# Adjustment parameters
PROFIT_ADD_THRESHOLD = 0.5      # add compound credit when reaching 50% of max profit
LOSS_HEDGE_THRESHOLD  = 0.4     # hedge when loss reaches 40% of max loss
ADVERSE_SPOT_BUFFER   = 0       # buffer for spot breach
ADJUST_MAX_ATTEMPTS   = 4       # attempts to find liquid strike for adjustments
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
    Return last price or None if illiquid
    """
    row = df[df["strike"] == strike]
    if row.empty:
        return None
    col = f"{side}_lp"
    if col not in row:
        return None
    price = float(row[col].values[0])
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

# ---------- Quadrant Interpreter ----------
def interpret_quadrant(oi_ch, price_ch, side):
    if price_ch > 0 and oi_ch > 0:
        return "Long Buildup (Bullish)"
    if price_ch > 0 and oi_ch < 0:
        if side == "CE":
            return "Short Covering (Strong Bullish, TMG)"
        else:
            return "Short Covering (Strong Bearish, TMJ)"
    if price_ch < 0 and oi_ch > 0:
        if side == "CE":
            return "Short Buildup (Strong Bearish, TMJ)"
        else:
            return "Short Buildup (Strong Bullish, TMG)"
    if price_ch < 0 and oi_ch < 0:
        return "Long Unwinding (Weak)"
    return "Neutral"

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

    ce_interpret = interpret_quadrant(int(ce_row["ce_oi_ch"]), float(ce_row["ce_chg"]), "CE")
    pe_interpret = interpret_quadrant(int(pe_row["pe_oi_ch"]), float(pe_row["pe_chg"]), "PE")

    reasons = []
    reasons.append(f"CE @ {highest_ce_strike}: {ce_interpret}")
    reasons.append(f"PE @ {highest_pe_strike}: {pe_interpret}")

    score = 0
    # Use mapping described earlier
    if "Bullish" in ce_interpret: score += 1
    if "Bullish" in pe_interpret: score += 1
    if "Bearish" in ce_interpret: score -= 1
    if "Bearish" in pe_interpret: score -= 1

    if pcr > PCR_BULL_THRESHOLD:
        reasons.append(f"PCR (OI) = {pcr:.2f} → bullish bias")
        score += 1
    elif pcr < 1.0:
        reasons.append(f"PCR (OI) = {pcr:.2f} → bearish bias")
        score -= 1

    # MaxPain proximity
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
        if s < df["strike"].min(): break
        if is_liquid(df, s, "pe"):
            return s
        s = s - step
    return None

def find_liquid_strike_for_call_sell(df, start_strike, step, attempts=8):
    s = start_strike
    for i in range(attempts):
        if s > df["strike"].max(): break
        if is_liquid(df, s, "ce"):
            return s
        s = s + step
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
                            "notes":["Debit spread chosen because strong bullish + IV normal"]})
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
                            "notes":["Debit spread chosen because strong bearish + IV normal"]})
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

# ---------- Exit evaluation ----------
TAKE_PROFIT_PCT = 0.7
STOP_LOSS_PCT = 0.5
SPOT_BREACH_EXIT = True

def evaluate_exit(df, analysis, rec):
    if not rec or not rec.get("strategy"):
        return {"action":"NONE", "reason":"No recommendation", "current_net": None}
    spot = analysis["spot"]
    strat = rec["strategy"].lower()
    legs = rec.get("legs", [])
    entry_net = rec.get("net")
    current_net = None
    signed_pnl = 0.0
    max_profit = rec.get("max_profit") or 0
    max_loss = rec.get("max_loss") or 0

    def cur_price(leg):
        side = leg["side"].lower()
        strike = leg["strike"]
        return get_last_price(df, strike, side)

    if len(legs) == 2:
        short_leg = next((l for l in legs if l["action"].upper() == "SELL"), None)
        long_leg = next((l for l in legs if l["action"].upper() == "BUY"), None)
        if short_leg and long_leg:
            short_p_now = cur_price(short_leg)
            long_p_now = cur_price(long_leg)
            if short_p_now is None or long_p_now is None:
                return {"action":"KEEP", "reason":"Live prices missing for legs; cannot evaluate exit", "current_net": None, "current_spot": spot}
            current_net = short_p_now - long_p_now
            if "debit" in strat:
                current_debit = long_p_now - short_p_now
                signed_pnl = entry_net - current_debit  # positive = profit (debit reduced)
            else:
                signed_pnl = entry_net - current_net  # positive = profit (credit eroded)
        else:
            return {"action":"KEEP", "reason":"Unexpected leg structure", "current_net": None, "current_spot": spot}
    else:
        short_sum = 0.0; long_sum = 0.0
        for leg in legs:
            pnow = cur_price(leg)
            if pnow is None:
                return {"action":"KEEP", "reason":"Live price missing for multi-leg", "current_net": None, "current_spot": spot}
            if leg["action"].upper() == "SELL":
                short_sum += pnow
            else:
                long_sum += pnow
        current_net = short_sum - long_sum
        signed_pnl = entry_net - current_net

    pnl_pct_of_max = signed_pnl / max_profit if max_profit and max_profit !=0 else None

    loss_pct_of_max = None
    if max_loss and max_loss != 0:
        if "debit" in strat:
            # For debit: current loss approximated as current_debit
            # We don't have current_debit here separately; approximate loss_pct_of_max by (max_loss - signed_pnl)/max_loss? Simpler:
            loss_pct_of_max = (max_loss - (signed_pnl if signed_pnl>0 else 0)) / max_loss
            # not exact, but usable heuristic
        else:
            # For credit: if current_net > entry_net, loss_so_far = current_net - entry_net
            if current_net is not None:
                loss_so_far = (current_net - entry_net) if current_net > entry_net else 0.0
                loss_pct_of_max = loss_so_far / max_loss if max_loss else None

    # Spot breach
    short_leg = next((l for l in legs if l['action'].upper()=='SELL'), None)
    if short_leg:
        short_strike = short_leg['strike']; side_short = short_leg['side'].lower()
        if SPOT_BREACH_EXIT:
            if side_short == 'pe' and spot <= short_strike - ADVERSE_SPOT_BUFFER:
                return {"action":"EXIT_IMMEDIATELY", "reason":f"Spot {spot:.2f} breached short put {short_strike}", "current_net": current_net, "pnl": signed_pnl, "pnl_pct_of_max": pnl_pct_of_max, "loss_pct_of_max": loss_pct_of_max, "current_spot": spot}
            if side_short == 'ce' and spot >= short_strike + ADVERSE_SPOT_BUFFER:
                return {"action":"EXIT_IMMEDIATELY", "reason":f"Spot {spot:.2f} breached short call {short_strike}", "current_net": current_net, "pnl": signed_pnl, "pnl_pct_of_max": pnl_pct_of_max, "loss_pct_of_max": loss_pct_of_max, "current_spot": spot}

    if pnl_pct_of_max is not None and pnl_pct_of_max >= TAKE_PROFIT_PCT:
        return {"action":"TAKE_PROFIT", "reason":f"Profit target reached ({pnl_pct_of_max*100:.1f}% of max)", "current_net": current_net, "pnl": signed_pnl, "pnl_pct_of_max": pnl_pct_of_max, "loss_pct_of_max": loss_pct_of_max, "current_spot": spot}

    if loss_pct_of_max is not None and loss_pct_of_max >= STOP_LOSS_PCT:
        return {"action":"CUT_LOSS", "reason":f"Loss reached {loss_pct_of_max*100:.1f}% of max loss", "current_net": current_net, "pnl": signed_pnl, "pnl_pct_of_max": pnl_pct_of_max, "loss_pct_of_max": loss_pct_of_max, "current_spot": spot}

    return {"action":"KEEP", "reason":"No exit condition met", "current_net": current_net, "pnl": signed_pnl, "pnl_pct_of_max": pnl_pct_of_max, "loss_pct_of_max": loss_pct_of_max, "current_spot": spot}

def print_exit_suggestion(s):
    print("\n--- Exit Suggestion ---")
    print("Action:", s.get("action"))
    print("Reason:", s.get("reason"))
    if s.get("current_net") is not None:
        print(f"Current net premium: {s['current_net']:.2f}")
    if s.get("pnl") is not None:
        print(f"Estimated P&L: {s['pnl']:.2f}")
    if s.get("pnl_pct_of_max") is not None:
        print(f"P&L as % of max profit: {s['pnl_pct_of_max']*100:.1f}%")
    if s.get("loss_pct_of_max") is not None:
        print(f"Loss as % of max loss: {s['loss_pct_of_max']*100:.1f}%")
    print("----------------------------------")

# ---------- Simulation of future P&L ----------
def simulate_pnl(df, rec, spot, step, move_range=200, move_step=50):
    if not rec or not rec.get("strategy") or not rec.get("legs"):
        return []
    legs = rec["legs"]
    entry_net = rec.get("net", 0)
    results = []
    for d in range(-move_range, move_range+1, move_step):
        test_spot = spot + d
        payoff = 0.0
        for leg in legs:
            side = leg["side"].lower()
            strike = leg["strike"]
            action = leg["action"].upper()
            if side == "pe":
                intrinsic = max(strike - test_spot, 0)
            else:
                intrinsic = max(test_spot - strike, 0)
            leg_value = intrinsic
            payoff += (-leg_value if action=="SELL" else leg_value)
        if "credit" in rec["strategy"].lower():
            pnl = payoff + entry_net
        elif "debit" in rec["strategy"].lower():
            pnl = payoff - entry_net
        else:
            pnl = payoff + entry_net
        results.append({"spot": test_spot, "pnl": pnl})
    return results

def print_simulation(results):
    if not results:
        print("No simulation results.")
        return
    print("\n--- Projected P&L Simulation (expiry intrinsic approx) ---")
    print(f"{'Spot':>10} | {'P&L':>10}")
    print("-"*25)
    for row in results:
        print(f"{row['spot']:>10.2f} | {row['pnl']:>10.2f}")
    print("----------------------------------")

# ---------- Adjustments: profit compound & loss hedge ----------
def find_next_liquid_strike(df, start, step, direction="below", attempts=ADJUST_MAX_ATTEMPTS, side="pe"):
    s = start
    for i in range(attempts):
        if s < df['strike'].min() or s > df['strike'].max(): break
        if is_liquid(df, s, side):
            return s
        s = s - step if direction=="below" else s + step
    return None

def adjust_on_profit(df, analysis, rec, take_profit_pct=PROFIT_ADD_THRESHOLD):
    if not rec or not rec.get("strategy"):
        return None
    strategy = rec["strategy"].lower()
    if "credit" not in strategy:
        return None
    exit_eval = evaluate_exit(df, analysis, rec)
    pnl_pct = exit_eval.get("pnl_pct_of_max") or 0.0
    if pnl_pct < take_profit_pct:
        return None
    short_leg = next((l for l in rec['legs'] if l['action'].upper()=="SELL"), None)
    if not short_leg:
        return None
    side = short_leg['side'].lower()
    short_strike = short_leg['strike']
    step = analysis['step']

    if side == "pe":
        sell_strike = find_next_liquid_strike(df, short_strike, step, direction="above", attempts=ADJUST_MAX_ATTEMPTS, side="pe")
        if not sell_strike:
            sell_strike = find_next_liquid_strike(df, short_strike, step, direction="below", attempts=ADJUST_MAX_ATTEMPTS, side="pe")
        if not sell_strike: return {"action":"NO_ADJUST", "reason":"No liquid strike for compounding"}
        buy_strike = sell_strike - step
        sell_price = get_last_price(df, sell_strike, "pe"); buy_price = get_last_price(df, buy_strike, "pe")
    else:
        sell_strike = find_next_liquid_strike(df, short_strike, step, direction="below", attempts=ADJUST_MAX_ATTEMPTS, side="ce")
        if not sell_strike:
            sell_strike = find_next_liquid_strike(df, short_strike, step, direction="above", attempts=ADJUST_MAX_ATTEMPTS, side="ce")
        if not sell_strike: return {"action":"NO_ADJUST", "reason":"No liquid strike for compounding"}
        buy_strike = sell_strike + step
        sell_price = get_last_price(df, sell_strike, "ce"); buy_price = get_last_price(df, buy_strike, "ce")

    if sell_price is None or buy_price is None:
        return {"action":"NO_ADJUST", "reason":"Prices missing for compound spread"}

    added_net = sell_price - buy_price
    added_width = abs(buy_strike - sell_strike)
    added_max_profit = added_net
    added_max_loss = added_width - added_net

    return {
        "action":"ADD_CREDIT_SPREAD",
        "side": side,
        "sell_strike": sell_strike,
        "buy_strike": buy_strike,
        "sell_price": sell_price,
        "buy_price": buy_price,
        "added_net": added_net,
        "added_max_profit": added_max_profit,
        "added_max_loss": added_max_loss,
        "note": f"Compound gains: sell additional {side.upper()} spread at {sell_strike}/{buy_strike}"
    }

def adjust_on_loss(df, analysis, rec, loss_threshold=LOSS_HEDGE_THRESHOLD):
    if not rec or not rec.get("strategy"):
        return None
    exit_eval = evaluate_exit(df, analysis, rec)
    loss_pct = exit_eval.get("loss_pct_of_max") or 0.0
    spot = analysis["spot"]
    step = analysis["step"]
    short_leg = next((l for l in rec['legs'] if l['action'].upper()=="SELL"), None)
    if not short_leg:
        return None
    side = short_leg['side'].lower()
    short_strike = short_leg['strike']
    breached = (side=="pe" and spot <= short_strike - ADVERSE_SPOT_BUFFER) or (side=="ce" and spot >= short_strike + ADVERSE_SPOT_BUFFER)
    if loss_pct < loss_threshold and not breached:
        return None

    if side == "pe":
        long_leg = next((l for l in rec['legs'] if l['action'].upper()=="BUY" and l['side'].lower()=="pe"), None)
        start = long_leg['strike'] - step if long_leg else short_strike - (2*step)
        protect_strike = find_next_liquid_strike(df, start, step, direction="below", attempts=ADJUST_MAX_ATTEMPTS, side="pe")
        protect_price = get_last_price(df, protect_strike, "pe") if protect_strike else None
        if protect_strike and protect_price:
            return {"action":"BUY_PROTECTIVE_PUT","protect_strike": protect_strike,"protect_price": protect_price,"note": f"Buy PE {protect_strike} to limit downside."}
    else:
        long_leg = next((l for l in rec['legs'] if l['action'].upper()=="BUY" and l['side'].lower()=="ce"), None)
        start = long_leg['strike'] + step if long_leg else short_strike + (2*step)
        protect_strike = find_next_liquid_strike(df, start, step, direction="above", attempts=ADJUST_MAX_ATTEMPTS, side="ce")
        protect_price = get_last_price(df, protect_strike, "ce") if protect_strike else None
        if protect_strike and protect_price:
            return {"action":"BUY_PROTECTIVE_CALL","protect_strike": protect_strike,"protect_price": protect_price,"note": f"Buy CE {protect_strike} to limit upside risk."}
    return {"action":"NO_ADJUST", "reason":"No suitable protective strike found"}

def simulate_adjustment_effect(df, analysis, rec, adjustment):
    if not adjustment:
        return None
    new_rec = rec.copy()
    if adjustment.get("action") == "ADD_CREDIT_SPREAD":
        added_net = adjustment.get("added_net", 0)
        added_width = abs(adjustment["buy_strike"] - adjustment["sell_strike"])
        orig_width = abs(rec['legs'][0]['strike'] - rec['legs'][1]['strike']) if len(rec['legs'])>=2 else 0
        new_net = (rec.get("net") or 0) + added_net
        new_width = orig_width + added_width
        new_max_loss = new_width - new_net
        new_max_profit = (rec.get("max_profit") or 0) + added_net
        new_rec.update({"sim_net": new_net, "sim_max_profit": new_max_profit, "sim_max_loss": new_max_loss})
        return new_rec
    if adjustment.get("action") in ("BUY_PROTECTIVE_PUT","BUY_PROTECTIVE_CALL"):
        protect_price = adjustment.get("protect_price") or 0
        new_net = (rec.get("net") or 0) - protect_price
        new_max_loss = max((rec.get("max_loss") or 0) - protect_price, 0)
        new_max_profit = max((rec.get("max_profit") or 0) - protect_price, 0)
        new_rec.update({"sim_net": new_net, "sim_max_profit": new_max_profit, "sim_max_loss": new_max_loss})
        return new_rec
    return {"action":"NO_SIM", "reason":"Unhandled adjustment type"}

# ---------- Printing helpers ----------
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

    exit_sugg = evaluate_exit(df, analysis, rec)
    print_exit_suggestion(exit_sugg)

    sim = simulate_pnl(df, rec, analysis["spot"], analysis["step"], move_range=200, move_step=50)
    print_simulation(sim)

    # Adjustment suggestions
    profit_adj = adjust_on_profit(df, analysis, rec)
    loss_adj = adjust_on_loss(df, analysis, rec)

    print("\n--- Adjustment Suggestions ---")
    if profit_adj:
        print("Profit-side adjustment suggested:")
        pprint(profit_adj)
        sim_adj = simulate_adjustment_effect(df, analysis, rec, profit_adj)
        print("Simulated effect of profit adjustment:")
        pprint(sim_adj)
    else:
        print("No profit compounding suggestion.")

    if loss_adj:
        print("Loss-side adjustment suggested:")
        pprint(loss_adj)
        sim_adj2 = simulate_adjustment_effect(df, analysis, rec, loss_adj)
        print("Simulated effect of loss adjustment:")
        pprint(sim_adj2)
    else:
        print("No loss-hedge suggestion.")
    print("----------------------------------")

    # Optional: save to Excel if requested
    if args.save_excel:
        out = args.save_excel
        try:
            with pd.ExcelWriter(out, engine="openpyxl", mode="w") as writer:
                df.to_excel(writer, sheet_name="option_chain", index=False)
                pd.DataFrame([analysis]).to_excel(writer, sheet_name="summary", index=False)
                pd.DataFrame([rec]).to_excel(writer, sheet_name="recommendation", index=False)
                if profit_adj:
                    pd.DataFrame([profit_adj]).to_excel(writer, sheet_name="profit_adjust", index=False)
                if loss_adj:
                    pd.DataFrame([loss_adj]).to_excel(writer, sheet_name="loss_adjust", index=False)
            print("Saved snapshot + summary + recommendation to", out)
        except Exception as e:
            print("Failed to save excel:", e)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--symbol", default=SYMBOL_DEFAULT, help="Index symbol (NIFTY/BANKNIFTY)")
    p.add_argument("--save_excel", default=None, help="Save snapshot+summary+recommendation to Excel file")
    args = p.parse_args()
    main(args)
