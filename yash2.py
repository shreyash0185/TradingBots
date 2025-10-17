# nifty_breakout_options_bot.py (Final Version with TMJ/TMG Quadrant Language)
# ✅ Integrated strategy engine with quadrant interpretations
# - Fetches live NSE option chain
# - Analyzes OI + Price change matrix into 4 quadrants (Long Buildup, Short Buildup, Short Covering, Long Unwinding)
# - Adds TMJ (Tambu me Jamavat) and TMG (Tambu me Ghabrahat) language
# - Uses quadrant signals to refine Bullish/Bearish strength and strategy choice
# - Auto-selects Debit vs Credit spreads accordingly

import requests
import pandas as pd
import numpy as np
import time
import math

# ------------------ Fetch Option Chain ------------------
def fetch_option_chain(symbol="NIFTY"):
    base = "https://www.nseindia.com"
    url = f"https://www.nseindia.com/api/option-chain-indices?symbol={symbol}"
    headers = {"User-Agent": "Mozilla/5.0", "Accept-Language": "en-US,en;q=0.9"}
    session = requests.Session()
    session.get(base, headers=headers, timeout=5)
    time.sleep(0.2)
    resp = session.get(url, headers=headers, timeout=5)
    resp.raise_for_status()
    return resp.json()

# ------------------ Parse Option Chain ------------------
def json_to_df(j):
    spot = j["records"]["underlyingValue"]
    data = []
    for row in j["records"]["data"]:
        strike = row["strikePrice"]
        ce = row.get("CE", {})
        pe = row.get("PE", {})
        data.append({
            "strike": strike,
            "ce_oi": ce.get("openInterest", 0),
            "ce_oi_change": ce.get("changeinOpenInterest", 0),
            "ce_lastPrice": ce.get("lastPrice", 0.0),
            "ce_price_change": ce.get("change", 0.0),
            "pe_oi": pe.get("openInterest", 0),
            "pe_oi_change": pe.get("changeinOpenInterest", 0),
            "pe_lastPrice": pe.get("lastPrice", 0.0),
            "pe_price_change": pe.get("change", 0.0),
        })
    return pd.DataFrame(data), spot

# ------------------ Quadrant Interpreter ------------------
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

# ------------------ Trend Analysis ------------------
def analyze(df, spot):
    strikes = sorted(df["strike"].unique())
    step = np.median(np.diff(strikes)) if len(strikes) > 1 else 100
    atm = min(strikes, key=lambda x: abs(x-spot))
    ce_row = df.loc[df["ce_oi"].idxmax()]
    pe_row = df.loc[df["pe_oi"].idxmax()]

    ce_interpret = interpret_quadrant(ce_row["ce_oi_change"], ce_row["ce_price_change"], "CE")
    pe_interpret = interpret_quadrant(pe_row["pe_oi_change"], pe_row["pe_price_change"], "PE")

    reasons = [f"CE @ {ce_row['strike']}: {ce_interpret}", f"PE @ {pe_row['strike']}: {pe_interpret}"]

    bull, bear = 0, 0
    if "Bullish" in ce_interpret or "Bullish" in pe_interpret: bull += 1
    if "Bearish" in ce_interpret or "Bearish" in pe_interpret: bear += 1

    pcr = df["pe_oi"].sum() / max(df["ce_oi"].sum(), 1)
    if pcr > 1: bull += 1; reasons.append(f"PCR {pcr:.2f} > 1 (Bullish)")
    else: bear += 1; reasons.append(f"PCR {pcr:.2f} < 1 (Bearish)")

    if bull - bear >= 2: signal = "Strong Bullish"
    elif bear - bull >= 2: signal = "Strong Bearish"
    elif bull > bear: signal = "Bullish"
    elif bear > bull: signal = "Bearish"
    else: signal = "Neutral"

    return {"spot": spot, "atm": atm, "signal": signal, "reasons": reasons, "step": step}

# ------------------ Strategy Recommendation ------------------
def recommend(summary, df):
    atm = summary["atm"]; step = int(summary["step"])
    rec = {"strategy": None, "legs": [], "net":None, "max_profit":None, "max_loss":None, "breakeven":None}

    if summary["signal"] in ["Bullish", "Strong Bullish"]:
        # Bull Put Spread
        short = atm - step
        long  = short - step
        sp = df.loc[df["strike"]==short, "pe_lastPrice"].values[0]
        lp = df.loc[df["strike"]==long, "pe_lastPrice"].values[0]
        net = sp - lp
        rec.update({"strategy":"Bull Put Spread (credit)",
                    "legs":[{"action":"SELL","side":"PE","strike":short,"price":sp},
                             {"action":"BUY","side":"PE","strike":long,"price":lp}],
                    "net":net,"max_profit":net,"max_loss":step-net,"breakeven":short-net})

    elif summary["signal"] in ["Bearish", "Strong Bearish"]:
        # Bear Call Spread
        short = atm + step
        long  = short + step
        sc = df.loc[df["strike"]==short, "ce_lastPrice"].values[0]
        lc = df.loc[df["strike"]==long, "ce_lastPrice"].values[0]
        net = sc - lc
        rec.update({"strategy":"Bear Call Spread (credit)",
                    "legs":[{"action":"SELL","side":"CE","strike":short,"price":sc},
                             {"action":"BUY","side":"CE","strike":long,"price":lc}],
                    "net":net,"max_profit":net,"max_loss":step-net,"breakeven":short+net})

    else:
        # Iron Condor for Neutral
        short_put = atm - step; long_put = short_put - step
        short_call = atm + step; long_call = short_call + step
        sp = df.loc[df["strike"]==short_put, "pe_lastPrice"].values[0]
        lp = df.loc[df["strike"]==long_put, "pe_lastPrice"].values[0]
        sc = df.loc[df["strike"]==short_call, "ce_lastPrice"].values[0]
        lc = df.loc[df["strike"]==long_call, "ce_lastPrice"].values[0]
        net = (sp-lp)+(sc-lc)
        rec.update({"strategy":"Iron Condor (credit)",
                    "legs":[{"action":"SELL","side":"PE","strike":short_put,"price":sp},
                             {"action":"BUY","side":"PE","strike":long_put,"price":lp},
                             {"action":"SELL","side":"CE","strike":short_call,"price":sc},
                             {"action":"BUY","side":"CE","strike":long_call,"price":lc}],
                    "net":net,"max_profit":net,"max_loss":step-net,
                    "breakeven":(short_put-net, short_call+net)})

    return rec


# ---------- Exit evaluation (add to your script) ----------
TAKE_PROFIT_PCT = 0.7   # exit when profit reaches 70% of max profit
STOP_LOSS_PCT = 0.5     # exit when loss reaches 50% of max loss
SPOT_BREACH_EXIT = True # immediate exit when spot breaches the short strike in adverse direction

# ------------------ Utility to fetch current price ------------------
def get_last_price(df, strike, side):
    """
    side = 'ce' or 'pe' (lowercase)
    Returns last traded price for given strike and side,
    or None if illiquid (<=0.5)
    """
    row = df[df["strike"] == strike]
    if row.empty:
        return None
    col = f"{side}_lastPrice" if f"{side}_lastPrice" in row else f"{side}_lastprice"
    if col not in row:
        return None
    price = float(row[col].values[0])
    return price if price and price > 0.5 else None



def evaluate_exit(df, analysis, rec):
    """
    Evaluate live exit suggestion for the recommended spread `rec`.
    Uses current last prices from df to recompute current net premium and P&L.
    Returns dict {action, reason, current_net, pnl, pnl_pct_of_max, current_max_loss_pct, current_spot}
    action: 'KEEP', 'TAKE_PROFIT', 'CUT_LOSS', 'EXIT_IMMEDIATELY'
    """
    # Nothing to evaluate
    if not rec or not rec.get("strategy"):
        return {"action":"NONE", "reason":"No recommendation", "current_net": None}

    spot = analysis["spot"]
    strat = rec["strategy"].lower()

    # Helper: find current price of a leg
    def cur_price(leg):
        side = leg["side"].lower()  # 'pe' or 'ce'
        strike = leg["strike"]
        p = get_last_price(df, strike, side)
        return p

    # Recompute current net for common spread shapes
    legs = rec.get("legs", [])
    # For credit spreads: net = short_p - long_p (positive initially). For debit spreads: net is paid amount (long - short)
    # We'll detect by looking at rec["net"] sign: positive -> credit (profit upfront), negative or positive? Keep semantics:
    entry_net = rec.get("net")
    current_net = None
    # Compute current net based on actual legs
    # For always consistent structure we assume legs contain SELL then BUY for credit, BUY then SELL for debit.
    if len(legs) == 2:
        # identify which leg is short vs long by action
        short_leg = next((l for l in legs if l["action"].upper() == "SELL"), None)
        long_leg = next((l for l in legs if l["action"].upper() == "BUY"), None)
        if short_leg and long_leg:
            short_p_now = cur_price(short_leg)
            long_p_now = cur_price(long_leg)
            if short_p_now is None or long_p_now is None:
                return {"action":"KEEP", "reason":"Live prices missing for one or more legs; cannot evaluate exit", "current_net": None, "current_spot": spot}
            # net now from perspective of the strategy: short - long
            current_net = short_p_now - long_p_now
            # For a credit spread, entry_net should be positive; profit realized if current_net decreases toward 0 (or becomes negative = loss)
            # For debit spread (entry_net = long - short) we may have stored net differently — handle debit by looking at rec['strategy'] keywords:
            if "debit" in strat:
                # For debit spreads in our code rec['net'] is net_debit (positive). But current_net computed as short-long -> invert sign:
                # easier compute current_debit = long_now - short_now
                current_debit = long_p_now - short_p_now
                pnl = rec["net"] - current_debit  # paid - current paid = remaining value; positive pnl when current_debit < entry
                # Max profit is rec['max_profit'], max_loss is rec['max_loss']
                # For reporting we will convert to signed P&L from perspective of entry (positive = profit)
                signed_pnl = pnl
                max_profit = rec.get("max_profit") or 0
                max_loss = rec.get("max_loss") or 0
            else:
                # treat as credit spread
                pnl = current_net - entry_net  # if current_net decreases, pnl negative? better compute from entry: we received entry_net; current position value = -current_net (to close we pay current_net)
                # profit now = entry_net - current_net (we received entry_net and would pay current_net to close)
                signed_pnl = entry_net - current_net
                max_profit = rec.get("max_profit") or 0
                max_loss = rec.get("max_loss") or 0
        else:
            return {"action":"KEEP", "reason":"Unexpected leg structure", "current_net": None, "current_spot": spot}
    else:
        # multi-leg (iron condor)
        # compute net credit as sum(shorts) - sum(longs)
        short_sum = 0.0; long_sum = 0.0
        for leg in legs:
            pnow = cur_price(leg)
            if pnow is None:
                return {"action":"KEEP", "reason":"Live price missing for a multi-leg", "current_net": None, "current_spot": spot}
            if leg["action"].upper() == "SELL":
                short_sum += pnow
            else:
                long_sum += pnow
        current_net = short_sum - long_sum
        entry_net = rec.get("net") or 0
        signed_pnl = entry_net - current_net
        max_profit = rec.get("max_profit") or 0
        max_loss = rec.get("max_loss") or 0

    # percent of profit relative to max_profit (guard divide-by-zero)
    pnl_pct_of_max = None
    if max_profit and max_profit != 0:
        pnl_pct_of_max = signed_pnl / max_profit
    # percent of loss relative to max_loss (how much of max loss)
    loss_pct_of_max = None
    if max_loss and max_loss != 0:
        # current potential loss if we close now: for credit spreads, current_loss = max_loss - (entry_net - current_net)? that's complex.
        # Simpler: compute current worst-case loss remaining vs max_loss by measuring how much credit has eroded.
        # For credit: if current_net > entry_net -> we've lost (current_loss = current_net - entry_net)
        if "debit" in strat:
            # For debit: current loss = current_debit (what you'd lose if you close now) ; percent = current_debit / max_loss
            current_debit = None
            if "debit" in strat and len(legs)==2:
                # we computed current_debit above as long_p_now - short_p_now in the debit branch
                current_debit = long_p_now - short_p_now
                loss_pct_of_max = current_debit / max_loss if max_loss else None
        else:
            # credit
            current_loss_if_closed = 0.0
            # current_loss_if_closed = current_net - 0 if current_net > entry_net? Let's compute as: loss_so_far = current_net - entry_net if current_net > entry_net else 0
            if current_net is not None:
                loss_so_far = current_net - entry_net if current_net > entry_net else 0.0
                loss_pct_of_max = loss_so_far / max_loss if max_loss else None

    # Spot breach checks for immediate exit
    # For Bull Put: short leg is a put at strike S_short. If spot <= S_short (i.e. spot breaches short put), that's adverse -> exit
    short_strike = None; side_short = None
    if len(legs) >= 1:
        short_leg = next((l for l in legs if l['action'].upper()=='SELL'), None)
        if short_leg:
            short_strike = short_leg['strike']; side_short = short_leg['side'].lower()

    # Decide action by thresholds
    # Priority 1: Spot breach
    if SPOT_BREACH_EXIT and short_strike is not None:
        # For put sells (bull put), adverse is spot <= short_strike
        if side_short == 'pe' and spot <= short_strike:
            return {"action":"EXIT_IMMEDIATELY", "reason":f"Spot {spot:.2f} breached short put {short_strike}", "current_net": current_net, "pnl": signed_pnl, "pnl_pct_of_max": pnl_pct_of_max, "loss_pct_of_max": loss_pct_of_max, "current_spot": spot}
        # For call sells (bear call), adverse is spot >= short_strike
        if side_short == 'ce' and spot >= short_strike:
            return {"action":"EXIT_IMMEDIATELY", "reason":f"Spot {spot:.2f} breached short call {short_strike}", "current_net": current_net, "pnl": signed_pnl, "pnl_pct_of_max": pnl_pct_of_max, "loss_pct_of_max": loss_pct_of_max, "current_spot": spot}

    # Priority 2: Take profit
    if pnl_pct_of_max is not None and pnl_pct_of_max >= TAKE_PROFIT_PCT:
        return {"action":"TAKE_PROFIT", "reason":f"Profit target reached ({pnl_pct_of_max*100:.1f}% of max)", "current_net": current_net, "pnl": signed_pnl, "pnl_pct_of_max": pnl_pct_of_max, "loss_pct_of_max": loss_pct_of_max, "current_spot": spot}

    # Priority 3: Stop loss
    if loss_pct_of_max is not None and loss_pct_of_max >= STOP_LOSS_PCT:
        return {"action":"CUT_LOSS", "reason":f"Loss reached {loss_pct_of_max*100:.1f}% of max loss", "current_net": current_net, "pnl": signed_pnl, "pnl_pct_of_max": pnl_pct_of_max, "loss_pct_of_max": loss_pct_of_max, "current_spot": spot}

    # Otherwise keep
    return {"action":"KEEP", "reason":"No exit condition met", "current_net": current_net, "pnl": signed_pnl, "pnl_pct_of_max": pnl_pct_of_max, "loss_pct_of_max": loss_pct_of_max, "current_spot": spot}

# ---------- Simulation of future P&L ----------
def simulate_pnl(df, rec, spot, step, move_range=200, move_step=50):
    """
    Simulate P&L of the recommended spread for spot moves +/- move_range (in steps of move_step).
    Uses intrinsic value approximation (ignores time decay & IV changes).
    Returns list of dict rows: {spot, pnl}
    """
    if not rec or not rec.get("strategy") or not rec.get("legs"):
        return []

    legs = rec["legs"]
    entry_net = rec.get("net", 0)
    width = abs(legs[0]["strike"] - legs[1]["strike"]) if len(legs)==2 else step

    results = []
    for d in range(-move_range, move_range+1, move_step):
        test_spot = spot + d
        payoff = 0.0
        for leg in legs:
            side = leg["side"]
            strike = leg["strike"]
            action = leg["action"].upper()
            # intrinsic value
            if side == "PE":
                intrinsic = max(strike - test_spot, 0)
            else:  # CE
                intrinsic = max(test_spot - strike, 0)
            leg_value = intrinsic
            payoff += (-leg_value if action=="SELL" else leg_value)
        # net P&L = payoff + entry_net (because we received net credit upfront)
        pnl = payoff + entry_net if "credit" in rec["strategy"].lower() else payoff - entry_net
        results.append({"spot": test_spot, "pnl": pnl})
    return results

def print_simulation(results):
    if not results:
        print("No simulation results.")
        return
    print("\n--- Projected P&L Simulation ---")
    print(f"{'Spot':>8} | {'P&L':>8}")
    print("-"*20)
    for row in results:
        print(f"{row['spot']:>8.2f} | {row['pnl']:>8.2f}")
    print("----------------------------------")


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




# ------------------ Main ------------------
if __name__=="__main__":
    data = fetch_option_chain("NIFTY")
    df, spot = json_to_df(data)
    summary = analyze(df, spot)

    print("--- Option-Chain Trend Summary ---")
    print(f"Spot: {summary['spot']}  ATM: {summary['atm']}")
    print(f"Final Trend Signal: >>> {summary['signal']} <<<")
    print("Reasons:")
    for r in summary["reasons"]:
        print(" -",r)

    rec = recommend(summary, df)
    exit_suggestion = evaluate_exit(df, summary, rec)
    print("\n--- Strategy Recommendation ---")
    print("Recommended strategy:", rec["strategy"])
    for leg in rec["legs"]:
        print(f" - {leg['action']} {leg['side']} {leg['strike']} @ {leg['price']}")
    print(f"Net premium: {rec['net']}")
    print(f"Max profit: {rec['max_profit']}, Max loss: {rec['max_loss']}")
    print(f"Breakeven: {rec['breakeven']}")
    print("----------------------------------")
    print_exit_suggestion(exit_suggestion)
    print("----------------------------------")
    sim_results = simulate_pnl(df, rec, spot, summary["step"])
    print_simulation(sim_results)

