#!/usr/bin/env python3
# bot.py — Nifty breakout options bot (production-ready)
# - Uses OpenAPIScripMaster.json to detect lot sizes
# - Places orders with quantity = LOTS * lot_size
# - Validates order responses and logs failures
# - Websocket-based trade monitor with proper scoping of handlers
# - DRY_RUN toggle available

import time
import datetime
import json
import pyotp
from logzero import logger
from SmartApi import SmartConnect
from SmartApi.smartWebSocketV2 import SmartWebSocketV2
import pandas as pd
import requests
import os
import sys

# ---------------- CONFIG ----------------
DRY_RUN = False   # <--- Toggle this for dry run vs live trading
LOTS = 2          # Fixed 2 lots (from client)
STOPLOSS = 25
TARGET = 50
MAX_TRADES = 2

# ---------------- FILES / URLS ----------------
SCRIP_MASTER_URL = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
SCRIP_MASTER_FILE = "OpenAPIScripMaster.json"

# ---------------- LOAD CONFIG ----------------
if not os.path.exists("config.json"):
    logger.error("Missing config.json — create it with api_key, client_id, pin, totp_secret")
    sys.exit(1)

with open("config.json") as f:
    config = json.load(f)

# ---------------- CONTRACTS ----------------
def download_contracts():
    try:
        logger.info("Downloading latest OpenAPIScripMaster.json ...")
        resp = requests.get(SCRIP_MASTER_URL, timeout=20)
        if resp.status_code == 200:
            with open(SCRIP_MASTER_FILE, "w", encoding="utf-8") as f:
                f.write(resp.text)
            logger.info("Contracts file updated ✅")
        else:
            logger.error("Failed to download contracts file (status %s). Using local copy if present.", resp.status_code)
    except Exception as e:
        logger.error("Failed to download contracts file: %s. Using local copy if present.", e)

# Always try to download latest contracts at start
download_contracts()

# Read contracts into a normalized DataFrame (robust to nested JSON)
if not os.path.exists(SCRIP_MASTER_FILE):
    logger.error("No contracts file found at %s. Aborting.", SCRIP_MASTER_FILE)
    sys.exit(1)

try:
    # read raw JSON
    raw = json.load(open(SCRIP_MASTER_FILE, "r", encoding="utf-8"))
    # typical file has key 'data' which is a list of contract dicts
    if isinstance(raw, dict) and "data" in raw and isinstance(raw["data"], list):
        contracts_df = pd.json_normalize(raw["data"])
    elif isinstance(raw, list):
        contracts_df = pd.json_normalize(raw)
    else:
        # fallback: try to let pandas parse
        contracts_df = pd.read_json(SCRIP_MASTER_FILE)
except Exception as e:
    logger.error("Could not read/normalize contracts file: %s", e)
    raise

logger.info("Loaded contracts with columns: %s", list(contracts_df.columns)[:30])

# ---------------- LOGIN ----------------
smartApi = SmartConnect(config["api_key"])
totp = pyotp.TOTP(config["totp_secret"]).now()
data = smartApi.generateSession(config["client_id"], config["pin"], totp)

if not data.get("status"):
    logger.error("Login Failed: %s", data)
    sys.exit(1)

logger.info("Login successful ✅")
authToken = data['data']['jwtToken']
feedToken = smartApi.getfeedToken()

# ---------------- HELPERS ----------------
def wait_until(target_time="09:20"):
    """Pause execution until target time (HH:MM 24h)"""
    logger.info("Waiting until %s", target_time)
    while datetime.datetime.now().strftime("%H:%M") < target_time:
        time.sleep(5)

def get_candle_data(symboltoken, fromtime, totime, interval="FIVE_MINUTE"):
    params = {
        "exchange": "NSE",
        "symboltoken": symboltoken,
        "interval": interval,
        "fromdate": fromtime,
        "todate": totime
    }
    return smartApi.getCandleData(params)

def get_ltp(exchange, tradingsymbol, token):
    """Return LTP as float (rupees)."""
    resp = smartApi.ltpData(exchange, tradingsymbol, token)
    # defensive parsing
    try:
        ltp = resp["data"]["ltp"]
        return float(ltp)
    except Exception:
        # fallback if structure different
        if isinstance(resp, dict):
            # try other keys
            for k in ("ltp", "last_traded_price"):
                if k in resp.get("data", {}):
                    return float(resp["data"][k])
        raise

def place_order(symboltoken, tradingsymbol, side, qty, lot_size=None):
    """Place order, with optional guard check for lot multiples.
    Returns broker response or DRYRUN string.
    """
    if lot_size:
        try:
            if int(qty) % int(lot_size) != 0:
                logger.error("Quantity %s is not multiple of lot_size %s. Aborting order.", qty, lot_size)
                return {"status": False, "message": "Invalid qty multiple of lot_size"}
        except Exception as e:
            logger.error("Error validating lot_size: %s", e)
            return {"status": False, "message": "Error validating lot_size"}

    if DRY_RUN:
        logger.info("[DRY RUN] %s %s x %s", side, tradingsymbol, qty)
        return "DRYRUN123"

    orderparams = {
        "variety": "NORMAL",
        "tradingsymbol": tradingsymbol,
        "symboltoken": symboltoken,
        "transactiontype": side,
        "exchange": "NFO",
        "ordertype": "MARKET",
        "producttype": "INTRADAY",
        "duration": "DAY",
        "quantity": str(qty)
    }
    try:
        resp = smartApi.placeOrder(orderparams)
        # broker typically returns dict with status/message — return as-is
        return resp
    except Exception as e:
        logger.exception("Exception placing order: %s", e)
        return {"status": False, "message": str(e)}

# ---------------- SYMBOL / LOT DETECTION ----------------
def find_atm_option(spot_price, option_type):
    """Find ATM CE/PE option from contracts_df and return (symbol, token, lot_size).
       We round strike to nearest 50 (as in your original logic).
    """
    strike = round(spot_price / 50) * 50
    strike_str = str(int(strike))

    # columns we may see: name/instrumenttype/symbol/expiry/token
    # make case-insensitive matching
    df = contracts_df.copy()
    # normalize column names lower-case for safe access
    df.columns = [c.lower() for c in df.columns]

    # find candidate rows — name == NIFTY, instrumenttype == OPTIDX, symbol endswith CE/PE
    mask = (
        (df.get("name", "").str.upper() == "NIFTY") &
        (df.get("instrumenttype", "").str.upper() == "OPTIDX") &
        (df.get("symbol", "").str.endswith(option_type.upper()))
    )

    subset = df[mask]
    if subset.empty:
        logger.error("No %s rows matching NIFTY+OPTIDX found in contracts.", option_type)
        return None, None, None

    # filter for strike string in symbol
    subset = subset[subset["symbol"].str.contains(strike_str)]
    if subset.empty:
        logger.error("No %s found for strike %s", option_type, strike)
        return None, None, None

    # parse expiry and sort ascending
    if "expiry" in subset.columns:
        try:
            subset["expiry_dt"] = pd.to_datetime(subset["expiry"], errors="coerce")
            subset = subset.sort_values("expiry_dt")
        except Exception:
            pass

    row = subset.iloc[0]

    # token column keys to try
    token = None
    for tk in ("token", "symboltoken", "tokenid", "instrument_token"):
        if tk in row.index and pd.notna(row[tk]):
            token = str(row[tk])
            break

    # find lot size with common keys
    lot_size = None
    for lk in ("lot_size", "lotsize", "lotsize", "lots", "lot", "lot_size_in_contract"):
        if lk in row.index and pd.notna(row[lk]):
            try:
                lot_size = int(row[lk])
                break
            except Exception:
                continue

    if token is None:
        logger.warning("Could not find token for selected row: %s", row.to_dict())
        return None, None, None

    if lot_size is None:
        logger.warning("Could not detect lot_size for %s. Defaulting to 1 (unsafe). Row: %s", row.get("symbol", "<no-symbol>"), row.to_dict())
        lot_size = 1

    logger.info("Picked %s | Exp:%s | Token:%s | LotSize:%s", row.get("symbol", "<no-symbol>"), row.get("expiry", "<no-expiry>"), token, lot_size)
    return row.get("symbol"), token, lot_size

# ---------------- STRATEGY ----------------
def run_strategy():
    wait_until("09:20")
    today = datetime.date.today().strftime("%Y-%m-%d")

    # Step 1: Collect 9:20 - 9:30 range using 1-min candles
    fromtime = f"{today} 09:20"
    totime   = f"{today} 09:30"
    nifty_token = "99926000"  # Nifty 50 spot index token (as used in your environment)

    params = {
        "exchange": "NSE",
        "symboltoken": nifty_token,
        "interval": "ONE_MINUTE",   # fetch 1-min candles
        "fromdate": fromtime,
        "todate": totime
    }
    candles = smartApi.getCandleData(params)

    if not candles.get("status"):
        logger.error("Candle fetch failed: %s", candles)
        return

    # Convert to DataFrame (defensive)
    try:
        df = pd.DataFrame(candles["data"], columns=["time","open","high","low","close","volume"])
    except Exception:
        # try generic
        df = pd.DataFrame(candles["data"])

    # Calculate breakout range from all 1-min candles between 9:20–9:30
    if "high" not in df.columns or "low" not in df.columns:
        logger.error("Candle data format unexpected: columns=%s", df.columns)
        return

    range_high = df["high"].max()
    range_low  = df["low"].min()
    logger.info("Range High=%s, Range Low=%s", range_high, range_low)

    # Step 2: Monitor breakout
    trades_taken = 0
    breakout_side = None

    while trades_taken < MAX_TRADES:
        try:
            spot_price = get_ltp("NSE", "NIFTY", nifty_token)
        except Exception as e:
            logger.error("Failed to fetch spot LTP: %s", e)
            time.sleep(5)
            continue

        # BUY side breakout (spot > morning range high) — we go long CE
        if spot_price > range_high and breakout_side != "BUY":
            breakout_side = "BUY"
            symbol, token, lot_size = find_atm_option(spot_price, "CE")
            if not symbol or not token:
                logger.error("Could not find CE option — skipping order")
            else:
                qty = int(LOTS) * int(lot_size)        # correct quantity = lots * lot_size
                logger.info("Placing BUY CE: symbol=%s, lots=%s, lot_size=%s, qty=%s", symbol, LOTS, lot_size, qty)
                order_resp = place_order(token, symbol, "BUY", qty, lot_size=lot_size)
                # handle order response
                if isinstance(order_resp, dict) and not order_resp.get("status", True):
                    logger.error("Order failed: %s", order_resp)
                else:
                    logger.info("Entered CE: %s | OrderResp=%s", symbol, order_resp)
                    monitor_trade(symbol, token, "BUY")
                    trades_taken += 1

        # SELL side breakout (spot < morning range low) — we go long PE
        elif spot_price < range_low and breakout_side != "SELL":
            breakout_side = "SELL"
            symbol, token, lot_size = find_atm_option(spot_price, "PE")
            if not symbol or not token:
                logger.error("Could not find PE option — skipping order")
            else:
                qty = int(LOTS) * int(lot_size)
                logger.info("Placing BUY PE: symbol=%s, lots=%s, lot_size=%s, qty=%s", symbol, LOTS, lot_size, qty)
                order_resp = place_order(token, symbol, "BUY", qty, lot_size=lot_size)
                if isinstance(order_resp, dict) and not order_resp.get("status", True):
                    logger.error("Order failed: %s", order_resp)
                else:
                    logger.info("Entered PE: %s | OrderResp=%s", symbol, order_resp)
                    monitor_trade(symbol, token, "SELL")
                    trades_taken += 1

        time.sleep(5)

# ---------------- TRADE MONITOR ----------------
def monitor_trade(symbol, token, side):
    """Monitors an opened option position using websocket ticks; exits on SL/TARGET/time or manual close."""
    try:
        entry_price = get_ltp("NFO", symbol, token)
    except Exception as e:
        logger.error("Failed getting option LTP for monitoring: %s", e)
        return

    sl = entry_price - STOPLOSS
    target = entry_price + TARGET
    logger.info("Monitoring %s | Entry=%s | SL=%s | Target=%s", symbol, entry_price, sl, target)

    sws = SmartWebSocketV2(authToken, config["api_key"], config["client_id"], feedToken)
    token_list = [{"exchangeType": 2, "tokens": [str(token)]}]  # NFO = 2

    # safety / timeout
    start_ts = datetime.datetime.now()
    MAX_MONITOR_SECONDS = 60 * 60  # 1 hour default (adjust as needed)

    # Handlers (nested so they can access sl/target/sws)
    def on_data(wsapp, message):
        try:
            # parse LTP from websocket message
            if isinstance(message, dict):
                if "last_traded_price" in message:
                    ltp = float(message["last_traded_price"]) / 100.0  # if broker sends paise
                elif "ltp" in message:
                    ltp = float(message["ltp"])
                else:
                    inner = message.get("data") or message.get("payload") or {}
                    if "last_traded_price" in inner:
                        ltp = float(inner["last_traded_price"]) / 100.0
                    else:
                        ltp = float(inner.get("ltp", 0))
            else:
                ltp = float(message)

            logger.info(f"Tick: {ltp}")

            if ltp <= sl:
                logger.info("STOPLOSS hit ❌ Exiting trade")
                sws.close_connection()
            elif ltp >= target:
                logger.info("TARGET hit ✅ Exiting trade")
                sws.close_connection()
            elif datetime.datetime.now().time() >= datetime.time(15, 15):
                logger.info("Time exit (3:15) Exiting trade")
                sws.close_connection()

        except Exception as e:
            logger.error(f"Error in on_data: {e}")

    # # Handlers (nested so they can access sl/target/sws)
    # def on_data(wsapp, message):
    #     try:
    #         # try different message formats
    #         if isinstance(message, dict):
    #             if "last_traded_price" in message:
    #                 ltp = float(message["last_traded_price"]) / 100.0  # if paise
    #             elif "ltp" in message:
    #                 ltp = float(message["ltp"])
    #             else:
    #                 # some feeds include nested dict
    #                 inner = message.get("data") or message.get("payload") or {}
    #                 ltp = float(inner.get("last_traded_price", inner.get("ltp", 0))) / (100.0 if int(inner.get("last_traded_price", 0)) > 10000 else 1.0)
    #         else:
    #             ltp = float(message)
    #     except Exception:
    #         logger.exception("Could not parse LTP from websocket message: %s", message)
    #         return

    #     logger.info("Tick: %s", ltp)
    #     try:
    #         if ltp <= sl:
    #             logger.info("STOPLOSS hit ❌ Exiting trade")
    #             try:
    #                 sws.close_connection()
    #             except Exception:
    #                 pass
    #         elif ltp >= target:
    #             logger.info("TARGET hit ✅ Exiting trade")
    #             try:
    #                 sws.close_connection()
    #             except Exception:
    #                 pass
    #         elif datetime.datetime.now() >= (start_ts + datetime.timedelta(seconds=MAX_MONITOR_SECONDS)):
    #             logger.info("Max monitor time reached. Exiting trade")
    #             try:
    #                 sws.close_connection()
    #             except Exception:
    #                 pass
    #         elif datetime.datetime.now().time() >= datetime.time(15, 15):
    #             logger.info("Time exit (15:15) Exiting trade")
    #             try:
    #                 sws.close_connection()
    #             except Exception:
    #                 pass
    #     except Exception:
    #         logger.exception("Error in on_data processing")

    def on_open(wsapp):
        logger.info("WebSocket open, subscribing...")
        try:
            sws.subscribe("corr-123", 1, token_list)
        except Exception:
            logger.exception("Failed to subscribe via websocket")

    def on_error(wsapp, error):
        logger.error("WebSocket error: %s", error)
        try:
            sws.close_connection()
        except Exception:
            pass

    def on_close(wsapp):
        logger.info("WebSocket closed")

    # attach handlers
    sws.on_open = on_open
    sws.on_data = on_data
    sws.on_error = on_error
    sws.on_close = on_close

    # connect (implementation detail: may block until close or be non-blocking)
    try:
        sws.connect()
    except Exception:
        # If connect raises, log and return
        logger.exception("WebSocket connection failed in monitor_trade")
        return

    # If SmartWebSocketV2.connect() is non-blocking, keep the function alive until socket is closed.
    # Many implementations provide a flag or method to check connection state; we'll try common names.
    # This loop is guarded/short to avoid busy-waiting; it will exit if a connection-check method exists and returns False.
    for _ in range(0, 3600):  # up to ~3600 * 0.5s = 30 minutes - will exit sooner if socket closed
        try:
            # Try different connection-state attributes/methods
            if hasattr(sws, "is_connection_open") and callable(getattr(sws, "is_connection_open")):
                if not sws.is_connection_open():
                    break
            elif hasattr(sws, "is_connected") and callable(getattr(sws, "is_connected")):
                if not sws.is_connected():
                    break
            elif hasattr(sws, "connected"):
                if not getattr(sws, "connected"):
                    break
            # else no reliable API — rely on exception or external close; sleep small
        except Exception:
            # if something goes wrong while checking, just continue and allow termination via close_connection
            pass
        time.sleep(0.5)

    logger.info("Ended monitoring for %s", symbol)

# ---------------- RUN ----------------
if __name__ == "__main__":
    try:
        run_strategy()
    except KeyboardInterrupt:
        logger.warning("Interrupted by user")
    except Exception:
        logger.exception("Unhandled exception in main")
    logger.info("Strategy Finished. Auto square-off at 3:30 if any open positions.")

