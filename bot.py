import time, datetime, json
import pyotp
from logzero import logger
from SmartApi import SmartConnect
from SmartApi.smartWebSocketV2 import SmartWebSocketV2
import pandas as pd

# ---------------- CONFIG ----------------
DRY_RUN = False   # <--- Toggle this for dry run vs live trading
LOTS = 2         # Fixed 2 lots
STOPLOSS = 25
TARGET = 50
MAX_TRADES = 2



# Load credentials
with open("config.json") as f:
    config = json.load(f)

# Load contract master (JSON to pandas for easy search)
import requests, os

def download_contracts():
    url = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
    logger.info("Downloading latest OpenAPIScripMaster.json ...")
    resp = requests.get(url)
    if resp.status_code == 200:
        with open("OpenAPIScripMaster.json", "w") as f:
            f.write(resp.text)
        logger.info("Contracts file updated ✅")
    else:
        logger.error("Failed to download contracts file. Using old one.")

# ---------------- CONFIG ----------------
download_contracts()   # <-- call before loading contracts
contracts_df = pd.read_json("OpenAPIScripMaster.json")


# ---------------- LOGIN ----------------
smartApi = SmartConnect(config["api_key"])
totp = pyotp.TOTP(config["totp_secret"]).now()
data = smartApi.generateSession(config["client_id"], config["pin"], totp)

if not data["status"]:
    logger.error("Login Failed")
    exit()

logger.info("Login successful ✅")
authToken = data['data']['jwtToken']
feedToken = smartApi.getfeedToken()

# ---------------- HELPERS ----------------
def wait_until(target_time="09:20"):
    """Pause execution until target time"""
    while datetime.datetime.now().strftime("%H:%M") < target_time:
        time.sleep(5)

def get_candle_data(symboltoken, fromtime, totime):
    params = {
        "exchange": "NSE",
        "symboltoken": symboltoken,
        "interval": "FIVE_MINUTE",
        "fromdate": fromtime,
        "todate": totime
    }
    return smartApi.getCandleData(params)

def get_ltp(exchange, tradingsymbol, token):
    return smartApi.ltpData(exchange, tradingsymbol, token)["data"]["ltp"]

def place_order(symboltoken, tradingsymbol, side, qty, lot_size=None):
    if lot_size:
        if qty % lot_size != 0:
            logger.error(f"Quantity {qty} is not multiple of lot_size {lot_size}. Aborting order.")
            return {"status": False, "message": "Invalid qty multiple of lot_size"}
    if DRY_RUN:
        logger.info(f"[DRY RUN] {side} {tradingsymbol} x {qty}")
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
    return smartApi.placeOrder(orderparams)


# def place_order(symboltoken, tradingsymbol, side, qty):
#     if DRY_RUN:
#         logger.info(f"[DRY RUN] {side} {tradingsymbol} x {qty}")
#         return "DRYRUN123"
#     orderparams = {
#         "variety": "NORMAL",
#         "tradingsymbol": tradingsymbol,
#         "symboltoken": symboltoken,
#         "transactiontype": side,
#         "exchange": "NFO",
#         "ordertype": "MARKET",
#         "producttype": "INTRADAY",
#         "duration": "DAY",
#         "quantity": str(qty)
#     }
#     return smartApi.placeOrder(orderparams)

# def find_atm_option(spot_price, option_type):
#     """Find ATM CE/PE option from OpenAPIScripMaster.json dynamically"""
#     strike = round(spot_price / 50) * 50  # round to nearest 50
#     strike_str = str(int(strike))

#     # Filter only NIFTY option contracts (OPTIDX)
#     subset = contracts_df[
#         (contracts_df["name"].str.upper() == "NIFTY") &
#         (contracts_df["instrumenttype"].str.upper() == "OPTIDX") &
#         (contracts_df["symbol"].str.endswith(option_type.upper()))
#     ]

#     # Further filter for strike
#     subset = subset[subset["symbol"].str.contains(strike_str)]

#     if subset.empty:
#         logger.error(f"No {option_type} found for strike {strike}")
#         return None, None

#     # Pick the earliest expiry
#     subset["expiry_dt"] = pd.to_datetime(subset["expiry"], errors="coerce")
#     subset = subset.sort_values("expiry_dt")
#     row = subset.iloc[0]

#     logger.info(f"Picked {row['symbol']} | Exp:{row['expiry']} | Token:{row['token']}")
#     return row["symbol"], row["token"]

def find_atm_option(spot_price, option_type):
    """Find ATM CE/PE option from OpenAPIScripMaster.json dynamically and return lot size too"""
    strike = round(spot_price / 50) * 50  # round to nearest 50
    strike_str = str(int(strike))

    # Filter only NIFTY option contracts (OPTIDX)
    subset = contracts_df[
        (contracts_df["name"].str.upper() == "NIFTY") &
        (contracts_df["instrumenttype"].str.upper() == "OPTIDX") &
        (contracts_df["symbol"].str.endswith(option_type.upper()))
    ]

    # Further filter for strike
    subset = subset[subset["symbol"].str.contains(strike_str)]

    if subset.empty:
        logger.error(f"No {option_type} found for strike {strike}")
        return None, None, None

    # Pick the earliest expiry
    subset["expiry_dt"] = pd.to_datetime(subset["expiry"], errors="coerce")
    row = subset.sort_values("expiry_dt").iloc[0]

    # try common lot-size keys in the contracts file
    lot_size = None
    for k in ("lot_size", "lotsize", "LotSize", "lotSize", "lot"):
        if k in row and pd.notna(row[k]):
            try:
                lot_size = int(row[k])
                break
            except Exception:
                continue
    if not lot_size:
        # fallback default (safe: 1) but you should log to debug
        logger.warning(f"Could not detect lot_size for {row['symbol']}. Defaulting to 1.")
        lot_size = 1

    logger.info(f"Picked {row['symbol']} | Exp:{row['expiry']} | Token:{row['token']} | LotSize:{lot_size}")
    return row["symbol"], row["token"], lot_size




# ---------------- STRATEGY ----------------
def run_strategy():
    wait_until("09:20")
    today = datetime.date.today().strftime("%Y-%m-%d")

    
    # Step 2: Collect 9:20 - 9:30 range using 1-min candles
    fromtime = f"{today} 09:20"
    totime   = f"{today} 09:30"
    nifty_token = "99926000"  # Nifty 50 spot index

    params = {
        "exchange": "NSE",
        "symboltoken": nifty_token,
        "interval": "ONE_MINUTE",   # fetch 1-min candles
        "fromdate": fromtime,
        "todate": totime
    }
    candles = smartApi.getCandleData(params)

    if not candles["status"]:
        logger.error("Candle fetch failed")
        return

    # Convert to DataFrame
    df = pd.DataFrame(candles["data"], columns=["time","open","high","low","close","volume"])

    # Calculate breakout range from all 1-min candles between 9:20–9:30
    range_high = df["high"].max()
    range_low  = df["low"].min()
    logger.info(f"Range High={range_high}, Range Low={range_low}")



    # Step 2: Monitor breakout
    trades_taken = 0
    breakout_side = None

    while trades_taken < MAX_TRADES:
        spot_price = get_ltp("NSE", "NIFTY", nifty_token)

        # BUY side breakout (spot > morning range high)
        if spot_price > range_high and breakout_side != "BUY":
            breakout_side = "BUY"
            symbol, token, lot_size = find_atm_option(spot_price, "CE")
            if symbol is None or token is None or lot_size is None:
                logger.error("Could not find CE option — skipping order")
            else:
                qty = int(LOTS) * int(lot_size)        # correct quantity = lots * lot_size
                logger.info(f"Placing BUY CE: symbol={symbol}, lots={LOTS}, lot_size={lot_size}, qty={qty}")
                order_id = place_order(token, symbol, "BUY", qty)
                logger.info(f"Entered CE: {symbol} | OrderID={order_id}")
                monitor_trade(symbol, token, breakout_side)
                trades_taken += 1

        # SELL side breakout (spot < morning range low) — here we buy PE (directional long)
        elif spot_price < range_low and breakout_side != "SELL":
            breakout_side = "SELL"
            symbol, token, lot_size = find_atm_option(spot_price, "PE")
            if symbol is None or token is None or lot_size is None:
                logger.error("Could not find PE option — skipping order")
            else:
                qty = int(LOTS) * int(lot_size)
                logger.info(f"Placing BUY PE: symbol={symbol}, lots={LOTS}, lot_size={lot_size}, qty={qty}")
                order_id = place_order(token, symbol, "BUY", qty)
                logger.info(f"Entered PE: {symbol} | OrderID={order_id}")
                monitor_trade(symbol, token, breakout_side)
                trades_taken += 1

        time.sleep(5)
    # # Step 2: Monitor breakout
    # trades_taken = 0
    # breakout_side = None

    # while trades_taken < MAX_TRADES:
    #     spot_price = get_ltp("NSE", "NIFTY", nifty_token)

    #     if spot_price > range_high and breakout_side != "BUY":
    #         breakout_side = "BUY"
    #         symbol, token = find_atm_option(spot_price, "CE")
    #         order_id = place_order(token, symbol, "BUY", LOTS*50)
    #         logger.info(f"Entered CE: {symbol} | OrderID={order_id}")
    #         monitor_trade(symbol, token, breakout_side)
    #         trades_taken += 1

    #     elif spot_price < range_low and breakout_side != "SELL":
    #         breakout_side = "SELL"
    #         symbol, token = find_atm_option(spot_price, "PE")
    #         order_id = place_order(token, symbol, "BUY", LOTS*50)
    #         logger.info(f"Entered PE: {symbol} | OrderID={order_id}")
    #         monitor_trade(symbol, token, breakout_side)
    #         trades_taken += 1

    #     time.sleep(5)

# ---------------- TRADE MONITOR ----------------
def monitor_trade(symbol, token, side):
    # Get entry price from option LTP
    entry_price = get_ltp("NFO", symbol, token)
    sl = entry_price - STOPLOSS
    target = entry_price + TARGET
    logger.info(f"Monitoring {symbol} | Entry={entry_price} | SL={sl} | Target={target}")

    sws = SmartWebSocketV2(authToken, config["api_key"], config["client_id"], feedToken)

    token_list = [{"exchangeType": 2, "tokens": [str(token)]}]  # NFO = 2

    
def on_data(wsapp, message):
    try:
        ltp = float(message["last_traded_price"]) / 100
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



    def on_open(wsapp):
        logger.info("WebSocket open, subscribing...")
        sws.subscribe("corr-123", 1, token_list)

    def on_error(wsapp, error):
        logger.error(f"WebSocket error: {error}")

    def on_close(wsapp):
        logger.info("WebSocket closed")

    sws.on_open = on_open
    sws.on_data = on_data
    sws.on_error = on_error
    sws.on_close = on_close
    sws.connect()




# ---------------- RUN ----------------
if __name__ == "__main__":
    run_strategy()
    logger.info("Strategy Finished. Auto square-off at 3:30 if any open positions.")
