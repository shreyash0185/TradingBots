from SmartApi import SmartConnect
import pyotp, json
from logzero import logger

# Load config
with open("config.json") as f:
    config = json.load(f)

# Initialize SmartAPI
smartApi = SmartConnect(config["api_key"])

# Generate TOTP
totp = pyotp.TOTP(config["totp_secret"]).now()

# Login
data = smartApi.generateSession(config["client_id"], config["pin"], totp)

if not data["status"]:
    logger.error("Login Failed: %s", data)
else:
    logger.info("Login successful ✅")
    authToken = data['data']['jwtToken']
    refreshToken = data['data']['refreshToken']
    feedToken = smartApi.getfeedToken()
    logger.info("Auth Token: %s", authToken[:20] + "...")

    # Fetch User Profile
    profile = smartApi.getProfile(refreshToken)
    logger.info(f"User Profile: {profile}")

    # Fetch Feed Token
    feedToken = smartApi.getfeedToken()
    logger.info(f"Feed Token: {feedToken}")

# Place Order Example
    try:
        orderparams = {
            "variety": "NORMAL",
            "tradingsymbol": "SBIN-EQ",   # SBI stock
            "symboltoken": "3045",        # Token for SBIN
            "transactiontype": "BUY",
            "exchange": "NSE",
            "ordertype": "LIMIT",
            "producttype": "INTRADAY",
            "duration": "DAY",
            "price": "720",               # Example price (adjust near market price)
            "squareoff": "0",
            "stoploss": "0",
            "quantity": "1"
        }

        orderid = smartApi.placeOrder(orderparams)
        logger.info(f"Order placed successfully! ID: {orderid}")

    except Exception as e:
        logger.error(f"Order placement failed: {e}")