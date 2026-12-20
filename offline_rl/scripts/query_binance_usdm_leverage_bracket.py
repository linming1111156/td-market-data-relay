#!/usr/bin/env python3
"""Read account-specific Binance USDⓈ-M risk inputs for one symbol.

Uses only the standard library. Prompts for an API key and secret without
echoing them, and makes read-only GET requests for leverage brackets, account
commission rates, symbol configuration, and current position-risk settings.
Credentials and account results are not written to disk. No trading permission
is used by this script.
"""
from __future__ import annotations

import getpass
import hashlib
import hmac
import json
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


BASE_URL = "https://fapi.binance.com"
TIMEOUT_SECONDS = 15
RECV_WINDOW_MS = 5_000


def get_json(url: str, *, api_key: str | None = None) -> object:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["X-MBX-APIKEY"] = api_key
    request = Request(url, headers=headers, method="GET")
    with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return json.loads(response.read())


def signed_get(path: str, params: dict[str, str], api_key: str,
               api_secret: str) -> object:
    clock = get_json(f"{BASE_URL}/fapi/v1/time")
    if not isinstance(clock, dict) or "serverTime" not in clock:
        raise ValueError("Binance server-time response did not contain serverTime")
    query_params = dict(params)
    query_params["timestamp"] = str(int(clock["serverTime"]))
    query_params["recvWindow"] = str(RECV_WINDOW_MS)
    query = urlencode(query_params)
    signature = hmac.new(api_secret.encode("utf-8"), query.encode("utf-8"),
                         hashlib.sha256).hexdigest()
    return get_json(f"{BASE_URL}{path}?{query}&signature={signature}", api_key=api_key)


def query_account_inputs(api_key: str, api_secret: str, symbol: str) -> dict:
    bracket_result = signed_get("/fapi/v1/leverageBracket", {"symbol": symbol},
                                api_key, api_secret)
    if not isinstance(bracket_result, list):
        raise ValueError("Unexpected leverage-bracket response type")
    matching = [row for row in bracket_result
                if isinstance(row, dict) and row.get("symbol") == symbol]
    if len(matching) != 1 or not isinstance(matching[0].get("brackets"), list):
        raise ValueError(f"No bracket list returned for {symbol}")

    commission = signed_get("/fapi/v1/commissionRate", {"symbol": symbol},
                            api_key, api_secret)
    if not isinstance(commission, dict) or commission.get("symbol") != symbol:
        raise ValueError(f"No commission-rate response returned for {symbol}")

    config_result = signed_get("/fapi/v1/symbolConfig", {"symbol": symbol},
                               api_key, api_secret)
    if isinstance(config_result, dict):
        config_result = [config_result]
    if not isinstance(config_result, list):
        raise ValueError("Unexpected symbol-configuration response type")
    configs = [row for row in config_result
               if isinstance(row, dict) and row.get("symbol") == symbol]

    position_result = signed_get("/fapi/v3/positionRisk", {"symbol": symbol},
                                 api_key, api_secret)
    if isinstance(position_result, dict):
        position_result = [position_result]
    if not isinstance(position_result, list):
        raise ValueError("Unexpected position-risk response type")
    positions = [row for row in position_result
                 if isinstance(row, dict) and row.get("symbol") == symbol]

    return {"symbol": symbol, "brackets": matching[0]["brackets"],
            "notionalCoef": matching[0].get("notionalCoef"),
            "commission": commission, "configs": configs, "positions": positions}


def main() -> int:
    symbol = input("USDⓈ-M symbol [BTCUSDT]: ").strip().upper() or "BTCUSDT"
    if not symbol.isalnum():
        print("Symbol must contain only letters and digits.", file=sys.stderr)
        return 2

    api_key = getpass.getpass("Binance API Key (hidden): ").strip()
    api_secret = getpass.getpass("Binance API Secret (hidden): ").strip()
    if not api_key or not api_secret:
        print("Both API Key and Secret are required.", file=sys.stderr)
        return 2

    try:
        account = query_account_inputs(api_key, api_secret, symbol)
    except HTTPError as error:
        try:
            detail = json.loads(error.read())
            message = detail.get("msg", "request rejected") if isinstance(detail, dict) else "request rejected"
        except (ValueError, OSError):
            message = "request rejected"
        print(f"Binance HTTP {error.code}: {message}", file=sys.stderr)
        return 1
    except (URLError, TimeoutError, OSError, ValueError) as error:
        print(f"Binance bracket query failed: {error}", file=sys.stderr)
        return 1

    print(f"Symbol: {account['symbol']}")
    if account["notionalCoef"] is not None:
        print(f"Account notional coefficient: {account['notionalCoef']}")
    print("\nLeverage and maintenance-margin brackets")
    print("bracket | initial leverage | notional floor | notional cap | maintenance margin ratio | cum")
    for bracket in account["brackets"]:
        print(" | ".join(str(bracket.get(key, "")) for key in (
            "bracket", "initialLeverage", "notionalFloor", "notionalCap",
            "maintMarginRatio", "cum")))

    commission = account["commission"]
    print("\nAccount commission rates")
    for key in ("makerCommissionRate", "takerCommissionRate",
                "buyerCommissionRate", "sellerCommissionRate"):
        if key in commission:
            print(f"{key}: {commission[key]}")

    print("\nCurrent symbol configuration")
    if not account["configs"]:
        print("No symbol-configuration row was returned.")
    else:
        for row in account["configs"]:
            fields = ("marginType", "isAutoAddMargin", "leverage", "maxNotionalValue")
            print(" | ".join(f"{key}={row.get(key, '')}" for key in fields))

    print("\nCurrent position-risk settings")
    if not account["positions"]:
        print("No position-risk rows were returned.")
    else:
        fields = ("positionSide", "positionAmt", "notional", "marginType", "isolated",
                  "leverage", "isolatedMargin", "isolatedWallet", "maintMargin",
                  "markPrice", "liquidationPrice")
        active = [row for row in account["positions"]
                  if float(row.get("positionAmt", 0) or 0) != 0]
        rows = active or account["positions"]
        for row in rows:
            print(" | ".join(f"{key}={row.get(key, '')}" for key in fields))
        if not active:
            print("No open BTCUSDT position; liquidationPrice is not an active-position check.")

    print("\nLiquidation-fee rate is not returned by these endpoints.")
    print("Credentials and account results were not saved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
