#!/usr/bin/env python3
"""Read the account's Binance USDⓈ-M Futures leverage brackets.

Uses only the standard library. Prompts for an API key and secret without
echoing them, makes read-only GET requests, and never writes credentials.
The key needs read access to USDⓈ-M Futures account information; no trading
permission is used by this script.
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


def query_brackets(api_key: str, api_secret: str, symbol: str) -> dict:
    clock = get_json(f"{BASE_URL}/fapi/v1/time")
    if not isinstance(clock, dict) or "serverTime" not in clock:
        raise ValueError("Binance server-time response did not contain serverTime")

    params = urlencode({
        "symbol": symbol,
        "timestamp": int(clock["serverTime"]),
        "recvWindow": RECV_WINDOW_MS,
    })
    signature = hmac.new(
        api_secret.encode("utf-8"), params.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    result = get_json(
        f"{BASE_URL}/fapi/v1/leverageBracket?{params}&signature={signature}",
        api_key=api_key,
    )
    if not isinstance(result, list):
        raise ValueError(f"Unexpected leverage-bracket response: {result!r}")
    matching = [row for row in result
                if isinstance(row, dict) and row.get("symbol") == symbol]
    if len(matching) != 1 or not isinstance(matching[0].get("brackets"), list):
        raise ValueError(f"No bracket list returned for {symbol}")
    return matching[0]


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
        account = query_brackets(api_key, api_secret, symbol)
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
    if "notionalCoef" in account:
        print(f"Account notional coefficient: {account['notionalCoef']}")
    print("bracket | initial leverage | notional floor | notional cap | maintenance margin ratio | cum")
    for bracket in account["brackets"]:
        print(" | ".join(str(bracket.get(key, "")) for key in (
            "bracket", "initialLeverage", "notionalFloor", "notionalCap",
            "maintMarginRatio", "cum")))
    print("Note: this endpoint does not return a liquidation-fee rate.")
    print("Credentials were used in memory for this request only; they were not saved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
