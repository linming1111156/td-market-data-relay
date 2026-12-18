#!/usr/bin/env python3
"""Fetch historical USD-M mark price candles without synthesizing tick data."""
import argparse
import csv
import datetime as dt
import hashlib
import json
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import laya_historical_backfill as common

common.VISION = ("https://data.binance.vision/data/futures/um/daily/"
                 "markPriceKlines/BTCUSDT/1m")
MARK_API = "https://fapi.binance.com/fapi/v1/markPriceKlines"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-11-10T11:27:00Z")
    parser.add_argument("--end", default="2026-12-18T05:17:00Z", help="exclusive")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    start, end = common.stamp(args.start), common.stamp(args.end)
    if start >= end or start % common.MINUTE or end % common.MINUTE:
        parser.error("provide a positive minute-aligned interval")
    args.output.mkdir(parents=True, exist_ok=False)
    day = dt.datetime.fromtimestamp(start / 1000, common.UTC).date()
    last = dt.datetime.fromtimestamp((end - 1) / 1000, common.UTC).date()
    days = []
    while day <= last:
        days.append(day.isoformat())
        day += dt.timedelta(days=1)
    bars, conflicts, sources = {}, set(), []

    def add(opened, row):
        if not start <= opened < end:
            return
        if opened in bars and bars[opened] != row:
            conflicts.add(opened)
        else:
            bars[opened] = row

    with ThreadPoolExecutor(max_workers=4) as pool:
        for day, (rows, source) in zip(days, pool.map(common.candle_day, days)):
            sources.append(source)
            for opened, row in rows:
                add(opened, row)
            # A not-yet-published daily archive can be obtained from the
            # official historical candle endpoint. Other errors remain gaps.
            if "HTTP Error 404" not in source.get("error", ""):
                continue
            day_start = int(dt.datetime.fromisoformat(day).replace(tzinfo=common.UTC).timestamp() * 1000)
            lo, hi = max(start, day_start), min(end, day_start + 86_400_000)
            url = MARK_API + "?" + urllib.parse.urlencode({
                "symbol": "BTCUSDT", "interval": "1m", "startTime": lo,
                "endTime": hi - 1, "limit": 1500})
            try:
                raw = common.fetch(url, 4 * 1024 * 1024)
                page = json.loads(raw)
                if not isinstance(page, list):
                    raise ValueError("invalid mark candle response")
                validated = []
                for values in page:
                    row = [str(v) for v in values]
                    opened, closed = int(row[0]), int(row[6])
                    prices = [float(row[i]) for i in (1, 2, 3, 4)]
                    if (not lo <= opened < hi or opened % common.MINUTE
                            or closed != opened + common.MINUTE - 1
                            or not all(0 < p < float("inf") for p in prices)):
                        raise ValueError("invalid mark candle")
                    validated.append((opened, row))
                name = f"mark-api-{day}.json"
                (args.output / name).write_bytes(raw)
                sources.append({"url": url, "file": name, "sha256": hashlib.sha256(raw).hexdigest(),
                                "rows": len(validated)})
                for opened, row in validated:
                    add(opened, row)
            except (OSError, ValueError, TypeError, IndexError) as error:
                sources.append({"url": url, "error": f"{type(error).__name__}: {error}"})
    for opened in conflicts:
        bars.pop(opened, None)
    with (args.output / "usdm-mark-price-1m.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["open_time_ms", "open", "high", "low", "close", "volume",
                         "close_time_ms", "quote_volume", "trades", "taker_buy_base",
                         "taker_buy_quote", "ignore"])
        for t in sorted(bars):
            writer.writerow(bars[t][:12])
    missing = []
    for t in range(start, end, common.MINUTE):
        if t not in bars:
            if missing and missing[-1][1] == t:
                missing[-1][1] += common.MINUTE
            else:
                missing.append([t, t + common.MINUTE])
    summary = {"schema": "laya_mark_price_backfill_v1", "start_ms": start, "end_ms": end,
               "rows": len(bars), "missing_minutes": sum((b-a)//common.MINUTE for a,b in missing),
               "missing_ranges_ms": missing, "conflicting_minutes": len(conflicts), "sources": sources,
               "time_basis": "historical exchange mark candles; not live receive-time or tick data"}
    (args.output / "mark-backfill-report.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"event": "mark_backfill_complete", "rows": len(bars),
                      "missing_minutes": summary["missing_minutes"],
                      "conflicts": len(conflicts),
                      "source_errors": [s for s in sources if "error" in s],
                      "missing_ranges_ms": missing}), flush=True)


if __name__ == "__main__":
    main()
