#!/usr/bin/env python3
"""Fetch historical BTCUSDT USD-M candles and settled funding as separate inputs."""
import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

UTC = dt.timezone.utc
MINUTE = 60_000
VISION = "https://data.binance.vision/data/futures/um/daily/klines/BTCUSDT/1m"
FUNDING = "https://fapi.binance.com/fapi/v1/fundingRate"


def stamp(value):
    return int(dt.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1000)


def fetch(url, limit):
    with urllib.request.urlopen(url, timeout=30) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("response too large")
    return data


def candle_day(day):
    name = f"BTCUSDT-1m-{day}.zip"
    url = f"{VISION}/{name}"
    try:
        data = fetch(url, 16 * 1024 * 1024)
        checksum = fetch(url + ".CHECKSUM", 4096).decode().split()[0].lower()
        digest = hashlib.sha256(data).hexdigest()
        if digest != checksum:
            raise ValueError("archive checksum mismatch")
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = archive.namelist()
            if len(names) != 1 or not names[0].endswith(".csv"):
                raise ValueError("unexpected archive contents")
            rows = list(csv.reader(io.TextIOWrapper(archive.open(names[0]), encoding="utf-8")))
        result = []
        for row in rows:
            if row and row[0] == "open_time":
                continue
            if len(row) < 7:
                raise ValueError("short kline row")
            opened, closed = int(row[0]), int(row[6])
            prices = [float(row[i]) for i in (1, 2, 3, 4)]
            if opened % MINUTE or closed != opened + MINUTE - 1 or not all(
                    math.isfinite(p) and p > 0 for p in prices):
                raise ValueError("invalid kline")
            result.append((opened, row))
        return result, {"url": url, "sha256": digest, "rows": len(result)}
    except (OSError, ValueError, zipfile.BadZipFile, IndexError) as error:
        return [], {"url": url, "error": f"{type(error).__name__}: {error}"}


def funding_rows(start, end, out):
    cursor, rows, pages, errors = start, {}, [], []
    while cursor < end:
        url = FUNDING + "?" + urllib.parse.urlencode({
            "symbol": "BTCUSDT", "startTime": cursor, "endTime": end - 1, "limit": 1000})
        try:
            raw = fetch(url, 4 * 1024 * 1024)
            page = json.loads(raw)
            if not isinstance(page, list):
                raise ValueError("funding response is not a list")
            for row in page:
                t = row.get("fundingTime")
                rate = float(row["fundingRate"])
                if (row.get("symbol") != "BTCUSDT" or not isinstance(t, int)
                        or not cursor <= t < end or not math.isfinite(rate)):
                    raise ValueError("invalid funding settlement")
                if t in rows and rows[t] != row:
                    raise ValueError("conflicting funding settlement")
            digest = hashlib.sha256(raw).hexdigest()
            filename = f"funding-response-{len(pages):03d}.json"
            (out / filename).write_bytes(raw)
            pages.append({"url": url, "sha256": digest, "file": filename, "rows": len(page)})
            for row in page:
                rows[row["fundingTime"]] = row
            if len(page) < 1000:
                break
            next_cursor = max(row["fundingTime"] for row in page) + 1
            if next_cursor <= cursor:
                raise ValueError("funding pagination did not advance")
            cursor = next_cursor
            time.sleep(0.25)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            errors.append(f"{type(error).__name__}: {error}")
            break
    return [rows[t] for t in sorted(rows)], pages, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-11-10T11:27:00Z")
    parser.add_argument("--end", default="2026-12-18T05:17:00Z", help="exclusive")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start, end = stamp(args.start), stamp(args.end)
    if start >= end or start % MINUTE or end % MINUTE:
        parser.error("provide a positive minute-aligned UTC interval")
    args.output.mkdir(parents=True, exist_ok=False)
    day = dt.datetime.fromtimestamp(start / 1000, UTC).date()
    last = dt.datetime.fromtimestamp((end - 1) / 1000, UTC).date()
    days = []
    while day <= last:
        days.append(day.isoformat())
        day += dt.timedelta(days=1)
    archives, candles, conflicts = [], {}, set()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for rows, source in pool.map(candle_day, days):
            archives.append(source)
            for opened, row in rows:
                if not start <= opened < end:
                    continue
                if opened in candles and candles[opened] != row:
                    conflicts.add(opened)
                else:
                    candles[opened] = row
    for opened in conflicts:
        candles.pop(opened, None)
    with (args.output / "usdm-klines-1m.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["open_time_ms", "open", "high", "low", "close", "volume",
                         "close_time_ms", "quote_volume", "trades", "taker_buy_base",
                         "taker_buy_quote", "ignore"])
        for t in sorted(candles):
            writer.writerow(candles[t][:12])
    funding, pages, errors = funding_rows(start, end, args.output)
    (args.output / "funding-settlements.json").write_text(json.dumps(funding, indent=2) + "\n")
    missing = []
    for t in range(start, end, MINUTE):
        if t not in candles:
            if missing and missing[-1][1] == t:
                missing[-1][1] = t + MINUTE
            else:
                missing.append([t, t + MINUTE])
    report = {"schema": "laya_historical_backfill_v1", "start_ms": start, "end_ms": end,
              "kline_rows": len(candles), "missing_kline_minutes": sum((b-a)//MINUTE for a,b in missing),
              "missing_kline_ranges_ms": missing, "conflicting_minutes": len(conflicts),
              "kline_archives": archives, "funding_rows": len(funding),
              "funding_pages": pages, "funding_errors": errors,
              "funding_completeness": "API response only; verify expected settlement schedule before use"}
    (args.output / "backfill-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"event": "historical_backfill_complete", "kline_rows": len(candles),
                      "missing_kline_minutes": report["missing_kline_minutes"],
                      "failed_kline_archives": sum("error" in a for a in archives),
                      "funding_rows": len(funding), "funding_errors": errors,
                      "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
