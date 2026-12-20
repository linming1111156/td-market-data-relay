#!/usr/bin/env python3
"""Fetch and normalize a contiguous year of official Binance Vision BTCUSDT UM data.

The output is kept separate from VPS captures. Monthly archive checksums are
verified; incomplete months and minute gaps are reported rather than filled.
Funding timestamps are snapped to the scheduled 8-hour boundary, and the mark
price is taken from the last completed mark-price minute at that boundary.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

MINUTE_MS = 60_000
FUNDING_MS = 8 * 60 * MINUTE_MS
BASE = "https://data.binance.vision/data/futures/um/monthly"
START = int(datetime(2025, 11, 1, tzinfo=timezone.utc).timestamp() * 1000)
END = int(datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp() * 1000)


def months(start_ms: int, end_ms: int) -> list[str]:
    start = datetime.fromtimestamp(start_ms / 1000, timezone.utc)
    end = datetime.fromtimestamp((end_ms - 1) / 1000, timezone.utc)
    result = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        result.append(f"{year:04d}-{month:02d}")
        year += month // 12
        month = month % 12 + 1
    return result


def fetch(url: str, path: Path) -> bytes:
    if path.exists():
        payload = path.read_bytes()
    else:
        request = urllib.request.Request(url, headers={"User-Agent": "LayaResearch/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response:
            payload = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return payload


def verified_archive(url: str, cache: Path) -> tuple[bytes, str]:
    archive_path = cache / Path(url).name
    payload = fetch(url, archive_path)
    checksum_payload = fetch(url + ".CHECKSUM", cache / (Path(url).name + ".CHECKSUM"))
    expected = checksum_payload.decode("ascii").strip().split()[0].lower()
    actual = hashlib.sha256(payload).hexdigest()
    if expected != actual:
        raise ValueError(f"Binance Vision checksum mismatch for {Path(url).name}")
    return payload, actual


def read_archive(payload: bytes):
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"expected one CSV in monthly archive; found {members}")
        with archive.open(members[0]) as binary:
            stream = io.TextIOWrapper(binary, encoding="utf-8", newline="")
            yield from csv.DictReader(stream)


def parse_klines(payload: bytes, *, mark: bool, start: int, end: int) -> dict[int, tuple]:
    result = {}
    for row in read_archive(payload):
        try:
            t = int(row["open_time"])
            values = tuple(float(row[name]) for name in ("open", "high", "low", "close"))
            if not mark:
                volume = float(row["volume"])
                quote = float(row["quote_volume"])
                trades = int(row["count"])
                taker_base = float(row["taker_buy_volume"])
                taker_quote = float(row["taker_buy_quote_volume"])
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"malformed Binance Vision kline row: {row}") from exc
        o, high, low, close = values
        if (t % MINUTE_MS or not all(math.isfinite(x) and x > 0 for x in values)
                or high < max(o, close, low) or low > min(o, close)):
            raise ValueError(f"invalid Binance Vision OHLC row at {t}")
        if start <= t < end:
            if mark:
                result[t] = values
            else:
                result[t] = (*values, volume, quote, trades, taker_base, taker_quote)
    return result


def missing_minutes(times: list[int], start: int, end: int) -> dict:
    present = set(times)
    expected = (end - start) // MINUTE_MS
    missing = [t for t in range(start, end, MINUTE_MS) if t not in present]
    runs = []
    for t in missing:
        if not runs or t != runs[-1][-1] + MINUTE_MS:
            runs.append([t])
        else:
            runs[-1].append(t)
    return {"expected_minutes": expected, "observed_minutes": len(times),
            "missing_minutes": len(missing), "gap_runs": len(runs),
            "first_gap_open_ms": runs[0][0] if runs else None,
            "last_gap_open_ms": runs[-1][-1] if runs else None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    months_used = months(START, END)
    usdm, marks, raw_funding, checksums = {}, {}, {}, []
    for month in months_used:
        for kind, market, target in (
            ("klines", "usdm", usdm), ("markPriceKlines", "mark", marks),
        ):
            filename = f"BTCUSDT-1m-{month}.zip"
            url = f"{BASE}/{kind}/BTCUSDT/1m/{filename}"
            payload, digest = verified_archive(url, args.cache)
            rows = parse_klines(payload, mark=(market == "mark"), start=START, end=END)
            collisions = set(target).intersection(rows)
            if collisions:
                raise ValueError(f"duplicate monthly rows in {market}: {len(collisions)}")
            target.update(rows)
            checksums.append({"url": url, "sha256": digest, "rows": len(rows)})

        filename = f"BTCUSDT-fundingRate-{month}.zip"
        url = f"{BASE}/fundingRate/BTCUSDT/{filename}"
        payload, digest = verified_archive(url, args.cache)
        count = 0
        for row in read_archive(payload):
            try:
                raw_time = int(row["calc_time"])
                interval = int(row["funding_interval_hours"])
                rate = float(row["last_funding_rate"])
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"malformed funding row in {filename}: {row}") from exc
            if interval != 8 or not math.isfinite(rate):
                raise ValueError(f"unexpected Funding interval/rate in {filename}")
            boundary = round(raw_time / FUNDING_MS) * FUNDING_MS
            if START <= boundary < END:
                if boundary in raw_funding and raw_funding[boundary] != rate:
                    raise ValueError(f"conflicting Funding records at {boundary}")
                raw_funding[boundary] = rate
                count += 1
        checksums.append({"url": url, "sha256": digest, "rows": count})

    if not usdm or not marks or not raw_funding:
        raise ValueError("yearly source set is empty")
    missing_funding_marks = []
    funding_rows = []
    for boundary, rate in sorted(raw_funding.items()):
        mark_time = boundary - MINUTE_MS
        if mark_time not in marks:
            missing_funding_marks.append(boundary)
            continue
        funding_rows.append({"symbol": "BTCUSDT", "fundingTime": boundary,
                             "fundingRate": rate, "markPrice": marks[mark_time][3]})

    def write_bars(path: Path, rows: dict[int, tuple], fields: tuple[str, ...]):
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows((t, *rows[t]) for t in sorted(rows))

    write_bars(args.output / "usdm-klines-1m.csv", usdm,
               ("open_time_ms", "open", "high", "low", "close", "volume",
                "quote_volume", "trades", "taker_buy_base", "taker_buy_quote"))
    write_bars(args.output / "usdm-mark-price-1m.csv", marks,
               ("open_time_ms", "open", "high", "low", "close"))
    (args.output / "funding-settlements.json").write_text(
        json.dumps(funding_rows, separators=(",", ":")) + "\n")
    manifest = {
        "event": "laya_binance_vision_year_download_complete",
        "source": "https://data.binance.vision/data/futures/um/monthly",
        "attribution": "Official Binance Vision UM monthly archives",
        "range_start_utc": datetime.fromtimestamp(START / 1000, timezone.utc).isoformat(),
        "range_end_exclusive_utc": datetime.fromtimestamp(END / 1000, timezone.utc).isoformat(),
        "months": months_used,
        "usdm_1m": missing_minutes(sorted(usdm), START, END),
        "mark_1m": missing_minutes(sorted(marks), START, END),
        "funding_rows": len(funding_rows),
        "funding_rows_missing_prior_mark_minute": len(missing_funding_marks),
        "funding_first_time_ms": funding_rows[0]["fundingTime"] if funding_rows else None,
        "funding_last_time_ms": funding_rows[-1]["fundingTime"] if funding_rows else None,
        "funding_mark_price_policy": "close of the last completed mark-price 1m candle before normalized 8h boundary",
        "archives": checksums,
        "gaps_filled": False,
    }
    (args.output / "binance-vision-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
