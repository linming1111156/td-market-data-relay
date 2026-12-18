#!/usr/bin/env python3
"""Compare historical candle rows with mounted Relay captures; export only missing minutes."""
import argparse
import csv
import datetime as dt
import io
import json
from decimal import Decimal
from pathlib import Path

import zstandard as zstd

MINUTE = 60_000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", required=True, type=Path)
    parser.add_argument("--backfill", required=True, type=Path)
    args = parser.parse_args()
    report = json.loads((args.backfill / "backfill-report.json").read_text())
    start, end = report["start_ms"], report["end_ms"]
    with (args.backfill / "usdm-klines-1m.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        historical = {int(row["open_time_ms"]): row for row in reader}
    original, conflicts = {}, set()
    files = 0
    for root in args.root:
        for path in root.rglob("*.jsonl.zst"):
            if "usdm-klines-1m" not in path.parts:
                continue
            files += 1
            with path.open("rb") as compressed:
                with io.BufferedReader(zstd.ZstdDecompressor().stream_reader(compressed)) as stream:
                    for line in stream:
                        row = json.loads(line)
                        if (row.get("record_type") != "market_frame"
                                or row.get("accepted_for_sequence") is False
                                or row.get("accepted_for_book") is False):
                            continue
                        opened, closed = row.get("kline_open_time_ms"), row.get("kline_closed")
                        if opened is None or closed is None:
                            k = json.loads(row.get("raw_frame", "{}")).get("k", {})
                            opened, closed = k.get("t"), k.get("x")
                        if closed is not True or not isinstance(opened, int) or not start <= opened < end:
                            continue
                        raw = json.loads(row.get("raw_frame", "{}")).get("k", {})
                        prices = tuple(Decimal(str(raw[k])) for k in ("o", "h", "l", "c"))
                        if opened in original and original[opened] != prices:
                            conflicts.add(opened)
                        original[opened] = prices
    added = sorted(set(historical) - set(original))
    mismatches = []
    for t in set(historical) & set(original):
        prices = tuple(Decimal(historical[t][k]) for k in ("open", "high", "low", "close"))
        if prices != original[t]:
            mismatches.append(t)
    with (args.backfill / "usdm-klines-missing-only.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for t in added:
            writer.writerow(historical[t])
    funding = json.loads((args.backfill / "funding-settlements.json").read_text())
    times = sorted(row["fundingTime"] for row in funding)
    gaps = [b-a for a,b in zip(times,times[1:])]
    result = {"event": "backfill_reconciled", "source_archives": files,
              "original_minutes": len(original), "historical_minutes": len(historical),
              "added_minutes": len(added), "remaining_missing_minutes": (end-start)//MINUTE-len(set(original)|set(historical)),
              "original_conflicts": len(conflicts), "overlap_ohlc_mismatches": len(mismatches),
              "funding_rows": len(times), "funding_first_utc": dt.datetime.fromtimestamp(times[0]/1000,dt.timezone.utc).isoformat() if times else None,
              "funding_last_utc": dt.datetime.fromtimestamp(times[-1]/1000,dt.timezone.utc).isoformat() if times else None,
              "funding_max_spacing_hours": max(gaps)/3_600_000 if gaps else None,
              "failed_archives": [a for a in report["kline_archives"] if "error" in a]}
    (args.backfill / "reconciliation.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
