#!/usr/bin/env python3
"""Fetch Binance Vision daily USD-M metrics and emit a checked CSV manifest."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

BASE = "https://data.binance.vision/data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-{}.zip"
FIELDS = ("create_time", "symbol", "sum_open_interest", "sum_open_interest_value",
          "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
          "count_long_short_ratio", "sum_taker_long_short_vol_ratio")


def download(day: date, cache: Path) -> tuple[str, bytes | None, str | None]:
    name = f"BTCUSDT-metrics-{day.isoformat()}.zip"
    archive_path = cache / name
    checksum_path = cache / (name + ".CHECKSUM")
    try:
        if archive_path.exists() and checksum_path.exists():
            payload = archive_path.read_bytes()
            checksum = checksum_path.read_text().split()[0]
        else:
            with urllib.request.urlopen(BASE.format(day.isoformat()), timeout=45) as response:
                payload = response.read()
            with urllib.request.urlopen(BASE.format(day.isoformat()) + ".CHECKSUM", timeout=30) as response:
                checksum = response.read().decode("ascii").split()[0]
            archive_path.parent.mkdir(parents=True, exist_ok=True)
            archive_path.write_bytes(payload)
            checksum_path.write_text(checksum + "  " + name + "\n")
        actual = hashlib.sha256(payload).hexdigest()
        if actual != checksum:
            return day.isoformat(), None, "checksum_mismatch"
        return day.isoformat(), payload, actual
    except Exception as exc:  # report missing dates; do not synthesize rows
        return day.isoformat(), None, f"{type(exc).__name__}: {exc}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", default="2025-11-01")
    parser.add_argument("--end-exclusive", default="2026-12-01")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end_exclusive)
    days = [start + timedelta(days=i) for i in range((end - start).days)]
    args.cache.mkdir(parents=True, exist_ok=True)
    rows, archives, errors = [], [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download, day, args.cache) for day in days]
        for future in as_completed(futures):
            day, payload, digest = future.result()
            if payload is None:
                errors.append({"date": day, "error": digest})
                continue
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                members = [name for name in archive.namelist() if name.endswith(".csv")]
                if len(members) != 1:
                    errors.append({"date": day, "error": f"unexpected CSV members {members}"})
                    continue
                with archive.open(members[0]) as binary:
                    text = io.TextIOWrapper(binary, encoding="utf-8", newline="")
                    reader = csv.DictReader(text)
                    if tuple(reader.fieldnames or ()) != FIELDS:
                        errors.append({"date": day, "error": f"unexpected fields {reader.fieldnames}"})
                        continue
                    day_rows = [row for row in reader]
                    rows.extend(day_rows)
            archives.append({"date": day, "sha256": digest, "rows": len(day_rows)})
    rows.sort(key=lambda row: row["create_time"])
    # Identical duplicate timestamps are collapsed; conflicting duplicates are masked.
    merged, conflicts = {}, set()
    for row in rows:
        timestamp = row["create_time"]
        old = merged.get(timestamp)
        if old is not None and old != row:
            conflicts.add(timestamp)
        else:
            merged[timestamp] = row
    for timestamp in conflicts:
        merged.pop(timestamp, None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(merged[t] for t in sorted(merged))
    report = {"schema": "laya_binance_vision_metrics_manifest_v1",
              "source": "Binance Vision UM daily metrics",
              "range_start": args.start, "range_end_exclusive": args.end_exclusive,
              "days_expected": len(days), "archives_verified": len(archives),
              "archive_errors": errors, "row_count": len(merged),
              "duplicate_conflict_timestamps_masked": len(conflicts),
              "first_timestamp": min(merged) if merged else None,
              "last_timestamp": max(merged) if merged else None,
              "columns": list(FIELDS), "archives": sorted(archives, key=lambda x: x["date"])}
    manifest = args.output.with_suffix(".manifest.json")
    manifest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"event": "laya_binance_metrics_fetch_complete",
                      "output": str(args.output), "manifest": str(manifest),
                      "days_expected": len(days), "archives_verified": len(archives),
                      "row_count": len(merged), "errors": errors,
                      "duplicate_conflicts_masked": len(conflicts)}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
