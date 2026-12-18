#!/usr/bin/env python3
"""Extract verified finalized USD-M Funding settlements from Relay archives.

Only funding_api_page rows whose raw response hash and decoded body agree with
the recorded rows are accepted. Missing or conflicting events are reported and
never synthesized.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import zstandard as zstd
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any


def _finite_number(value: Any, *, positive: bool = False) -> float | None:
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        return None
    try:
        number = float(Decimal(str(value)))
    except (InvalidOperation, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or (positive and number <= 0):
        return None
    return number


def _verified_page(record: dict[str, Any]) -> tuple[list[dict[str, Any]] | None, str | None]:
    if record.get("http_status") != 200:
        return None, "http_status_not_200"
    raw = record.get("raw_response")
    digest = record.get("raw_response_sha256")
    rows = record.get("funding_rows")
    if not isinstance(raw, str) or not isinstance(digest, str) or not isinstance(rows, list):
        return None, "response_fields_missing"
    raw_bytes = raw.encode("utf-8")
    if hashlib.sha256(raw_bytes).hexdigest() != digest:
        return None, "raw_response_hash_mismatch"
    try:
        decoded = json.loads(raw)
    except (TypeError, ValueError):
        return None, "raw_response_invalid_json"
    if decoded != rows:
        return None, "response_rows_mismatch"
    if record.get("record_count") != len(rows):
        return None, "record_count_mismatch"
    return rows, None


def extract(roots: list[tuple[str, Path]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_time: dict[int, dict[str, Any]] = {}
    conflicts: set[int] = set()
    totals: Counter[str] = Counter()
    record_types: Counter[str] = Counter()
    error_classes: Counter[str] = Counter()
    error_categories: Counter[str] = Counter()
    http_statuses: Counter[str] = Counter()
    legacy_error_messages: Counter[str] = Counter()
    page_rejections: Counter[str] = Counter()
    files = 0
    for alias, root in roots:
        for path in sorted(root.rglob("*.jsonl.zst")):
            if "usdm-finalized-funding" not in path.parts:
                continue
            files += 1
            try:
                sidecar_path = Path(str(path) + ".meta.json")
                sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
                if sidecar.get("closed") is not True:
                    totals["archives_not_closed"] += 1
                    continue
            except (OSError, ValueError, TypeError):
                totals["archives_missing_or_invalid_sidecar"] += 1
                continue
            try:
                with path.open("rb") as compressed:
                    decoder = zstd.ZstdDecompressor().stream_reader(compressed)
                    with io.BufferedReader(decoder) as reader:
                        for raw_line in reader:
                            if not raw_line.strip():
                                continue
                            totals["records_seen"] += 1
                            try:
                                record = json.loads(raw_line)
                            except (TypeError, ValueError):
                                totals["invalid_json_records"] += 1
                                continue
                            if not isinstance(record, dict):
                                totals["non_object_records"] += 1
                                continue
                            kind = record.get("record_type")
                            record_types[str(kind)] += 1
                            if kind == "funding_api_error":
                                totals["api_error_records"] += 1
                                error_message = record.get("error")
                                error_class = record.get("error_class")
                                error_category = record.get("error_category")
                                status = record.get("http_status")
                                if isinstance(error_message, str):
                                    legacy_error_messages[error_message[:160]] += 1
                                    if error_class is None:
                                        error_class = error_message.split(":", 1)[0]
                                    if status is None:
                                        match = re.search(r"HTTP Error (\d{3})\b", error_message)
                                        if match:
                                            status = int(match.group(1))
                                    if error_category is None and status is not None:
                                        error_category = "legacy_http_response"
                                error_classes[str(error_class or "<missing>")] += 1
                                error_categories[str(error_category or "<missing>")] += 1
                                if status is not None:
                                    http_statuses[str(status)] += 1
                                continue
                            if kind != "funding_api_page":
                                continue
                            totals["api_pages"] += 1
                            rows, rejection = _verified_page(record)
                            if rows is None:
                                totals["rejected_api_pages"] += 1
                                page_rejections[str(rejection)] += 1
                                continue
                            totals["verified_api_pages"] += 1
                            for row in rows:
                                totals["api_rows"] += 1
                                if not isinstance(row, dict) or row.get("symbol") != "BTCUSDT":
                                    totals["invalid_settlement_rows"] += 1
                                    continue
                                ts = row.get("fundingTime")
                                rate = _finite_number(row.get("fundingRate"))
                                mark = _finite_number(row.get("markPrice"), positive=True)
                                if (not isinstance(ts, int) or isinstance(ts, bool) or ts < 0
                                        or rate is None):
                                    totals["invalid_settlement_rows"] += 1
                                    continue
                                item = {
                                    "funding_time_ms": ts,
                                    "funding_rate": rate,
                                    "mark_price": mark,
                                    "symbol": "BTCUSDT",
                                    "source_archive": f"{alias}/{path.relative_to(root).as_posix()}",
                                    "page_received_at_unix_ns": record.get("received_at_unix_ns"),
                                    "raw_response_sha256": record["raw_response_sha256"],
                                    "source": "verified_finalized_funding_api_response",
                                }
                                previous = by_time.get(ts)
                                if previous is None:
                                    by_time[ts] = item
                                elif (previous["funding_rate"], previous["mark_price"]) == (
                                        item["funding_rate"], item["mark_price"]):
                                    totals["exact_duplicate_settlements"] += 1
                                else:
                                    conflicts.add(ts)
                                    totals["conflicting_settlement_rows"] += 1
            except (OSError, EOFError, zstd.ZstdError):
                totals["unreadable_archives"] += 1
    for ts in conflicts:
        by_time.pop(ts, None)
    settlements = [by_time[ts] for ts in sorted(by_time)]
    totals["settlements_accepted"] = len(settlements)
    totals["settlement_conflict_timestamps_masked"] = len(conflicts)
    totals["settlements_missing_mark_price"] = sum(row["mark_price"] is None for row in settlements)
    spacings = [right["funding_time_ms"] - left["funding_time_ms"]
                for left, right in zip(settlements, settlements[1:])]
    manifest = {
        "schema": "laya_v1_finalized_funding_ledger",
        "version": 1,
        "symbol": "BTCUSDT",
        "authority": "settled rows from SHA-256 verified captured Binance fundingRate API responses",
        "missing_data_policy": "missing, malformed, or conflicting settlements are not inferred or backfilled",
        "source_archives_scanned": files,
        "counts": dict(sorted(totals.items())),
        "record_type_counts": dict(sorted(record_types.items())),
        "api_error_classes": dict(sorted(error_classes.items())),
        "api_error_categories": dict(sorted(error_categories.items())),
        "api_error_http_statuses": dict(sorted(http_statuses.items())),
        "legacy_api_error_message_variants": len(legacy_error_messages),
        "legacy_api_error_messages_top20": dict(legacy_error_messages.most_common(20)),
        "rejected_api_page_reasons": dict(sorted(page_rejections.items())),
        "coverage": {
            "first_settlement_ms": settlements[0]["funding_time_ms"] if settlements else None,
            "last_settlement_ms": settlements[-1]["funding_time_ms"] if settlements else None,
            "observed_spacing_counts_ms": dict(sorted(Counter(spacings).items())),
            "largest_observed_spacing_ms": max(spacings, default=None),
        },
    }
    return settlements, manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", required=True, metavar="ALIAS=PATH")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    roots: list[tuple[str, Path]] = []
    for value in args.root:
        alias, separator, path = value.partition("=")
        if not separator or not alias or not path:
            parser.error("--root must use ALIAS=PATH")
        root = Path(path)
        if not root.is_dir():
            parser.error(f"archive root is not a directory: {root}")
        roots.append((alias, root))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settlements, manifest = extract(roots)
    ledger_path = args.output_dir / "finalized_funding.jsonl"
    manifest_path = args.output_dir / "finalized_funding_manifest.json"
    with ledger_path.open("w", encoding="utf-8") as output:
        for row in settlements:
            output.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    manifest["ledger_path"] = str(ledger_path)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    print(json.dumps({"event":"laya_v1_finalized_funding_extract_complete",
                      "manifest":str(manifest_path),**manifest["counts"]},
                     ensure_ascii=False,sort_keys=True),flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
