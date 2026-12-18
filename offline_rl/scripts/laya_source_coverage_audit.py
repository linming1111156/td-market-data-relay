#!/usr/bin/env python3
"""Read-only coverage audit of mounted Relay market captures."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import zstandard as zstd


STREAMS = {
    "spot-depth", "spot-trades", "spot-klines-1m", "usdm-depth",
    "usdm-funding-mark", "usdm-finalized-funding", "usdm-aggtrades", "usdm-klines-1m",
}
MINUTE = 60_000


def iso(ms: int | None) -> str | None:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat() if ms is not None else None


def sidecar(path: Path) -> dict:
    for candidate in (Path(str(path) + ".meta.json"), Path(str(path) + ".recovery.json")):
        try:
            value = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                return value
        except (OSError, ValueError):
            pass
    return {}


def number(value: Any) -> float | None:
    try:
        result = float(value)
        return result if 0 < result < float("inf") else None
    except (TypeError, ValueError, OverflowError):
        return None


def scan_archive(task: tuple[str, str, str]) -> dict:
    alias, filename, stream = task
    path = Path(filename)
    meta = sidecar(path)
    counts, types, reasons, daily = Counter(), Counter(), Counter(), Counter()
    minutes: set[int] = set()
    first = last = previous_time = first_id = last_id = None
    digest = hashlib.sha256()
    error = None
    try:
        with path.open("rb") as source:
            with io.BufferedReader(zstd.ZstdDecompressor().stream_reader(source)) as reader:
                for line in reader:
                    digest.update(line)
                    counts["lines"] += 1
                    try:
                        row = json.loads(line)
                    except (ValueError, TypeError):
                        counts["invalid_json"] += 1
                        continue
                    if not isinstance(row, dict):
                        counts["invalid_json"] += 1
                        continue
                    kind = str(row.get("record_type", "<missing>"))
                    types[kind] += 1
                    if kind in ("gap_detected", "session_disconnected"):
                        reasons[kind + ":" + str(row.get("reason", "<missing>"))] += 1
                    if kind == "funding_api_error":
                        counts["funding_api_errors"] += 1
                    if kind == "funding_api_page":
                        rows = row.get("funding_rows")
                        raw = row.get("raw_response")
                        verified = (row.get("http_status") == 200 and isinstance(rows, list)
                                    and isinstance(raw, str)
                                    and hashlib.sha256(raw.encode()).hexdigest()
                                    == row.get("raw_response_sha256"))
                        if verified:
                            try:
                                verified = json.loads(raw) == rows and row.get("record_count") == len(rows)
                            except ValueError:
                                verified = False
                        if not verified:
                            counts["unverified_funding_pages"] += 1
                            continue
                        counts["verified_funding_pages"] += 1
                        for item in rows:
                            if not isinstance(item, dict) or item.get("symbol") != "BTCUSDT":
                                continue
                            stamp = item.get("fundingTime")
                            if not isinstance(stamp, int):
                                continue
                            counts["funding_settlements"] += 1
                            if number(item.get("markPrice")) is None:
                                counts["funding_missing_mark"] += 1
                            first = stamp if first is None else min(first, stamp)
                            last = stamp if last is None else max(last, stamp)
                            daily[str(stamp // 86_400_000)] += 1
                        continue
                    if kind != "market_frame":
                        continue
                    counts["market_frames"] += 1
                    if row.get("accepted_for_sequence") is False or row.get("accepted_for_book") is False:
                        counts["rejected_frames"] += 1
                        continue
                    stamp = row.get("event_time_ms")
                    trade_id = row.get("trade_id")
                    if stream.endswith("klines-1m"):
                        closed = row.get("kline_closed")
                        opened = row.get("kline_open_time_ms")
                        if closed is None or opened is None:
                            try:
                                kline = json.loads(row.get("raw_frame", "{}")).get("k", {})
                                closed, opened = kline.get("x"), kline.get("t")
                            except (ValueError, TypeError, AttributeError):
                                pass
                        if closed is not True or not isinstance(opened, int):
                            counts["provisional_or_invalid_klines"] += 1
                            continue
                        minutes.add(opened)
                        stamp = opened
                        counts["closed_klines"] += 1
                    elif stream == "usdm-funding-mark":
                        mark = number(row.get("mark_price"))
                        if mark is None:
                            try:
                                frame = json.loads(row.get("raw_frame", "{}"))
                                mark = number(frame.get("p"))
                                stamp = stamp if isinstance(stamp, int) else frame.get("E")
                            except (ValueError, TypeError, AttributeError):
                                pass
                        if mark is None:
                            counts["invalid_mark_frames"] += 1
                            continue
                        counts["valid_mark_frames"] += 1
                    elif stream in ("spot-trades", "usdm-aggtrades"):
                        if isinstance(trade_id, int):
                            if last_id is not None and trade_id != last_id + 1:
                                counts["within_archive_id_discontinuities"] += 1
                            first_id = trade_id if first_id is None else first_id
                            last_id = trade_id
                        else:
                            counts["trade_id_missing"] += 1
                    if not isinstance(stamp, int):
                        received = row.get("received_at_unix_ns")
                        stamp = received // 1_000_000 if isinstance(received, int) else None
                    if stamp is None:
                        counts["frames_without_time"] += 1
                        continue
                    counts["usable_timed_frames"] += 1
                    first = stamp if first is None else min(first, stamp)
                    last = stamp if last is None else max(last, stamp)
                    daily[str(stamp // 86_400_000)] += 1
                    if stream == "usdm-funding-mark" and previous_time is not None and stamp - previous_time > 5000:
                        counts["mark_interframe_gaps_over_5s"] += 1
                    previous_time = stamp
    except (OSError, EOFError, zstd.ZstdError) as exc:
        error = type(exc).__name__
    expected_sha = meta.get("raw_sha256")
    if isinstance(expected_sha, str):
        counts["raw_checksum_checked"] += 1
        if digest.hexdigest() != expected_sha:
            counts["raw_checksum_mismatch"] += 1
    start, stop = meta.get("capture_started_at_ns"), meta.get("capture_stopped_at_ns")
    return {"stream": stream, "alias": alias, "capture_id": meta.get("capture_id"),
            "sidecar_present": bool(meta), "closed": meta.get("closed"),
            "capture_start_ms": start // 1_000_000 if isinstance(start, int) else None,
            "capture_stop_ms": stop // 1_000_000 if isinstance(stop, int) else None,
            "sidecar_gap_count": meta.get("gap_count"), "sidecar_disconnect_count": meta.get("disconnect_count"),
            "counts": dict(counts), "types": dict(types), "reasons": dict(reasons),
            "daily": dict(daily), "minutes": sorted(minutes), "first_ms": first, "last_ms": last,
            "first_id": first_id, "last_id": last_id, "read_error": error}


def interval_gaps(intervals: list[tuple[int, int]]) -> dict:
    merged: list[list[int]] = []
    for start, stop in sorted(intervals):
        if stop < start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], stop)
        else:
            merged.append([start, stop])
    gaps = [(a[1], b[0]) for a, b in zip(merged, merged[1:]) if b[0] > a[1]]
    return {"covered_intervals": len(merged), "gap_count": len(gaps),
            "gaps_over_30m": sum(b-a > 1_800_000 for a,b in gaps),
            "gaps_over_2h": sum(b-a > 7_200_000 for a,b in gaps),
            "largest_gap_minutes": round(max((b-a for a,b in gaps), default=0) / MINUTE, 2),
            "covered_hours": round(sum(b-a for a,b in merged) / 3_600_000, 2)}


def audit(roots: list[tuple[str, Path]], workers: int) -> dict:
    tasks = []
    for alias, root in roots:
        for path in sorted(root.rglob("*.jsonl.zst")):
            stream = next((part for part in path.parts if part in STREAMS), None)
            if stream:
                tasks.append((alias, str(path), stream))
    grouped: dict[str, list[dict]] = defaultdict(list)
    if workers == 1:
        for result in map(scan_archive, tasks):
            grouped[result["stream"]].append(result)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(scan_archive, tasks, chunksize=4):
                grouped[result["stream"]].append(result)
    streams = {}
    for stream, rows in sorted(grouped.items()):
        counts, types, reasons, daily = Counter(), Counter(), Counter(), Counter()
        minutes: set[int] = set()
        intervals = []
        for row in rows:
            counts.update(row["counts"]); types.update(row["types"])
            reasons.update(row["reasons"]); daily.update(row["daily"])
            minutes.update(row["minutes"])
            counts["missing_sidecars"] += int(not row["sidecar_present"])
            counts["not_closed"] += int(row["closed"] is not True)
            counts["read_errors"] += int(row["read_error"] is not None)
            counts["sidecar_gaps"] += int(row["sidecar_gap_count"] or 0)
            counts["sidecar_disconnects"] += int(row["sidecar_disconnect_count"] or 0)
            if (row["first_ms"] is not None and row["capture_start_ms"] is not None
                    and row["capture_stop_ms"] is not None):
                intervals.append((row["capture_start_ms"], row["capture_stop_ms"]))
        ordered = sorted(minutes)
        minute_gaps = [(a+MINUTE, b-MINUTE, (b-a)//MINUTE-1)
                       for a,b in zip(ordered, ordered[1:]) if b-a > MINUTE]
        starts = [r["first_ms"] for r in rows if r["first_ms"] is not None]
        ends = [r["last_ms"] for r in rows if r["last_ms"] is not None]
        streams[stream] = {
            "archives": len(rows), "counts": dict(sorted(counts.items())),
            "record_types": dict(sorted(types.items())), "gap_disconnect_reasons": dict(sorted(reasons.items())),
            "first_data_utc": iso(min(starts) if starts else None),
            "last_data_utc": iso(max(ends) if ends else None),
            "capture_spans_with_data": interval_gaps(intervals),
            "daily_data_counts": {datetime.fromtimestamp(int(day)*86400, timezone.utc).date().isoformat(): n
                                  for day,n in sorted(daily.items(), key=lambda x: int(x[0]))},
            "unique_closed_minutes": len(ordered) if stream.endswith("klines-1m") else None,
            "missing_internal_minutes": (sum(g[2] for g in minute_gaps)
                                         if stream.endswith("klines-1m") else None),
            "largest_minute_gaps": [{"start_utc":iso(a),"end_utc":iso(b),"minutes":n}
                                    for a,b,n in sorted(minute_gaps,key=lambda x:x[2],reverse=True)[:10]],
        }
    day_number = lambda day: (date.fromisoformat(day) - date(1970, 1, 1)).days
    data_days = [day_number(day) for stats in streams.values() for day in stats["daily_data_counts"]]
    if data_days:
        for stats in streams.values():
            present = {day_number(day) for day in stats["daily_data_counts"]}
            absent = [day for day in range(min(data_days), max(data_days)+1) if day not in present]
            runs: list[list[int]] = []
            for day in absent:
                if runs and day == runs[-1][1]+1:
                    runs[-1][1] = day
                else:
                    runs.append([day, day])
            stats["days_with_observed_data"] = len(present)
            stats["days_without_observed_data_in_snapshot_span"] = len(absent)
            stats["longest_no_observed_day_run"] = max((b-a+1 for a,b in runs), default=0)
            stats["no_observed_day_ranges"] = [
                {"start":datetime.fromtimestamp(a*86400,timezone.utc).date().isoformat(),
                 "end":datetime.fromtimestamp(b*86400,timezone.utc).date().isoformat(),
                 "days":b-a+1} for a,b in runs]
    losses = Counter()
    loss_duration = Counter()
    for alias, root in roots:
        for path in root.rglob(".relay-losses.jsonl"):
            with path.open(encoding="utf-8") as source:
                for line in source:
                    try:
                        row = json.loads(line)
                        stream = row.get("stream", "<unknown>")
                        losses[stream] += 1
                        start, stop = row.get("capture_started_at_ns"), row.get("capture_stopped_at_ns")
                        if isinstance(start, int) and isinstance(stop, int) and stop >= start:
                            loss_duration[stream] += stop-start
                    except (ValueError, AttributeError):
                        losses["<invalid>"] += 1
    return {"schema":"laya_source_coverage_audit_v1", "archive_count":len(tasks), "streams":streams,
            "recorded_loss_counts":dict(losses),
            "recorded_loss_capture_hours":{k:round(v/3_600_000_000_000,2) for k,v in loss_duration.items()},
            "limitations":["capture spans with data are an upper bound on continuous coverage",
                           "trade and depth streams are event driven; silence alone is not a missing event",
                           "loss durations are summed capture durations and may overlap"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", required=True, metavar="ALIAS=PATH")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    roots = []
    for value in args.root:
        alias, sep, path = value.partition("=")
        if not sep or not Path(path).is_dir():
            parser.error("--root requires an existing ALIAS=PATH")
        roots.append((alias, Path(path)))
    report = audit(roots, max(1, args.workers))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    for name, stats in report["streams"].items():
        compact = {k:v for k,v in stats.items() if k not in ("daily_data_counts", "largest_minute_gaps")}
        print(json.dumps({"event":"source_stream_audit","stream":name,**compact},sort_keys=True),flush=True)
    print(json.dumps({"event":"source_coverage_audit_complete","report":str(args.output),
                      "archive_count":report["archive_count"],
                      "recorded_loss_counts":report["recorded_loss_counts"],
                      "recorded_loss_capture_hours":report["recorded_loss_capture_hours"]},sort_keys=True),flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
