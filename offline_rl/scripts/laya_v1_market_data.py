#!/usr/bin/env python3
"""Incrementally ingest Laya V1 1m kline captures into a SQLite cache.

The cache is intended to live in Kaggle /kaggle/working. Only new or changed
archives are decompressed on later runs; derived gaps/features are rebuilt from
the compact canonical bar table. Raw captures and the cache stay in Kaggle.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import zstandard as zstd


STREAMS = {"usdm-klines-1m": "usdm", "spot-klines-1m": "spot"}
BAR_FIELDS = ("open", "high", "low", "close", "base_volume", "quote_volume",
              "trade_count", "taker_buy_base", "taker_buy_quote")


@dataclass(frozen=True)
class Bar:
    market: str
    open_ms: int
    open: float
    high: float
    low: float
    close: float
    base_volume: float
    quote_volume: float
    trade_count: int
    taker_buy_base: float
    taker_buy_quote: float
    source_count: int = 1
    duplicate_count: int = 0

    @property
    def close_ms(self) -> int:
        return self.open_ms + 60_000


def _emit(event: str, **fields: object) -> None:
    print(json.dumps({"event": event, **fields}, ensure_ascii=False, sort_keys=True), flush=True)


def parse_kline_row(row: dict, market: str) -> tuple[Bar | None, str | None]:
    """Return only closed 1m bars; control events and non-kline frames are ignored."""
    if row.get("record_type") != "market_frame":
        return None, None
    if row.get("accepted_for_sequence") is False or row.get("accepted_for_book") is False:
        return None, None
    raw_frame = row.get("raw_frame")
    if not isinstance(raw_frame, str):
        return None, "missing_raw_frame"
    try:
        frame = json.loads(raw_frame)
    except (TypeError, ValueError):
        return None, "invalid_raw_frame_json"
    if frame.get("e") != "kline":
        return None, None
    k = frame.get("k")
    if not isinstance(k, dict) or k.get("i") != "1m" or k.get("x") is not True:
        return None, None
    try:
        ts = int(k["t"])
        values = [float(k[key]) for key in ("o", "h", "l", "c", "v", "q", "V", "Q")]
        trades = int(k["n"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None, "invalid_kline_fields"
    o, h, low, c, volume, quote, taker_base, taker_quote = values
    if (ts < 0 or trades < 0 or not all(math.isfinite(x) for x in values)
            or min(o, h, low, c) <= 0 or min(volume, quote, taker_base, taker_quote) < 0
            or h < max(o, c, low) or low > min(o, c)):
        return None, "invalid_ohlcv_values"
    return Bar(market, ts, o, h, low, c, volume, quote, trades, taker_base, taker_quote), None


def open_store(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS archive_state (
      archive_key TEXT PRIMARY KEY, source_alias TEXT NOT NULL, relative_path TEXT NOT NULL,
      size_bytes INTEGER NOT NULL, mtime_ns INTEGER NOT NULL, status TEXT NOT NULL,
      record_count INTEGER NOT NULL, finalized_bar_rows INTEGER NOT NULL,
      parse_errors INTEGER NOT NULL, event_counts_json TEXT NOT NULL,
      processed_at_utc TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS archive_bars (
      archive_key TEXT NOT NULL, market TEXT NOT NULL, open_ms INTEGER NOT NULL,
      open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL,
      base_volume REAL NOT NULL, quote_volume REAL NOT NULL, trade_count INTEGER NOT NULL,
      taker_buy_base REAL NOT NULL, taker_buy_quote REAL NOT NULL,
      local_conflict INTEGER NOT NULL DEFAULT 0,
      PRIMARY KEY (archive_key, market, open_ms)
    );
    CREATE INDEX IF NOT EXISTS archive_bars_time_idx ON archive_bars(market, open_ms);
    CREATE TABLE IF NOT EXISTS canonical_bars (
      market TEXT NOT NULL, open_ms INTEGER NOT NULL,
      open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL,
      base_volume REAL NOT NULL, quote_volume REAL NOT NULL, trade_count INTEGER NOT NULL,
      taker_buy_base REAL NOT NULL, taker_buy_quote REAL NOT NULL,
      source_count INTEGER NOT NULL, duplicate_count INTEGER NOT NULL,
      conflict INTEGER NOT NULL,
      PRIMARY KEY (market, open_ms)
    );
    CREATE TABLE IF NOT EXISTS pipeline_meta (
      key TEXT PRIMARY KEY, value TEXT NOT NULL
    );
    """)
    db.commit()
    return db


def _archive_bars(path: Path, market: str) -> tuple[dict[int, Bar], set[int], Counter, int, int]:
    values: dict[int, Bar] = {}
    local_conflicts: set[int] = set()
    events: Counter = Counter()
    records = 0
    parse_errors = 0
    with path.open("rb") as compressed:
        decoder = zstd.ZstdDecompressor().stream_reader(compressed)
        with io.BufferedReader(decoder) as reader:
            for raw in reader:
                if not raw.strip():
                    continue
                records += 1
                try:
                    row = json.loads(raw)
                except (TypeError, ValueError):
                    parse_errors += 1
                    events["invalid_json"] += 1
                    continue
                record_type = str(row.get("record_type", "<missing>"))
                events[f"record_type:{record_type}"] += 1
                if record_type == "session_disconnected":
                    events[f"disconnect:{row.get('reason', '<missing>')}"] += 1
                bar, error = parse_kline_row(row, market)
                if error:
                    parse_errors += 1
                    events[f"parse_error:{error}"] += 1
                if bar is None:
                    continue
                events["finalized_1m_bars"] += 1
                previous = values.get(bar.open_ms)
                if previous is None:
                    values[bar.open_ms] = bar
                elif previous != bar:
                    local_conflicts.add(bar.open_ms)
                    events["conflicting_rows_within_archive"] += 1
                else:
                    events["duplicate_rows_within_archive"] += 1
    return values, local_conflicts, events, records, parse_errors


def _refresh_canonical(db: sqlite3.Connection, touched: set[tuple[str, int]]) -> None:
    for market, ts in touched:
        rows = db.execute(
            "SELECT open,high,low,close,base_volume,quote_volume,trade_count,"
            "taker_buy_base,taker_buy_quote,local_conflict FROM archive_bars "
            "WHERE market=? AND open_ms=?", (market, ts)
        ).fetchall()
        if not rows:
            db.execute("DELETE FROM canonical_bars WHERE market=? AND open_ms=?", (market, ts))
            continue
        distinct = {tuple(row[:9]) for row in rows}
        conflict = len(distinct) > 1 or any(bool(row[9]) for row in rows)
        first = rows[0][:9]
        db.execute("""
          INSERT INTO canonical_bars VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
          ON CONFLICT(market,open_ms) DO UPDATE SET
            open=excluded.open,high=excluded.high,low=excluded.low,close=excluded.close,
            base_volume=excluded.base_volume,quote_volume=excluded.quote_volume,
            trade_count=excluded.trade_count,taker_buy_base=excluded.taker_buy_base,
            taker_buy_quote=excluded.taker_buy_quote,source_count=excluded.source_count,
            duplicate_count=excluded.duplicate_count,conflict=excluded.conflict
        """, (market, ts, *first, len(rows), max(0, len(rows)-1), int(conflict)))


def ingest_archive(db: sqlite3.Connection, alias: str, root: Path, path: Path,
                   market: str, force: bool = False) -> dict:
    rel = path.relative_to(root).as_posix()
    archive_key = f"{alias}/{rel}"
    stat = path.stat()
    previous = db.execute(
        "SELECT size_bytes,mtime_ns,status FROM archive_state WHERE archive_key=?",
        (archive_key,)
    ).fetchone()
    if (not force and previous == (stat.st_size, stat.st_mtime_ns, "ok")):
        return {"status": "cached", "bars": 0, "parse_errors": 0}

    try:
        file_bars, local_conflicts, events, records, errors = _archive_bars(path, market)
    except (OSError, zstd.ZstdError, EOFError) as exc:
        # Preserve the previous good rows. Retry this archive next run.
        return {"status": "read_error", "error": str(exc), "bars": 0, "parse_errors": 1}

    old_times = {(row[0], row[1]) for row in db.execute(
        "SELECT market,open_ms FROM archive_bars WHERE archive_key=?", (archive_key,)
    )}
    touched = set(old_times)
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with db:
        db.execute("DELETE FROM archive_bars WHERE archive_key=?", (archive_key,))
        db.executemany("""
          INSERT INTO archive_bars VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, [
            (archive_key, market, ts, bar.open, bar.high, bar.low, bar.close,
             bar.base_volume, bar.quote_volume, bar.trade_count, bar.taker_buy_base,
             bar.taker_buy_quote, int(ts in local_conflicts))
            for ts, bar in file_bars.items()
        ])
        for ts in file_bars:
            touched.add((market, ts))
        db.execute("DELETE FROM archive_state WHERE archive_key=?", (archive_key,))
        db.execute("""
          INSERT INTO archive_state VALUES (?,?,?,?,?,?,?,?,?,?,?)
        """, (archive_key, alias, rel, stat.st_size, stat.st_mtime_ns,
              "ok" if errors == 0 else "partial", records, len(file_bars), errors,
              json.dumps(events, sort_keys=True), now))
        _refresh_canonical(db, touched)
    return {"status": "processed" if errors == 0 else "partial",
            "bars": len(file_bars), "parse_errors": errors,
            "record_events": dict(events)}


def ingest_roots(db: sqlite3.Connection, roots: Iterable[tuple[str, Path]],
                 force: bool = False) -> dict:
    summary = {"archives_discovered": 0, "archives_processed": 0,
               "archives_cached": 0, "archives_partial": 0, "archives_read_error": 0,
               "bar_rows_from_new_archives": 0, "parse_errors": 0,
               "by_market": defaultdict(Counter)}
    for alias, root in roots:
        root = root.resolve()
        for path in sorted(root.rglob("*.jsonl.zst")):
            stream = next((name for name in STREAMS if name in path.parts), None)
            if stream is None:
                continue
            market = STREAMS[stream]
            summary["archives_discovered"] += 1
            result = ingest_archive(db, alias, root, path, market, force=force)
            status = result["status"]
            summary["by_market"][market][f"archives_{status}"] += 1
            if status in ("processed", "partial"):
                summary["archives_processed"] += 1
                summary["bar_rows_from_new_archives"] += int(result.get("bars", 0))
                summary["parse_errors"] += int(result.get("parse_errors", 0))
            if status == "partial":
                summary["archives_partial"] += 1
            if status == "read_error":
                summary["archives_read_error"] += 1
                summary["by_market"][market]["read_errors"] += 1
            if summary["archives_discovered"] % 100 == 0:
                _emit("market_archive_ingest_progress", discovered=summary["archives_discovered"],
                      processed=summary["archives_processed"], cached=summary["archives_cached"])
    summary["archives_cached"] = sum(v for market in summary["by_market"].values()
                                     for key, v in market.items() if key == "archives_cached")
    summary["by_market"] = {k: dict(v) for k, v in summary["by_market"].items()}
    for market in STREAMS.values():
        count, conflicts, duplicates = db.execute(
            "SELECT COUNT(*),SUM(conflict),SUM(duplicate_count) FROM canonical_bars WHERE market=?",
            (market,)
        ).fetchone()
        summary.setdefault("canonical", {})[market] = {
            "valid_unique_timestamps": int(count or 0),
            "conflicting_timestamps_masked": int(conflicts or 0),
            "duplicate_captures_collapsed": int(duplicates or 0),
            "record_events": event_totals(db, market),
        }
    with db:
        db.execute("INSERT OR REPLACE INTO pipeline_meta VALUES (?,?)",
                   ("last_ingest_utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    return summary


def event_totals(db: sqlite3.Connection, market: str) -> dict[str, int]:
    stream = "usdm-klines-1m" if market == "usdm" else "spot-klines-1m"
    totals: Counter = Counter()
    for (raw,) in db.execute(
        "SELECT event_counts_json FROM archive_state WHERE relative_path LIKE ?",
        (f"%{stream}%",),
    ):
        try:
            totals.update({key: int(value) for key, value in json.loads(raw).items()})
        except (TypeError, ValueError):
            continue
    return dict(sorted(totals.items()))


def parse_root(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("root must be NAME=PATH")
    name, path = value.split("=", 1)
    p = Path(path)
    if not name or not p.is_dir():
        raise argparse.ArgumentTypeError(f"invalid data root: {value}")
    return name, p


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", type=parse_root, required=True,
                        help="Kaggle input root as a stable alias and path, e.g. base=/kaggle/input/...")
    parser.add_argument("--state-db", type=Path, required=True)
    parser.add_argument("--force", action="store_true", help="re-read all archives")
    args = parser.parse_args(argv)
    db = open_store(args.state_db)
    try:
        report = ingest_roots(db, args.root, force=args.force)
    finally:
        db.close()
    _emit("laya_v1_incremental_ingest_complete", state_db=str(args.state_db), **report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
