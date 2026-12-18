import hashlib
import json
from pathlib import Path

import zstandard as zstd

from laya_v1_funding import extract


def funding_page(row: dict) -> dict:
    raw = json.dumps([row], separators=(",", ":"))
    return {
        "record_type": "funding_api_page",
        "http_status": 200,
        "raw_response": raw,
        "raw_response_sha256": hashlib.sha256(raw.encode()).hexdigest(),
        "record_count": 1,
        "funding_rows": [row],
        "received_at_unix_ns": 123,
    }


def write_archive(root: Path, name: str, records: list[dict]) -> None:
    path = root / "usdm-finalized-funding" / "BTCUSDT" / f"{name}.jsonl.zst"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(record, separators=(",", ":")) + "\n" for record in records)
    path.write_bytes(zstd.ZstdCompressor().compress(payload.encode()))
    Path(str(path) + ".meta.json").write_text(json.dumps({
        "schema": "td_market_data_archive_metadata_v1", "closed": True,
    }))


def test_extract_accepts_only_verified_rows_and_collapses_exact_duplicates(tmp_path: Path) -> None:
    root = tmp_path / "relay"
    row = {"symbol": "BTCUSDT", "fundingTime": 1_700_000_000_000,
           "fundingRate": "0.0001", "markPrice": "50000.0"}
    page = funding_page(row)
    bad_page = {**funding_page({**row, "fundingRate": "0.0002"}),
                "raw_response_sha256": "0" * 64}
    write_archive(root, "a", [page])
    write_archive(root, "b", [page, bad_page])

    rows, manifest = extract([("base", root)])

    assert len(rows) == 1
    assert rows[0]["funding_time_ms"] == row["fundingTime"]
    assert rows[0]["funding_rate"] == 0.0001
    assert manifest["counts"]["exact_duplicate_settlements"] == 1
    assert manifest["counts"]["rejected_api_pages"] == 1


def test_conflicting_settlement_is_masked_and_missing_mark_is_reported(tmp_path: Path) -> None:
    root = tmp_path / "relay"
    timestamp = 1_700_000_000_000
    first = {"symbol": "BTCUSDT", "fundingTime": timestamp,
             "fundingRate": "0.0001", "markPrice": "50000.0"}
    conflict = {**first, "fundingRate": "0.0002"}
    without_mark = {"symbol": "BTCUSDT", "fundingTime": timestamp + 8 * 60 * 60 * 1000,
                    "fundingRate": "-0.0001", "markPrice": ""}
    write_archive(root, "a", [funding_page(first), funding_page(without_mark)])
    write_archive(root, "b", [funding_page(conflict)])

    rows, manifest = extract([("increment", root)])

    assert [row["funding_time_ms"] for row in rows] == [without_mark["fundingTime"]]
    assert rows[0]["mark_price"] is None
    assert manifest["counts"]["conflicting_settlement_rows"] == 1
    assert manifest["counts"]["settlement_conflict_timestamps_masked"] == 1
    assert manifest["counts"]["settlements_missing_mark_price"] == 1


def test_legacy_http_error_text_is_classified_without_assuming_all_errors_match(tmp_path: Path) -> None:
    root = tmp_path / "relay"
    write_archive(root, "a", [{
        "record_type": "funding_api_error",
        "error": "HTTPError: HTTP Error 451: ",
    }])

    rows, manifest = extract([("base", root)])

    assert rows == []
    assert manifest["api_error_http_statuses"] == {"451": 1}
    assert manifest["api_error_categories"] == {"legacy_http_response": 1}
