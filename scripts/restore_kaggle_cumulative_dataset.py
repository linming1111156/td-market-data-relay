#!/usr/bin/env python3
"""Restore a full Kaggle capture snapshot from its historical incremental versions."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from extract_kaggle_zip_sparse import extract


DATASET_REF = "minglinl99/td-market-vps-captures-increment-20261120"
BASE_VERSION = 79
INCREMENT_VERSIONS = (80, 81, 82)
UPLOAD_PART_BYTES = 512 * 1024 * 1024


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_cli(args: list[str]) -> str:
    result = subprocess.run(["kaggle", *args], check=True, text=True)
    return result.stdout or ""


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def relative_path(value: str) -> Path:
    relative = PurePosixPath(value)
    if relative.is_absolute() or any(part in ("", ".", "..") for part in relative.parts):
        raise ValueError(f"unsafe dataset path: {value!r}")
    return Path(*relative.parts)


def configure_token() -> None:
    source = Path("/run/kaggle/access_token")
    if not source.is_file() or source.stat().st_size == 0:
        raise RuntimeError("Kaggle access_token is unavailable")
    config_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", "/tmp/kaggle-uploader/.kaggle"))
    config_dir.mkdir(parents=True, exist_ok=True)
    target = config_dir / "access_token"
    temporary = config_dir / "access_token.tmp"
    shutil.copyfile(source, temporary)
    os.chmod(temporary, 0o600)
    os.replace(temporary, target)


def status(dataset: str) -> dict[str, Any]:
    raw = subprocess.run(
        ["kaggle", "datasets", "status", dataset, "--format", "json"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return json.loads(raw)


def download_version(dataset: str, version: int, download_root: Path) -> Path:
    version_root = download_root / f"version-{version}"
    version_root.mkdir(parents=True, exist_ok=True)
    archives = list(version_root.glob("*.zip"))
    for archive in archives[:]:
        try:
            with zipfile.ZipFile(archive) as opened:
                opened.infolist()
        except (OSError, zipfile.BadZipFile):
            archive.unlink(missing_ok=True)
            archives.remove(archive)
    if not archives:
        free_bytes = shutil.disk_usage(download_root).free
        if free_bytes < 5 * 1024**3:
            raise OSError(f"only {free_bytes} bytes remain; refusing another dataset download")
        run_cli(["datasets", "download", "-p", str(version_root), f"{dataset}/{version}"])
        archives = list(version_root.glob("*.zip"))
    if len(archives) != 1:
        raise RuntimeError(f"expected one downloaded ZIP for version {version}, found {len(archives)}")
    return archives[0]


def extract_version(dataset: str, version: int, download_root: Path,
                    destination: Path) -> tuple[int, int]:
    zip_path = download_version(dataset, version, download_root)
    print(f"extracting version={version} zip_bytes={zip_path.stat().st_size}", flush=True)
    result = extract(zip_path, destination, min_free_bytes=4 * 1024**3)
    zip_path.unlink()
    return result


def validate_capture(archive: Path, sidecar: Path, expected_hash: str | None = None,
                     expected_size: int | None = None) -> dict[str, Any]:
    metadata = json.loads(sidecar.read_text())
    actual_size = archive.stat().st_size
    actual_hash = digest(archive)
    if (metadata.get("schema") != "td_market_data_archive_metadata_v1"
            or metadata.get("compressed_sha256") != actual_hash
            or metadata.get("compressed_size_bytes") != actual_size
            or (expected_hash is not None and expected_hash != actual_hash)
            or (expected_size is not None and expected_size != actual_size)):
        raise ValueError(f"capture archive or sidecar check failed: {archive}")
    return {
        "capture_id": metadata.get("capture_id"),
        "compressed_sha256": actual_hash,
        "path": archive.relative_to(archive.parents[2]).as_posix(),
        "raw_sha256": metadata.get("raw_sha256"),
        "record_validity": "valid",
        "size_bytes": actual_size,
        "validity_reasons": [],
    }


def merge_increment(dataset_root: Path, incoming_root: Path, version: int) -> list[dict[str, Any]]:
    manifest_path = incoming_root / "relay-upload-manifest.json"
    batch_manifest = json.loads(manifest_path.read_text())
    if batch_manifest.get("schema") != "td_market_data_relay_upload_batch_v1":
        raise ValueError(f"unsupported upload manifest for version {version}")
    additions: list[dict[str, Any]] = []
    for item in batch_manifest.get("archives", []):
        upload_archive = incoming_root / relative_path(item["archive_path_in_dataset"])
        upload_sidecar = incoming_root / relative_path(item["sidecar_path_in_dataset"])
        source_relative = relative_path(item["source_archive_path"])
        target_archive = dataset_root / source_relative
        target_sidecar = target_archive.with_name(target_archive.name + ".meta.json")
        if not upload_archive.is_file() or not upload_sidecar.is_file():
            raise ValueError(f"archive or sidecar missing from version {version}: {item['archive_path_in_dataset']}")
        target_archive.parent.mkdir(parents=True, exist_ok=True)
        if target_archive.exists():
            if digest(target_archive) != item["compressed_sha256"]:
                raise ValueError(f"conflicting archive while merging version {version}: {target_archive}")
        else:
            os.link(upload_archive, target_archive)
        if target_sidecar.exists():
            if target_sidecar.read_bytes() != upload_sidecar.read_bytes():
                raise ValueError(f"conflicting sidecar while merging version {version}: {target_sidecar}")
        else:
            os.link(upload_sidecar, target_sidecar)
        additions.append(validate_capture(
            target_archive,
            target_sidecar,
            str(item["compressed_sha256"]),
            int(item["compressed_size_bytes"]),
        ))
    archive_dir = dataset_root / "upload-batches"
    archive_dir.mkdir(exist_ok=True)
    shutil.copy2(manifest_path, archive_dir / f"relay-upload-manifest-v{version}.json")
    return additions


def build_cumulative_docs(dataset_root: Path, source_versions: list[int],
                          newly_added: list[dict[str, Any]]) -> list[dict[str, Any]]:
    captures: list[dict[str, Any]] = []
    for archive in sorted(dataset_root.rglob("*.zst")):
        if archive.is_symlink() or not archive.is_file():
            continue
        sidecar = archive.with_name(archive.name + ".meta.json")
        if not sidecar.is_file() or sidecar.is_symlink():
            raise ValueError(f"cumulative snapshot has an archive without sidecar: {archive}")
        captures.append(validate_capture(archive, sidecar))
    capture_ids = [item["capture_id"] for item in captures]
    if any(not isinstance(item, str) or not item for item in capture_ids):
        raise ValueError("cumulative snapshot contains an invalid capture id")
    if len(set(capture_ids)) != len(capture_ids):
        raise ValueError("cumulative snapshot contains duplicate capture ids")

    increment_path = dataset_root / "relay-increment-manifest.json"
    increment = json.loads(increment_path.read_text())
    increment["captures"] = captures
    increment["new_capture_ids"] = [item["capture_id"] for item in newly_added]
    increment["new_captures"] = newly_added
    increment.setdefault("counts", {})["archives_added_or_verified"] = len(captures)
    increment["counts"]["new_capture_ids"] = len(newly_added)
    increment["counts"]["cumulative_capture_count"] = len(captures)
    increment["counts"]["cumulative_compressed_bytes"] = sum(item["size_bytes"] for item in captures)
    increment["restored_increment_versions"] = source_versions[1:]
    increment_path.write_text(json.dumps(increment, ensure_ascii=False, sort_keys=True, indent=2) + "\n")

    cumulative = {
        "schema": "td_market_data_cumulative_snapshot_v1",
        "created_at_utc": now_utc(),
        "source_dataset": DATASET_REF,
        "source_versions": source_versions,
        "capture_count": len(captures),
        "compressed_bytes": sum(item["size_bytes"] for item in captures),
        "captures": captures,
        "index_and_quality_snapshot_note": (
            "relay-index-snapshot.json, relay-quality-events.json, and .relay-losses.jsonl "
            "were carried from base version 79 (published 2026-12-18); later archive batches "
            "are recorded in upload-batches and this cumulative manifest."
        ),
    }
    (dataset_root / "relay-cumulative-manifest.json").write_text(
        json.dumps(cumulative, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )
    combined_upload = {
        "schema": "td_market_data_relay_cumulative_upload_manifest_v1",
        "created_at_utc": now_utc(),
        "source_versions": source_versions,
        "archives": [
            {
                "archive_path_in_dataset": item["path"],
                "source_archive_path": item["path"],
                "sidecar_path_in_dataset": item["path"] + ".meta.json",
                "compressed_sha256": item["compressed_sha256"],
                "compressed_size_bytes": item["size_bytes"],
            }
            for item in captures
        ],
    }
    (dataset_root / "relay-upload-manifest.json").write_text(
        json.dumps(combined_upload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )
    (dataset_root / "relay-cumulative-parts.json").write_text(json.dumps({
        "schema": "td_market_data_cumulative_parts_v1",
        "format": "ZIP_STORED; paths inside each part are relative to this dataset",
        "maximum_uncompressed_part_bytes": UPLOAD_PART_BYTES,
        "part_files": "cumulative-part-NNNN.zip at dataset root",
    }, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    readme = """# TD VPS market captures

This Kaggle version is a cumulative, verified snapshot. It restores the full
base from dataset version 79 and appends every capture published in versions
80, 81, and 82. Capture archives are stored under `<stream>/<symbol>/` with a
`.meta.json` sidecar beside each `.jsonl.zst` file.

`relay-cumulative-manifest.json` lists every archive and checksum in this
snapshot. `relay-increment-manifest.json` retains the existing ingest schema
and includes the restored captures. The individual batch manifests are kept
under `upload-batches/`. `relay-index-snapshot.json`,
`relay-quality-events.json`, and `.relay-losses.jsonl` are the supporting
Relay index and quality snapshot from the base dataset version 79, published
on 2026-12-18.
The `cumulative-part-NNNN.zip` files contain the snapshot in bounded parts;
extract them to restore the paths listed in the manifests.
"""
    (dataset_root / "README.md").write_text(readme)
    metadata = {
        "id": DATASET_REF,
        "title": "TD VPS Captures Increment 2026-11-20",
        "subtitle": "Private BTCUSDT VPS archives, verified and cumulative",
        "description": (
            "Cumulative private BTCUSDT VPS capture snapshot with verified zstd archives, "
            "per-capture sidecars, a complete capture manifest, and explicit base index/quality "
            "snapshot dates. See README.md and relay-cumulative-manifest.json."
        ),
        "licenses": [{"name": "CC0-1.0"}],
    }
    (dataset_root / "dataset-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )
    return captures


def publish(dataset_root: Path, dataset: str, expected_current_version: int) -> int:
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    original_upload_files = api.upload_files

    def upload_files_with_parts(request, resources, folder, blob_type, upload_context,
                                quiet=False, dir_mode="skip", ignore_patterns=None):
        original_upload_files(request, resources, folder, blob_type, upload_context,
                              quiet, "skip", ignore_patterns)
        omitted = {
            "dataset-metadata.json", "README.md", "relay-increment-manifest.json",
            "relay-cumulative-manifest.json", "relay-upload-manifest.json",
            "relay-cumulative-parts.json", "relay-index-snapshot.json",
            "relay-quality-events.json", ".relay-losses.jsonl",
        }
        paths = [p for p in sorted(dataset_root.rglob("*"))
                 if p.is_file() and not p.is_symlink() and p.name not in omitted]
        groups: list[list[Path]] = []
        current: list[Path] = []
        current_size = 0
        for path in paths:
            size = path.stat().st_size
            if current and current_size + size > UPLOAD_PART_BYTES:
                groups.append(current)
                current, current_size = [], 0
            current.append(path)
            current_size += size
        if current:
            groups.append(current)
        temp_dir = Path(os.environ.get("TMPDIR", "/tmp"))
        temp_dir.mkdir(parents=True, exist_ok=True)
        for index, group in enumerate(groups, start=1):
            name = f"cumulative-part-{index:04d}.zip"
            archive_path = temp_dir / name
            with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED,
                                 allowZip64=True) as archive:
                for source in group:
                    archive.write(source, source.relative_to(dataset_root).as_posix())
            uploaded = api._upload_file(name, str(archive_path), blob_type,
                                        upload_context, quiet, resources)
            request.files.append(api._new_file(uploaded))
            archive_path.unlink()
            print(f"uploaded_part={name} files={len(group)}", flush=True)

    api.upload_files = upload_files_with_parts
    api.dataset_create_version(
        str(dataset_root),
        "Restore verified cumulative Relay capture snapshot from versions 79-82",
        quiet=True, convert_to_csv=False, dir_mode="skip",
    )
    final = status(dataset)
    version = int(final.get("current_version_number", -1))
    if final.get("status") != "ready" or version != expected_current_version + 1:
        raise RuntimeError(f"unexpected Kaggle status after publish: {final}")
    listing = subprocess.run(
        ["kaggle", "datasets", "files", f"{dataset}/{version}", "--page-size", "200", "--format", "json"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if listing.startswith("Next Page Token = "):
        listing = listing.partition("\n")[2]
    remote_names = {item.get("name") for item in json.loads(listing)}
    required_docs = {
        "README.md",
        "relay-increment-manifest.json",
        "relay-cumulative-manifest.json",
        "relay-upload-manifest.json",
        "relay-cumulative-parts.json",
        "relay-index-snapshot.json",
        "relay-quality-events.json",
    }
    missing_docs = sorted(required_docs - remote_names)
    if missing_docs:
        raise RuntimeError(f"published cumulative version is missing root documents: {missing_docs}")
    return version


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/var/lib/td-market-data"))
    parser.add_argument("--dataset", default=DATASET_REF)
    parser.add_argument("--base-version", type=int, default=BASE_VERSION)
    parser.add_argument("--increment-versions", type=int, nargs="+", default=list(INCREMENT_VERSIONS))
    parser.add_argument("--no-publish", action="store_true")
    args = parser.parse_args()

    configure_token()
    start = status(args.dataset)
    if int(start.get("current_version_number", -1)) != 82:
        raise RuntimeError(f"expected current dataset version 82 before restore, got {start}")

    data_root = args.data_root.resolve(strict=True)
    state_root = data_root / "state"
    work_root = state_root / "kaggle-cumulative-recovery"
    download_root = work_root / "downloads"
    incoming_root = work_root / "incoming"
    dataset_root = work_root / "snapshot"
    download_root.mkdir(parents=True, exist_ok=True)
    incoming_root.mkdir(parents=True, exist_ok=True)
    dataset_root.mkdir(parents=True, exist_ok=True)
    Path(os.environ.get("TMPDIR", "/tmp")).mkdir(parents=True, exist_ok=True)

    versions = [args.base_version, *args.increment_versions]
    base_marker = work_root / ".restore-base-complete"
    if not base_marker.is_file():
        base_zip = state_root / "kaggle-cumulative-restore-download" / f"{args.dataset.split('/')[-1]}.zip"
        if not base_zip.is_file():
            base_zip = download_version(args.dataset, args.base_version, download_root)
        print(f"restoring_base version={args.base_version} zip_bytes={base_zip.stat().st_size}", flush=True)
        extract(base_zip, dataset_root, min_free_bytes=4 * 1024**3)
        base_zip.unlink()
        (dataset_root / "relay-increment-manifest.json").stat()
        base_marker.write_text(f"version={args.base_version}\n")

    newly_added: list[dict[str, Any]] = []
    for version in args.increment_versions:
        destination = incoming_root / f"version-{version}"
        if not (destination / ".merge-complete").is_file():
            extract_version(args.dataset, version, download_root, destination)
            added = merge_increment(dataset_root, destination, version)
            newly_added.extend(added)
            (destination / ".merge-complete").write_text(f"{len(added)}\n")
            shutil.rmtree(destination)
        print(f"merged_version={version}", flush=True)

    captures = build_cumulative_docs(dataset_root, versions, newly_added)
    print(
        f"validated_cumulative_snapshot captures={len(captures)} "
        f"bytes={sum(item['size_bytes'] for item in captures)} newly_added={len(newly_added)}",
        flush=True,
    )
    if args.no_publish:
        print(f"snapshot_ready={dataset_root}", flush=True)
        return 0
    new_version = publish(dataset_root, args.dataset, int(start["current_version_number"]))
    check = status(args.dataset)
    print(f"published_dataset={args.dataset} version={new_version} status={check['status']}", flush=True)
    marker = state_root / "kaggle-cumulative-restore.json"
    marker.write_text(json.dumps({
        "schema": "td_market_data_kaggle_cumulative_restore_v1",
        "dataset": args.dataset,
        "version": new_version,
        "capture_count": len(captures),
        "source_versions": versions,
        "published_at_utc": now_utc(),
    }, sort_keys=True, indent=2) + "\n")
    shutil.rmtree(work_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
