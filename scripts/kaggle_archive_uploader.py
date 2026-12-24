#!/usr/bin/env python3
"""Publish completed Relay archives to Kaggle and prune uploaded local files."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA = "td_market_data_kaggle_upload_state_v1"
KEEP_ARCHIVES = 3


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"schema": SCHEMA, "published": {}, "last_pruned": []}
    value = json.loads(path.read_text())
    if value.get("schema") != SCHEMA or not isinstance(value.get("published"), dict):
        raise ValueError(f"unsupported upload state file: {path}")
    return value


def save_state(path: Path, state: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(state, sort_keys=True, indent=2) + "\n")
    os.chmod(temporary, 0o600)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def list_completed(archive_root: Path) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for archive in archive_root.rglob("*.zst"):
        if archive.is_symlink() or not archive.is_file():
            continue
        sidecar = archive.with_name(archive.name + ".meta.json")
        if sidecar.is_symlink() or not sidecar.is_file():
            continue
        try:
            metadata = json.loads(sidecar.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        size = archive.stat().st_size
        digest = sha256(archive)
        if (metadata.get("schema") != "td_market_data_archive_metadata_v1"
                or metadata.get("compressed_sha256") != digest
                or metadata.get("compressed_size_bytes") != size):
            continue
        found.append({
            "path": archive.relative_to(archive_root).as_posix(),
            "sha256": digest,
            "size_bytes": size,
            "mtime_ns": archive.stat().st_mtime_ns,
            "sidecar_path": sidecar.relative_to(archive_root).as_posix(),
        })
    return sorted(found, key=lambda item: (item["mtime_ns"], item["path"]))


def kaggle_credentials_available() -> bool:
    return any((Path("/run/kaggle") / name).is_file()
               and (Path("/run/kaggle") / name).stat().st_size > 0
               for name in ("access_token", "kaggle.json"))


def configure_kaggle_credentials() -> None:
    source_dir = Path("/run/kaggle")
    config_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", "/tmp/kaggle/.kaggle"))
    config_dir.mkdir(parents=True, exist_ok=True)
    source = next((source_dir / name for name in ("access_token", "kaggle.json")
                   if (source_dir / name).is_file() and (source_dir / name).stat().st_size > 0), None)
    if source is None:
        raise RuntimeError("Kaggle credentials are not configured")
    name = "access_token" if source.name == "access_token" else "kaggle.json"
    target = config_dir / name
    temporary = config_dir / (name + ".tmp")
    shutil.copyfile(source, temporary)
    os.chmod(temporary, 0o600)
    os.replace(temporary, target)


def stage_batch(stage_root: Path, dataset: str, archive_root: Path,
                batch: list[dict[str, Any]]) -> None:
    stage_root.mkdir(parents=True, exist_ok=True)
    owner, slug = dataset.split("/", 1)
    (stage_root / "dataset-metadata.json").write_text(json.dumps({
        "id": f"{owner}/{slug}",
        "title": "TD VPS Live Incremental Captures 2026-12-23",
        "subtitle": "Private VPS market capture batches synced from Relay",
        "description": (
            "A separate dataset for BTCUSDT and ETHUSDT Relay captures collected from 2026-12-23 onward. "
            "Each Kaggle version is one incremental batch; earlier batches remain available "
            "in dataset version history. Historical cumulative data remains in the original dataset."
        ),
        "licenses": [{"name": "CC0-1.0"}],
    }, indent=2) + "\n")
    (stage_root / "README.md").write_text(
        "# TD VPS live incremental captures\n\n"
        "This dataset is separate from the historical cumulative dataset. Version 1 is the "
        "initial batch; each later version contains only newly archived Relay captures. "
        "Earlier batches remain available through Kaggle dataset version history.\n"
    )
    manifest: list[dict[str, Any]] = []
    for entry in batch:
        relative = Path(entry["path"])
        source_archive = archive_root / relative
        source_sidecar = archive_root / entry["sidecar_path"]
        flat_name = (relative.as_posix().replace("/", "__"))
        target_archive = stage_root / flat_name
        target_sidecar = stage_root / (flat_name + ".meta.json")
        os.link(source_archive, target_archive)
        os.link(source_sidecar, target_sidecar)
        manifest.append({
            "archive_path_in_dataset": flat_name,
            "source_archive_path": entry["path"],
            "sidecar_path_in_dataset": flat_name + ".meta.json",
            "compressed_sha256": entry["sha256"],
            "compressed_size_bytes": entry["size_bytes"],
        })
    (stage_root / "relay-upload-manifest.json").write_text(json.dumps({
        "schema": "td_market_data_relay_upload_batch_v1",
        "created_at_utc": utc_now(),
        "archives": manifest,
    }, sort_keys=True, indent=2) + "\n")


def upload_batch(stage_root: Path, dataset: str, count: int) -> None:
    cli = shutil.which("kaggle")
    if cli is None:
        raise RuntimeError("Kaggle CLI is missing from the uploader image")
    before_result = subprocess.run(
        [cli, "datasets", "status", dataset, "--format", "json"],
        check=True, capture_output=True, text=True,
    )
    before = json.loads(before_result.stdout)
    previous_version = int(before["current_version_number"])
    message = f"Upload {count} newly archived Relay capture(s)"
    result = subprocess.run([
        cli, "datasets", "version", "-p", str(stage_root), "-m", message,
        "--dir-mode", "skip", "--keep-tabular",
    ], capture_output=True, text=True, timeout=6 * 60 * 60)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout)[-1200:].strip()
        raise RuntimeError(f"Kaggle upload failed (exit {result.returncode}): {detail}")

    expected_version = previous_version + 1
    deadline = time.monotonic() + 6 * 60 * 60
    final: dict[str, Any] = {}
    while time.monotonic() < deadline:
        status_result = subprocess.run(
            [cli, "datasets", "status", dataset, "--format", "json"],
            check=True, capture_output=True, text=True,
        )
        final = json.loads(status_result.stdout)
        version = int(final.get("current_version_number", -1))
        state = str(final.get("status", "")).lower()
        if version > expected_version:
            raise RuntimeError(
                f"Kaggle version advanced unexpectedly to {version}; expected {expected_version}"
            )
        if version == expected_version and state == "ready":
            break
        if state in {"failed", "error", "cancelled"}:
            raise RuntimeError(f"Kaggle version {expected_version} did not become ready: {final}")
        time.sleep(10)
    else:
        raise TimeoutError(f"Kaggle version {expected_version} did not become ready within six hours")

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    remote_names: set[str] = set()
    page_token: str | None = None
    while True:
        page = api.dataset_list_files(
            f"{dataset}/{expected_version}", page_token=page_token, page_size=200,
        ).to_dict()
        remote_names.update(
            item["name"] for item in page.get("datasetFiles", []) if item.get("name")
        )
        page_token = page.get("nextPageToken")
        if not page_token:
            break
    batch_manifest = json.loads((stage_root / "relay-upload-manifest.json").read_text())
    required_names = {"README.md", "relay-upload-manifest.json"}
    for item in batch_manifest.get("archives", []):
        required_names.add(item["archive_path_in_dataset"])
        required_names.add(item["sidecar_path_in_dataset"])
    missing = sorted(required_names - remote_names)
    if missing:
        raise RuntimeError(
            f"Kaggle version {expected_version} is Ready but missing uploaded files: {missing[:20]}"
        )
    print(
        f"verified_dataset_version={expected_version} files={len(required_names)} status=ready",
        flush=True,
    )


def prune_uploaded(archive_root: Path, completed: list[dict[str, Any]],
                   state: dict[str, Any]) -> list[str]:
    uploaded = state["published"]
    confirmed = [item for item in completed
                 if uploaded.get(item["path"], {}).get("sha256") == item["sha256"]]
    keep_paths = {item["path"] for item in confirmed[-KEEP_ARCHIVES:]}
    removed: list[str] = []
    for item in confirmed:
        if item["path"] in keep_paths:
            continue
        archive = archive_root / item["path"]
        sidecar = archive_root / item["sidecar_path"]
        if archive.is_file() and not archive.is_symlink():
            archive.unlink()
            removed.append(item["path"])
        if sidecar.is_file() and not sidecar.is_symlink():
            sidecar.unlink()
    state["last_pruned"] = removed
    return removed


def run_once(archive_root: Path, state_root: Path, dataset: str) -> tuple[int, int]:
    state_root.mkdir(parents=True, exist_ok=True)
    state_path = state_root / "kaggle-upload-state.json"
    lock_path = state_root / "kaggle-upload.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = load_state(state_path)
        completed = list_completed(archive_root)
        pending = [item for item in completed
                   if state["published"].get(item["path"], {}).get("sha256") != item["sha256"]]

        if pending and not kaggle_credentials_available():
            print(f"{utc_now()} pending={len(pending)}; Kaggle credentials missing; files retained", flush=True)
            return len(pending), 0

        if pending:
            configure_kaggle_credentials()
            stage_parent = state_root / "kaggle-upload-staging"
            stage_parent.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="batch-", dir=stage_parent) as temporary:
                stage = Path(temporary)
                stage_batch(stage, dataset, archive_root, pending)
                upload_batch(stage, dataset, len(pending))
            published_at = utc_now()
            for item in pending:
                state["published"][item["path"]] = {
                    "sha256": item["sha256"],
                    "size_bytes": item["size_bytes"],
                    "published_at_utc": published_at,
                }
            save_state(state_path, state)

        removed = prune_uploaded(archive_root, completed, state)
        save_state(state_path, state)
        print(f"{utc_now()} completed={len(completed)} uploaded={len(pending)} pruned={len(removed)} retained_recent={KEEP_ARCHIVES}", flush=True)
        return len(pending), len(removed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--state-root", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--poll-seconds", type=int, default=300)
    args = parser.parse_args()
    if "/" not in args.dataset or args.poll_seconds < 60:
        parser.error("dataset must be owner/slug and poll interval must be at least 60 seconds")
    archive_root = args.archive_root.resolve(strict=True)
    args.state_root.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            run_once(archive_root, args.state_root, args.dataset)
        except BlockingIOError:
            print(f"{utc_now()} another upload process holds the lock", flush=True)
        except Exception as error:  # keep the scheduled worker alive for retry
            print(f"{utc_now()} upload attempt failed: {type(error).__name__}: {str(error)[:1200]}", flush=True)
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    sys.exit(main())
