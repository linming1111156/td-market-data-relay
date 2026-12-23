#!/usr/bin/env python3
"""Extract a large Kaggle ZIP while punching out consumed ZIP data blocks."""

from __future__ import annotations

import argparse
import ctypes
import errno
import os
import shutil
import stat
import struct
import sys
import zipfile
from pathlib import Path, PurePosixPath


FALLOC_FL_KEEP_SIZE = 0x01
FALLOC_FL_PUNCH_HOLE = 0x02
LOCAL_FILE_HEADER = b"PK\x03\x04"
libc = ctypes.CDLL(None, use_errno=True)
libc.fallocate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong]
libc.fallocate.restype = ctypes.c_int


def punch_zip_data(zip_path: Path, info: zipfile.ZipInfo) -> None:
    if not info.compress_size:
        return
    with zip_path.open("rb") as source:
        source.seek(info.header_offset)
        header = source.read(30)
    if len(header) != 30 or header[:4] != LOCAL_FILE_HEADER:
        raise ValueError(f"invalid local ZIP header for {info.filename!r}")
    name_length, extra_length = struct.unpack("<HH", header[26:30])
    data_offset = info.header_offset + 30 + name_length + extra_length
    descriptor = os.open(zip_path, os.O_RDWR)
    try:
        result = libc.fallocate(
            descriptor,
            FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
            ctypes.c_longlong(data_offset),
            ctypes.c_longlong(info.compress_size),
        )
        if result != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), str(zip_path))
    finally:
        os.close(descriptor)


def safe_destination(root: Path, member: str) -> Path:
    relative = PurePosixPath(member)
    if relative.is_absolute() or any(part in ("", ".", "..") for part in relative.parts):
        raise ValueError(f"unsafe ZIP member path: {member!r}")
    destination = root.joinpath(*relative.parts)
    if not destination.resolve(strict=False).is_relative_to(root.resolve()):
        raise ValueError(f"ZIP member escapes extraction root: {member!r}")
    return destination


def extract(zip_path: Path, destination_root: Path, min_free_bytes: int) -> tuple[int, int]:
    destination_root.mkdir(parents=True, exist_ok=True)
    extracted_files = 0
    extracted_bytes = 0
    with zipfile.ZipFile(zip_path) as archive:
        members = archive.infolist()
        for index, info in enumerate(members, 1):
            destination = safe_destination(destination_root, info.filename)
            if info.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"symbolic link in Kaggle ZIP: {info.filename!r}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                if not destination.is_file() or destination.stat().st_size != info.file_size:
                    raise ValueError(f"existing extracted file differs: {destination}")
                punch_zip_data(zip_path, info)
                continue
            free_bytes = shutil.disk_usage(destination_root).free
            if free_bytes < min_free_bytes + info.file_size:
                raise OSError(
                    errno.ENOSPC,
                    f"refusing extraction with {free_bytes} free bytes; "
                    f"member needs {info.file_size} plus {min_free_bytes} reserve",
                )
            temporary = destination.with_name(destination.name + ".restore-part")
            try:
                with archive.open(info, "r") as source, temporary.open("xb") as output:
                    shutil.copyfileobj(source, output, length=4 * 1024 * 1024)
                    output.flush()
                    os.fsync(output.fileno())
                if temporary.stat().st_size != info.file_size:
                    raise ValueError(f"extracted size mismatch for {info.filename!r}")
                os.replace(temporary, destination)
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
            punch_zip_data(zip_path, info)
            extracted_files += 1
            extracted_bytes += info.file_size
            if index % 100 == 0 or index == len(members):
                used_zip = zip_path.stat().st_blocks * 512
                print(
                    f"members={index}/{len(members)} extracted={extracted_files} "
                    f"output_bytes={extracted_bytes} remaining_zip_allocated={used_zip}",
                    flush=True,
                )
    return extracted_files, extracted_bytes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--min-free-bytes", type=int, default=4 * 1024**3)
    parser.add_argument("--keep-zip", action="store_true")
    args = parser.parse_args()
    zip_path = args.zip_path.resolve(strict=True)
    files, size = extract(zip_path, args.destination.resolve(), args.min_free_bytes)
    if not args.keep_zip:
        zip_path.unlink()
    print(f"restored files={files} bytes={size}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
