#!/usr/bin/env python3
"""Scrub personal paths from safetensors metadata without changing tensor data.

The default is a dry run. Pass --write to atomically replace artifacts.
Tensor payloads are hashed before and after each rewrite for verification.
"""

import argparse
import hashlib
import json
import os
import re
import stat
import struct
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
MNT_VSIO = "/mnt/" + "Vsio"
MNT_MIXED = "/mnt/" + "mixed"
REPO_MOUNT = MNT_VSIO + "/MERNIK"
HOME_PREFIX = "/" + "home/"
USERS_PREFIX = "/" + "Users/"
PATH_TOKEN = re.compile(r"/(?:mnt|home|Users)/[^\s\"'\\,}\]]+")


def resolve_manifest_entry(root: Path, entry: str) -> Path:
    rel = Path(entry)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"manifest entry must be a safe relative path: {entry!r}")
    path = (root / rel).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"manifest entry escapes repository root: {entry!r}")
    if not path.is_file():
        raise FileNotFoundError(f"manifest entry is not a file: {entry!r}")
    if path.suffix != ".safetensors":
        raise ValueError(f"manifest entry is not a .safetensors file: {entry!r}")
    return path


def scrub_metadata_value(value: str) -> str:
    def replace(match: re.Match) -> str:
        path = match.group(0)
        if path == REPO_MOUNT:
            return "."
        if path == MNT_VSIO:
            return "${MERNIK_DATA_ROOT}"
        if path == MNT_MIXED:
            return "${MERNIK_MIXED_ROOT}"
        if path.startswith(REPO_MOUNT + "/"):
            return path[len(REPO_MOUNT) + 1:]
        if path.startswith(MNT_VSIO + "/"):
            return "${MERNIK_DATA_ROOT}/" + path[len(MNT_VSIO) + 1:]
        if path.startswith(MNT_MIXED + "/"):
            return "${MERNIK_MIXED_ROOT}/" + path[len(MNT_MIXED) + 1:]
        if path.startswith((HOME_PREFIX, USERS_PREFIX)):
            parts = path.split("/", 3)
            if len(parts) == 3:
                return "~"
            if parts[3] == "MERNIK":
                return "."
            if parts[3].startswith("MERNIK/"):
                return parts[3][len("MERNIK/"):]
            return "~/" + parts[3]
        return path

    return PATH_TOKEN.sub(replace, value)


def read_header(path: Path) -> tuple[dict, int, int]:
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"invalid safetensors header: {path}")
        header_length = struct.unpack("<Q", prefix)[0]
        file_size = path.stat().st_size
        data_start = 8 + header_length
        if header_length == 0 or data_start > file_size:
            raise ValueError(f"invalid safetensors header length: {path}")
        raw_header = stream.read(header_length)
        if len(raw_header) != header_length:
            raise ValueError(f"truncated safetensors header: {path}")
    header = json.loads(raw_header)
    if not isinstance(header, dict):
        raise ValueError(f"invalid safetensors header object: {path}")
    return header, data_start, file_size


def tensor_signatures(path: Path, header: dict, data_start: int) -> dict:
    signatures = {}
    with path.open("rb") as stream:
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            start, end = tensor["data_offsets"]
            if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end < start:
                raise ValueError(f"invalid tensor offsets for {name!r} in {path}")
            stream.seek(data_start + start)
            digest = hashlib.sha256()
            remaining = end - start
            while remaining:
                chunk = stream.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise ValueError(f"truncated tensor data for {name!r} in {path}")
                digest.update(chunk)
                remaining -= len(chunk)
            signatures[name] = (
                tensor["dtype"],
                tuple(tensor["shape"]),
                (start, end),
                digest.hexdigest(),
            )
    return signatures


def payload_hash(path: Path, data_start: int, file_size: int) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        stream.seek(data_start)
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def rewrite_verified(path: Path, header: dict, data_start: int, file_size: int,
                     new_header: dict) -> None:
    before_tensors = tensor_signatures(path, header, data_start)
    before_payload = payload_hash(path, data_start, file_size)
    encoded = json.dumps(new_header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((-len(encoded)) % 8)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".safetensors",
                                     dir=path.parent)
    os.close(fd)
    temp = Path(temp_name)
    try:
        temp.chmod(stat.S_IMODE(path.stat().st_mode))
        with path.open("rb") as source, temp.open("wb") as target:
            target.write(struct.pack("<Q", len(encoded)))
            target.write(encoded)
            source.seek(data_start)
            while chunk := source.read(1024 * 1024):
                target.write(chunk)
        checked_header, checked_start, checked_size = read_header(temp)
        if checked_header != new_header:
            raise RuntimeError(f"metadata/header mismatch after rewrite: {path}")
        if tensor_signatures(temp, checked_header, checked_start) != before_tensors:
            raise RuntimeError(f"tensor mismatch after metadata rewrite: {path}")
        if payload_hash(temp, checked_start, checked_size) != before_payload:
            raise RuntimeError(f"tensor payload changed after metadata rewrite: {path}")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path,
                        help="text file containing repository-relative paths")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--write", action="store_true",
                        help="apply changes (default: report only)")
    args = parser.parse_args()

    root = args.root.resolve()
    entries = [line.strip() for line in args.manifest.read_text().splitlines() if line.strip()]
    changed = 0
    for entry in entries:
        path = resolve_manifest_entry(root, entry)
        header, data_start, file_size = read_header(path)
        metadata = header.get("__metadata__", {})
        if not isinstance(metadata, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in metadata.items()
        ):
            raise ValueError(f"invalid safetensors metadata: {entry}")
        new_header = dict(header)
        new_metadata = {key: scrub_metadata_value(value) for key, value in metadata.items()}
        remaining = [key for key, value in new_metadata.items() if PATH_TOKEN.search(value)]
        if remaining:
            raise RuntimeError(f"unhandled metadata paths in {entry}: {remaining}")
        if new_metadata == metadata:
            print(f"OK {entry}: no personal paths")
            continue
        new_header["__metadata__"] = new_metadata
        changed += 1
        if args.write:
            rewrite_verified(path, header, data_start, file_size, new_header)
            tensor_count = len(header) - ("__metadata__" in header)
            print(f"SCRUBBED {entry}: {tensor_count} tensor payloads verified")
        else:
            print(f"WOULD SCRUB {entry}: metadata only")
    print(f"{'updated' if args.write else 'would update'} {changed} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
