"""Immutable run metadata and input hashing."""

import hashlib
import json
import os
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    ).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def atomic(path, value, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        if read(path) != value:
            raise RuntimeError(f"IMMUTABLE_CONTRACT_CHANGED:{path}")
        return
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def commit(output, paths, **extra):
    paths = list(paths)
    if not paths or any(not Path(p).is_file() for p in paths):
        raise RuntimeError("COMMIT_MISSING_OUTPUT")
    marker = dict(
        status="COMPLETED",
        files={Path(p).relative_to(output).as_posix(): file_hash(p) for p in paths},
        test_used=False,
        **extra,
    )
    atomic(Path(output) / "COMPLETED.json", marker, immutable=True)
    return marker


def validate_commit(output):
    output = Path(output)
    value = read(output / "COMPLETED.json")
    if value["status"] != "COMPLETED" or value["test_used"] is not False:
        raise RuntimeError("INVALID_COMPLETION_MARKER")
    if not value["files"]:
        raise RuntimeError("EMPTY_COMPLETION_MARKER")
    for name, expected in value["files"].items():
        path = (output / name).resolve()
        if not path.is_relative_to(output.resolve()) or file_hash(path) != expected:
            raise RuntimeError(f"COMMIT_HASH_DRIFT:{name}")
    return value
