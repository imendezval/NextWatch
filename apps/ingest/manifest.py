from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_MANIFEST_PATH = Path("data/raw/tmdb/_manifest.jsonl")
MOVIE_ENDPOINT = "movie"


def append_record(
    path: Path,
    movie_id: int,
    status: str,
    error: str | None = None,
    endpoint: str = MOVIE_ENDPOINT,
) -> None:
    """Append one record and flush it to disk right away."""
    record = {
        "movie_id": movie_id,
        "endpoint": endpoint,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "error": error,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    # A crash can leave a last line without a newline; start a fresh line so the
    # new record does not get glued onto the partial one.
    needs_newline = False
    if path.exists() and path.stat().st_size > 0:
        with path.open("rb") as f:
            f.seek(-1, os.SEEK_END)
            needs_newline = f.read(1) != b"\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(("\n" if needs_newline else "") + json.dumps(record) + "\n")
        f.flush()


def load_manifest(path: Path) -> dict[tuple[int, str], dict[str, Any]]:
    """Latest record per (movie_id, endpoint). Missing file means empty."""
    latest: dict[tuple[int, str], dict[str, Any]] = {}
    if not path.exists():
        return latest
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                key = (int(record["movie_id"]), str(record["endpoint"]))
                if record["status"] not in ("ok", "failed"):
                    raise ValueError("bad status")
            except (ValueError, KeyError, TypeError):
                print(f"warning: skipping malformed manifest line {line_no} in {path}")
                continue
            latest[key] = record
    return latest


def _ids_with_status(
    manifest: dict[tuple[int, str], dict[str, Any]],
    status: str,
    endpoint: str,
) -> set[int]:
    return {
        movie_id
        for (movie_id, ep), record in manifest.items()
        if ep == endpoint and record["status"] == status
    }


def fetched_ids(
    manifest: dict[tuple[int, str], dict[str, Any]], endpoint: str = MOVIE_ENDPOINT
) -> set[int]:
    return _ids_with_status(manifest, "ok", endpoint)


def failed_ids(
    manifest: dict[tuple[int, str], dict[str, Any]], endpoint: str = MOVIE_ENDPOINT
) -> set[int]:
    return _ids_with_status(manifest, "failed", endpoint)
