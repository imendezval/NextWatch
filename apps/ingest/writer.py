from __future__ import annotations

import json
import os
import tempfile
from datetime import date
from pathlib import Path
from typing import Any

DEFAULT_RAW_DIR = Path("data/raw/tmdb")


def write_json(
    obj: dict[str, Any],
    entity: str,
    item_id: int | str,
    ingest_date: str | None = None,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> Path:
    current_date = ingest_date or date.today().isoformat()

    out_dir = raw_dir / entity / f"ingest_date={current_date}"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"{item_id}.json"

    # Write to a temp file in the same directory, then rename into place, so an
    # interrupted run never leaves a half-written JSON file behind.
    fd, tmp_name = tempfile.mkstemp(dir=out_dir, prefix=f".{item_id}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        os.replace(tmp_name, out_path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise

    return out_path
