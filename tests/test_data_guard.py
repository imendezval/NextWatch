from __future__ import annotations

from scripts.check_data_guard import find_violations


def test_allowed_paths_pass() -> None:
    assert find_violations(["data/.gitignore", "data/raw.dvc"]) == []


def test_offending_paths_are_listed() -> None:
    paths = ["data/raw/x.json", "data/curated/movies.parquet", "data/.gitignore"]
    assert find_violations(paths) == ["data/raw/x.json", "data/curated/movies.parquet"]
