from __future__ import annotations

import subprocess
import sys
from pathlib import PurePosixPath


def is_allowed(path: str) -> bool:
    name = PurePosixPath(path).name
    return name == ".gitignore" or name.endswith(".dvc")


def find_violations(paths: list[str]) -> list[str]:
    return [path for path in paths if not is_allowed(path)]


def tracked_data_paths() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "data/"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [line for line in result.stdout.splitlines() if line]


def main() -> int:
    violations = find_violations(tracked_data_paths())
    if violations:
        print("Tracked files under data/ must be .dvc files or .gitignore files:")
        for path in violations:
            print(f"  {path}")
        return 1
    print("OK: no tracked data files outside .dvc and .gitignore")
    return 0


if __name__ == "__main__":
    sys.exit(main())
