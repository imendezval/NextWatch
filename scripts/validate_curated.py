from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from rich.console import Console

from apps.ingest.build_curated import CURATED_TABLES
from apps.ingest.schemas import check_referential, validate_dataframe

console = Console()

CURATED_DIR = Path("data/curated")


def validate_curated(
    curated_dir: Path = CURATED_DIR,
) -> tuple[dict[str, int], list[str]]:
    """Validate every curated table, then check referential integrity.

    Returns (row counts, referential violations). Missing files or schema errors
    raise.
    """
    frames: dict[str, pd.DataFrame] = {}

    for table_name in CURATED_TABLES:
        path = curated_dir / f"{table_name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing curated table: {path}")

        console.print(f"Validating [bold]{table_name}[/bold] from {path}")
        frames[table_name] = validate_dataframe(
            pd.read_parquet(path), table_name=table_name
        )

    counts = {name: len(df) for name, df in frames.items()}
    return counts, check_referential(frames)


def main() -> None:
    counts, violations = validate_curated()

    for table_name, count in counts.items():
        console.print(f"[green]OK[/green] {table_name}: {count} rows")

    if violations:
        console.print("[bold red]Referential check failed:[/bold red]")
        for violation in violations:
            console.print(f"- {violation}")
        sys.exit(1)

    console.print("[bold green]All curated tables passed validation.[/bold green]")


if __name__ == "__main__":
    main()
