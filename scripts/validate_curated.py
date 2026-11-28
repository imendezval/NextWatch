from __future__ import annotations

from pathlib import Path

import pandas as pd
from rich.console import Console

from apps.ingest.schemas import validate_dataframe

console = Console()


CURATED_TABLES = {
    "movies": Path("data/curated/movies.parquet"),
    "movie_genres": Path("data/curated/movie_genres.parquet"),
    "movie_keywords": Path("data/curated/movie_keywords.parquet"),
    "movie_cast": Path("data/curated/movie_cast.parquet"),
    "movie_crew": Path("data/curated/movie_crew.parquet"),
}


def main() -> None:
    for table_name, path in CURATED_TABLES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing curated table: {path}")

        console.print(f"Validating [bold]{table_name}[/bold] from {path}")

        df = pd.read_parquet(path)
        validate_dataframe(df, table_name=table_name)

        console.print(f"[green]OK[/green] {table_name}: {len(df)} rows")

    console.print("[bold green]All curated tables passed validation.[/bold green]")


if __name__ == "__main__":
    main()
