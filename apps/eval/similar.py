"""Manual "similar films" check: top-k neighbours of well-known titles.

Usage:
    python -m apps.eval.similar --vectors data/features/item_vectors.npz \
        --manifest data/features/manifest.json \
        --movies data/curated/movies.parquet \
        --catalog data/curated/catalog.parquet [--embeddings <npz>] \
        --k 5 --out docs/similar.md

With --embeddings (npz with movie_ids, E, missing_text) a second column shows
the neighbours after replacing the text block with the embeddings.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from apps.features.io import (
    ItemVectors,
    load_item_vectors,
    normalized_rows,
    replace_block,
)
from apps.recsys.items import ItemIndex
from apps.recsys.knn import similar_items

CHECK_TITLES: list[tuple[str, int]] = [
    ("The Godfather", 1972),
    ("Toy Story", 1995),
    ("Spirited Away", 2001),
    ("The Dark Knight", 2008),
    ("Amélie", 2001),
    ("Pulp Fiction", 1994),
    ("Parasite", 2019),
    ("Titanic", 1997),
    ("The Matrix", 1999),
    ("Seven Samurai", 1954),
    ("Casablanca", 1942),
    ("The Shining", 1980),
    ("Before Sunrise", 1995),
    ("Mad Max: Fury Road", 2015),
    ("The Notebook", 2004),
    ("Superbad", 2007),
    ("City of God", 2002),
    ("Pan's Labyrinth", 2006),
    ("Get Out", 2017),
    ("Frozen", 2013),
]


def _label(movies: pd.DataFrame, movie_id: int) -> str:
    row = movies.loc[movie_id]
    year = str(row["release_date"])[:4]
    return f"{row['title']} ({year})"


def find_movie(
    movies: pd.DataFrame, years: pd.Series, title: str, year: int
) -> tuple[int, int] | None:
    """(movie_id, matched year) of the most popular film with this title.

    The exact release year is tried first, then one year either side (TMDB
    often dates a film by a later release); the matched year is returned so
    the table can say so.
    """
    for y in (year, year - 1, year + 1):
        hit = movies[(movies["title"] == title) & (years == y)]
        if not hit.empty:
            best = int(np.argmax(hit["popularity"].to_numpy()))
            return int(hit["movie_id"].iloc[best]), y
    return None


def neighbours_column(
    iv: ItemVectors,
    items: ItemIndex,
    movies: pd.DataFrame,
    ids: list[int | None],
    k: int,
) -> list[str]:
    Xn = normalized_rows(iv.X)
    out: list[str] = []
    for movie_id in ids:
        if movie_id is None:
            out.append("not in catalog")
            continue
        nb = similar_items(Xn, items, movie_id, k)
        out.append("; ".join(f"{_label(movies, m)} {s:.2f}" for m, s in nb))
    return out


def build_table(
    iv: ItemVectors,
    items: ItemIndex,
    movies: pd.DataFrame,
    k: int,
    embeddings: tuple[np.ndarray, np.ndarray] | None = None,
) -> str:
    """Markdown table. embeddings = (movie_ids, E) aligned to the vectors."""
    cat = movies.loc[items.movie_ids]
    years = pd.to_datetime(cat["release_date"], errors="coerce").dt.year
    found = [find_movie(cat, years, t, y) for t, y in CHECK_TITLES]
    ids = [f[0] if f else None for f in found]
    cols = {"TF-IDF features": neighbours_column(iv, items, movies, ids, k)}
    if embeddings is not None:
        emb_ids, E = embeddings
        if not np.array_equal(emb_ids, iv.movie_ids):
            raise ValueError("embeddings movie_ids are not aligned with the vectors")
        cols["Embedding text block"] = neighbours_column(
            replace_block(iv, "text", E), items, movies, ids, k
        )
    header = "| Title | " + " | ".join(cols) + " |"
    lines = [header, "|" + "---|" * (len(cols) + 1)]
    for i, (title, year) in enumerate(CHECK_TITLES):
        f = found[i]
        if f is None:
            note = " [not in catalog]"
        elif f[1] != year:
            note = f" [TMDB year {f[1]}]"
        else:
            note = ""
        name = f"{title} ({year}){note}"
        cells = [c[i].replace("|", "/") for c in cols.values()]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vectors", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--movies", required=True)
    p.add_argument("--catalog", required=True)
    p.add_argument("--embeddings")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    iv = load_item_vectors(a.vectors, a.manifest)
    movies = (
        pd.read_parquet(
            a.movies, columns=["movie_id", "title", "release_date", "popularity"]
        )
        .drop_duplicates("movie_id")
        .set_index("movie_id", drop=False)
    )
    catalog = pd.read_parquet(a.catalog, columns=["movie_id"])
    genres = pd.DataFrame({"movie_id": [], "genre_id": []}, dtype="int64")
    items = ItemIndex.from_frames(catalog, movies.reset_index(drop=True), genres)
    if not np.array_equal(items.movie_ids, iv.movie_ids):
        raise ValueError("vectors and catalog movie_ids differ")
    emb = None
    if a.embeddings:
        with np.load(a.embeddings) as z:
            emb = (z["movie_ids"].astype(np.int64), z["E"])
    table = build_table(iv, items, movies, a.k, emb)
    Path(a.out).write_text(table)
    print(f"wrote {len(CHECK_TITLES)} rows to {a.out}")


if __name__ == "__main__":
    main()
