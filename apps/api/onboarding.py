"""Deterministic onboarding set: 30 well-known films, one per (genre group, era) cell."""

from __future__ import annotations

from apps.api.catalog import Catalog, Movie

SOURCE = "onboarding"
POLICY_VERSION = "onboard-v0"

# Fixed order: cells are filled group by group, eras oldest first.
GENRE_GROUPS: tuple[tuple[str, frozenset[str]], ...] = (
    ("Action & Adventure", frozenset({"Action", "Adventure"})),
    ("Comedy", frozenset({"Comedy"})),
    ("Drama", frozenset({"Drama"})),
    ("Crime & Thriller", frozenset({"Crime", "Thriller"})),
    ("Horror", frozenset({"Horror"})),
    ("Sci-Fi & Fantasy", frozenset({"Science Fiction", "Fantasy"})),
    ("Romance", frozenset({"Romance"})),
    ("Animation & Family", frozenset({"Animation", "Family"})),
    ("Mystery & Documentary", frozenset({"Mystery", "Documentary"})),
    ("History, War & Western", frozenset({"History", "War", "Western"})),
)
# (label, first year, last year) inclusive.
ERAS: tuple[tuple[str, int, int], ...] = (
    ("<=1979", 0, 1979),
    ("1980-1999", 1980, 1999),
    ("2000+", 2000, 9999),
)


def _era_index(movie: Movie) -> int | None:
    if movie.year is None:
        return None
    for index, (_, first, last) in enumerate(ERAS):
        if first <= movie.year <= last:
            return index
    return None


def _presentation_rank(group: int, era: int) -> int:
    """Position of a cell in the interleaved order (eras rotate fastest, groups step by 3 per era)."""
    n_eras = len(ERAS)
    for i in range(len(GENRE_GROUPS) * n_eras):
        if i % n_eras == era and (i // n_eras + 3 * era) % len(GENRE_GROUPS) == group:
            return i
    raise ValueError("cell out of range")


def select_onboarding(catalog: Catalog, n_target: int = 30) -> list[int]:
    """Pick up to n_target films (at most one per cell) and return them in presentation order.

    Pass 1 fills each cell, in fixed order, with its best-known eligible film (most votes, ties by
    movie_id; poster required, no repeats, one film per collection). Pass 2 fills cells left empty
    with the best unused film of the cell's era. n_target < 30 keeps the first n_target cells.
    """
    candidates = sorted(
        (
            m
            for m in catalog.movies.values()
            if m.poster_path and _era_index(m) is not None
        ),
        key=lambda m: (-m.vote_count, m.movie_id),
    )
    cells = [(g, e) for g in range(len(GENRE_GROUPS)) for e in range(len(ERAS))][
        :n_target
    ]

    chosen: dict[tuple[int, int], Movie] = {}
    used_ids: set[int] = set()
    used_collections: set[int] = set()

    def take(cell: tuple[int, int], movie: Movie) -> None:
        chosen[cell] = movie
        used_ids.add(movie.movie_id)
        if movie.collection_id is not None:
            used_collections.add(movie.collection_id)

    def available(movie: Movie) -> bool:
        return movie.movie_id not in used_ids and (
            movie.collection_id is None or movie.collection_id not in used_collections
        )

    for cell in cells:
        group, era = cell
        genres = GENRE_GROUPS[group][1]
        for movie in candidates:
            if (
                _era_index(movie) == era
                and available(movie)
                and genres.intersection(movie.genres)
            ):
                take(cell, movie)
                break
    for cell in cells:
        if cell in chosen:
            continue
        for movie in candidates:
            if _era_index(movie) == cell[1] and available(movie):
                take(cell, movie)
                break

    # Interleave: nominal order by cell rank, never placing the same group twice in a row if avoidable.
    remaining = sorted(chosen, key=lambda cell: _presentation_rank(*cell))
    ordered: list[tuple[int, int]] = []
    while remaining:
        previous = ordered[-1][0] if ordered else None
        pick = next((c for c in remaining if c[0] != previous), remaining[0])
        remaining.remove(pick)
        ordered.append(pick)
    return [chosen[cell].movie_id for cell in ordered]
