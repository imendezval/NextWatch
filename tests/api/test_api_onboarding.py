from __future__ import annotations

from dataclasses import replace

from apps.api.catalog import Catalog
from apps.api.onboarding import (
    ERAS,
    GENRE_GROUPS,
    POLICY_VERSION,
    SOURCE,
    select_onboarding,
)


def era_of(catalog: Catalog, movie_id: int) -> int:
    year = catalog.movies[movie_id].year
    assert year is not None
    return next(i for i, (_, lo, hi) in enumerate(ERAS) if lo <= year <= hi)


def title_id(catalog: Catalog, title: str) -> int:
    return next(m.movie_id for m in catalog.movies.values() if m.title == title)


def subset(catalog: Catalog, ids: list[int]) -> Catalog:
    return Catalog(
        catalog.version, tuple(sorted(ids)), {i: catalog.movies[i] for i in ids}
    )


def test_constants() -> None:
    assert SOURCE == "onboarding"
    assert POLICY_VERSION == "onboard-v0"
    assert len(GENRE_GROUPS) == 10 and len(ERAS) == 3


def test_rich_fixture_yields_thirty(catalog: Catalog) -> None:
    picks = select_onboarding(catalog)
    assert len(picks) == 30
    assert len(set(picks)) == 30
    assert all(p in catalog.movies for p in picks)


def test_deterministic(catalog: Catalog) -> None:
    assert select_onboarding(catalog) == select_onboarding(catalog)


def test_every_film_has_poster_and_never_the_posterless_best(catalog: Catalog) -> None:
    picks = select_onboarding(catalog)
    assert all(catalog.movies[p].poster_path for p in picks)
    assert title_id(catalog, "Posterless Wonder") not in picks


def test_at_most_one_film_per_collection(catalog: Catalog) -> None:
    picks = select_onboarding(catalog)
    collections = [
        catalog.movies[p].collection_id
        for p in picks
        if catalog.movies[p].collection_id is not None
    ]
    assert len(collections) == len(set(collections))
    # Twin Saga (80s Comedy) is picked; its sequel is blocked from the 2000+ Comedy cell.
    assert title_id(catalog, "Twin Saga") in picks
    assert title_id(catalog, "Twin Saga II") not in picks
    # Trilogy: only the first (best-known in the 1980-1999 Sci-Fi cell) survives.
    assert title_id(catalog, "Trilogy One") in picks
    assert title_id(catalog, "Trilogy Two") not in picks
    assert title_id(catalog, "Trilogy Three") not in picks


def test_best_known_film_per_cell(catalog: Catalog) -> None:
    picks = set(select_onboarding(catalog))
    # Highest vote_count among Action/Adventure films of the 1980-1999 era.
    assert title_id(catalog, "Multi Genre Epic") in picks
    # Comedy 2000+: the best-known Comedy (Twin Saga II) is blocked by its collection, so the next-best is used.
    comedy_2000 = [
        m
        for m in catalog.movies.values()
        if "Comedy" in m.genres
        and m.year is not None
        and m.year >= 2000
        and m.collection_id != 77
        and m.poster_path
    ]
    best = max(comedy_2000, key=lambda m: m.vote_count)
    assert best.movie_id in picks
    # Horror <=1979: the best poster-bearing Horror film.
    horror_old = [
        m
        for m in catalog.movies.values()
        if "Horror" in m.genres
        and m.year is not None
        and m.year <= 1979
        and m.poster_path
    ]
    assert max(horror_old, key=lambda m: m.vote_count).movie_id in picks


def test_ties_broken_by_movie_id(catalog: Catalog) -> None:
    base = catalog.movies[
        title_id(catalog, "Silver Harbor")
    ]  # pre-1980 Action film with a poster
    first = replace(base, movie_id=1, vote_count=5.0, collection_id=None)
    second = replace(base, movie_id=2, vote_count=5.0, collection_id=None)
    tied = Catalog("t", (1, 2), {2: second, 1: first})
    assert select_onboarding(tied, n_target=1) == [1]


def test_empty_cell_falls_back_to_best_unused_film_of_the_era(catalog: Catalog) -> None:
    picks = select_onboarding(catalog)
    # Fixture has no Mystery & Documentary film from <=1979; The Old Mill is the best leftover from that era.
    assert title_id(catalog, "The Old Mill") in picks
    per_era = [sum(1 for p in picks if era_of(catalog, p) == e) for e in range(3)]
    assert per_era == [10, 10, 10]


def test_no_two_consecutive_from_same_group(catalog: Catalog) -> None:
    picks = select_onboarding(catalog)
    group_of: dict[int, set[int]] = {}
    for pid in picks:
        genres = set(catalog.movies[pid].genres)
        group_of[pid] = {i for i, (_, gs) in enumerate(GENRE_GROUPS) if genres & gs}
    for a, b in zip(picks, picks[1:], strict=False):
        # Films that belong to exactly one group are never adjacent to a film of the same group.
        assert not (len(group_of[a]) == 1 and group_of[a] == group_of[b])


def test_interleaves_eras(catalog: Catalog) -> None:
    eras = [era_of(catalog, p) for p in select_onboarding(catalog)]
    assert all(a != b for a, b in zip(eras, eras[1:], strict=False))


def test_tiny_catalog_returns_fewer(catalog: Catalog) -> None:
    ids = [
        title_id(catalog, t)
        for t in ("Silver Harbor", "Twin Saga", "Trilogy One", "The Old Mill")
    ]
    tiny = subset(catalog, ids)
    picks = select_onboarding(tiny)
    assert 0 < len(picks) <= 4
    assert len(set(picks)) == len(picks)
    assert select_onboarding(tiny) == picks


def test_tiny_catalog_without_usable_films_returns_nothing(catalog: Catalog) -> None:
    tiny = subset(
        catalog,
        [title_id(catalog, "Posterless Wonder"), title_id(catalog, "Nameless Reel")],
    )
    assert select_onboarding(tiny) == []


def test_n_target_limits_selection(catalog: Catalog) -> None:
    picks = select_onboarding(catalog, n_target=12)
    assert len(picks) == 12
    assert len(set(picks)) == 12
