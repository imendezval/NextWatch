from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp  # type: ignore[import-untyped]

from apps.recsys.deck.explore import ExploreParams, ExploreSource
from apps.recsys.deck.meta import ItemMeta
from apps.recsys.items import ItemIndex
from apps.recsys.policy import Action, UserState

N = 120
DECADES = (1980, 1990, 2000, 2010)
SKIP = Action.SKIP


def _world(
    multi_genre: bool = False,
) -> tuple[ItemIndex, ItemMeta, np.ndarray, np.ndarray]:
    """120 films; popularity rank follows the id (id 1 is the most popular).
    Film i (0-based row) has genre i % 3 (plus genre 3 on every 7th film when
    multi_genre) and decade DECADES[(i // 3) % 4]. Returns (items, meta,
    genre column of each row, decade of each row)."""
    genre = np.arange(N) % 3
    decade = np.array([DECADES[(i // 3) % 4] for i in range(N)], dtype=np.int64)
    genres = np.zeros((N, 4), dtype=bool)
    genres[np.arange(N), genre] = True
    if multi_genre:
        genres[::7, 3] = True
    items = ItemIndex(
        movie_ids=np.arange(1, N + 1, dtype=np.int64),
        popularity=np.arange(N, 0, -1, dtype=np.float64),
        release_ts=np.zeros(N, dtype=np.int64),
        genres=genres,
        genre_ids=np.array([10, 20, 30, 40], dtype=np.int64),
    )
    meta = ItemMeta(
        collection=np.full(N, -1, dtype=np.int64),
        people=sp.csr_matrix((N, 0), dtype=np.float32),
        decade=decade,
    )
    return items, meta, genre, decade


def _state(
    feedback: list[tuple[int, Action]],
    eligible: np.ndarray | None = None,
    seed: int = 0,
    user_id: int = 1,
) -> UserState:
    ids = np.arange(1, N + 1, dtype=np.int64) if eligible is None else eligible
    return UserState(user_id, ids, feedback, seed)


def _cell(row: int, genre: np.ndarray, decade: np.ndarray) -> tuple[int, int]:
    return int(genre[row]), int(decade[row])


def test_returns_only_qualifying_cells_and_popular_films() -> None:
    items, meta, genre, decade = _world()
    src = ExploreSource(items, meta, ExploreParams(min_pop_pct=0.3))
    seen = [(1, SKIP), (2, SKIP), (3, Action.LIKE), (4, Action.DISLIKE)]
    explored = {_cell(m - 1, genre, decade) for m, _ in seen}
    cards = src.next_cards(_state(seen), 5)
    assert len(cards) == 5
    for c in cards:
        row = c.movie_id - 1
        assert items.popularity_pct[row] >= 0.3
        assert _cell(row, genre, decade) not in explored
        assert c.source == "explore"
        assert isinstance(c.score, float)


def test_at_most_one_film_per_new_cell_and_fallback_after() -> None:
    items, meta, genre, decade = _world()
    src = ExploreSource(items, meta, ExploreParams(min_pop_pct=0.3))
    seen = [(1, SKIP), (2, SKIP)]
    explored = {_cell(m - 1, genre, decade) for m, _ in seen}
    cards = src.next_cards(_state(seen), 100)

    pop_ok = items.popularity_pct >= 0.3
    open_cells = {
        _cell(r, genre, decade)
        for r in range(N)
        if pop_ok[r] and _cell(r, genre, decade) not in explored
    }
    first = cards[: len(open_cells)]
    cells = [_cell(c.movie_id - 1, genre, decade) for c in first]
    assert len(set(cells)) == len(open_cells) == len(first)  # one film per new cell
    assert set(cells) == open_cells
    # then the fallback: every candidate above min_pop_pct, nothing else
    remaining = pop_ok.copy()
    remaining[[m - 1 for m, _ in seen]] = False
    assert len(cards) == int(remaining.sum())
    assert all(items.popularity_pct[c.movie_id - 1] >= 0.3 for c in cards)


def test_fallback_fills_to_n_with_least_visited_cells_first() -> None:
    items, meta, genre, decade = _world()
    src = ExploreSource(items, meta, ExploreParams(min_pop_pct=0.0))
    # Visit every cell once, cell (0, 1980) five times.
    seen: list[tuple[int, Action]] = [(m, SKIP) for m in range(1, 13)]
    seen += [
        (m, SKIP) for m in range(13, N + 1) if _cell(m - 1, genre, decade) == (0, 1980)
    ]
    cards = src.next_cards(_state(seen), 20)
    assert len(cards) == 20 and len({c.movie_id for c in cards}) == 20
    visits: dict[tuple[int, int], int] = {}
    for m, _ in seen:
        cell = _cell(m - 1, genre, decade)
        visits[cell] = visits.get(cell, 0) + 1
    counts = [visits[_cell(c.movie_id - 1, genre, decade)] for c in cards]
    assert counts == sorted(counts)
    assert counts[-1] <= max(visits.values())


def test_multi_genre_films_are_each_returned_once() -> None:
    items, meta, _, _ = _world(multi_genre=True)
    src = ExploreSource(items, meta, ExploreParams(min_pop_pct=0.0))
    cards = src.next_cards(_state([]), N)
    assert len({c.movie_id for c in cards}) == len(cards) == N
    # Scores are the rank score 1 - i / n, so they fall along the list.
    scores = [c.score or 0.0 for c in cards]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == 1.0


def test_never_returns_feedback_or_ineligible_films() -> None:
    items, meta, _, _ = _world()
    src = ExploreSource(items, meta)
    eligible = np.arange(1, 61, dtype=np.int64)
    seen = [(m, SKIP) for m in range(1, 20)]
    cards = src.next_cards(_state(seen, eligible), 50)
    ids = {c.movie_id for c in cards}
    assert ids.isdisjoint(m for m, _ in seen)
    assert ids <= set(eligible.tolist())
    assert len(ids) == len(cards)


def test_deterministic_and_changes_with_feedback_length_seed_and_user() -> None:
    items, meta, genre, decade = _world()
    src = ExploreSource(items, meta, ExploreParams(min_pop_pct=0.0))
    base = [(1, SKIP)]
    a = [c.movie_id for c in src.next_cards(_state(base), 10)]
    assert a == [c.movie_id for c in src.next_cards(_state(base), 10)]

    # Film 2 shares film 1's cell, so the explored cells are unchanged and
    # only len(feedback) differs.
    twin = next(
        m
        for m in range(2, N + 1)
        if _cell(m - 1, genre, decade) == _cell(0, genre, decade)
    )
    longer = [(1, SKIP), (twin, SKIP)]
    b = [c.movie_id for c in src.next_cards(_state(longer), 10)]
    assert b != a

    assert a != [c.movie_id for c in src.next_cards(_state(base, seed=1), 10)]
    assert a != [c.movie_id for c in src.next_cards(_state(base, user_id=2), 10)]
    other = ExploreSource(items, meta, ExploreParams(min_pop_pct=0.0), seed=5)
    assert a != [c.movie_id for c in other.next_cards(_state(base), 10)]


def test_films_without_cells_are_last_and_never_novel() -> None:
    items, meta, _, _ = _world()
    no_genre = items.genres.copy()
    no_genre[:10] = False
    unknown_decade = meta.decade.copy()
    unknown_decade[10:20] = -1
    items2 = ItemIndex(
        items.movie_ids,
        items.popularity,
        items.release_ts,
        no_genre,
        items.genre_ids,
    )
    meta2 = ItemMeta(meta.collection, meta.people, unknown_decade)
    src = ExploreSource(items2, meta2, ExploreParams(min_pop_pct=0.0))
    cards = src.next_cards(_state([]), N)
    ids = [c.movie_id for c in cards]
    assert len(ids) == N
    assert set(ids[-20:]) == set(range(1, 21))


def test_empty_and_degenerate_inputs() -> None:
    items, meta, _, _ = _world()
    src = ExploreSource(items, meta)
    assert src.next_cards(_state([]), 0) == []
    assert src.next_cards(_state([(m, SKIP) for m in range(1, N + 1)]), 5) == []
    top = ExploreSource(items, meta, ExploreParams(min_pop_pct=1.0)).next_cards(
        _state([]), 5
    )
    assert [c.movie_id for c in top] == [1]


def test_params_from_cfg() -> None:
    assert ExploreParams.from_cfg({}) == ExploreParams()
    assert ExploreParams.from_cfg({"min_pop_pct": 0.5}).min_pop_pct == 0.5
    with pytest.raises(ValueError, match="unknown explore params"):
        ExploreParams.from_cfg({"min_pop": 0.5})
    with pytest.raises(ValueError, match="min_pop_pct"):
        ExploreParams.from_cfg({"min_pop_pct": 1.5})
    with pytest.raises(ValueError, match="min_pop_pct"):
        ExploreParams.from_cfg({"min_pop_pct": "x"})
