from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pytest

from apps.api.deck import (
    POLICY_VERSION,
    SOURCE,
    DeckState,
    is_deck_eligible,
    select_deck,
)

NOW = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
IDS = list(range(1, 201))


@dataclass
class State:
    action: str
    skip_count: int = 0
    last_skip_at: datetime | None = None


def skip(count: int, days_ago: float) -> State:
    return State("skip", count, NOW - timedelta(days=days_ago))


def test_constants() -> None:
    assert SOURCE == "random"
    assert POLICY_VERSION == "random-v0"


def test_deterministic_per_user_and_differs_between_users() -> None:
    a1 = select_deck(IDS, {}, user_id=1, n=20, now=NOW)
    a2 = select_deck(IDS, {}, user_id=1, n=20, now=NOW)
    b = select_deck(IDS, {}, user_id=2, n=20, now=NOW)
    assert a1 == a2
    assert [i for i, _ in a1] != [i for i, _ in b]


def test_input_order_does_not_matter() -> None:
    assert select_deck(IDS, {}, 1, 20, NOW) == select_deck(
        list(reversed(IDS)), {}, 1, 20, NOW
    )


def test_scores_descending_in_unit_interval() -> None:
    deck = select_deck(IDS, {}, user_id=7, n=50, now=NOW)
    scores = [s for _, s in deck]
    assert len(deck) == 50 and len({i for i, _ in deck}) == 50
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s < 1.0 for s in scores)


@pytest.mark.parametrize(
    "action",
    ["like", "dislike", "watchlist", "not_for_me", "watched_like", "watchlist_remove"],
)
def test_resolved_films_never_returned(action: str) -> None:
    states: dict[int, DeckState] = {i: State(action) for i in range(1, 101)}
    deck = select_deck(IDS, states, user_id=3, n=200, now=NOW)
    assert {i for i, _ in deck} == set(range(101, 201))


def test_skip_resurfacing_at_29_and_30_days() -> None:
    assert not is_deck_eligible(skip(1, 29), NOW, 30, 2)
    assert is_deck_eligible(skip(1, 30), NOW, 30, 2)
    assert is_deck_eligible(skip(1, 31), NOW, 30, 2)
    deck_ids = {
        i for i, _ in select_deck([1, 2], {1: skip(1, 29), 2: skip(1, 30)}, 1, 10, NOW)
    }
    assert deck_ids == {2}


def test_skip_count_limit() -> None:
    assert is_deck_eligible(skip(1, 100), NOW, 30, 2)
    assert is_deck_eligible(skip(2, 100), NOW, 30, 2)
    assert not is_deck_eligible(skip(3, 100), NOW, 30, 2)
    assert is_deck_eligible(skip(3, 100), NOW, 30, 3)


def test_no_state_is_eligible_and_skip_without_timestamp_is_not() -> None:
    assert is_deck_eligible(None, NOW, 30, 2)
    assert not is_deck_eligible(State("skip", 1, None), NOW, 30, 2)
    assert not is_deck_eligible(State("like"), NOW, 30, 2)


def test_custom_resurface_parameters() -> None:
    assert is_deck_eligible(skip(1, 8), NOW, 7, 2)
    assert not is_deck_eligible(skip(1, 6), NOW, 7, 2)


def test_exclude_honoured() -> None:
    full = select_deck(IDS, {}, 4, 10, NOW)
    excluded = {i for i, _ in full[:3]}
    deck = select_deck(IDS, {}, 4, 10, NOW, exclude=excluded)
    assert not excluded & {i for i, _ in deck}
    assert [p for p in full if p[0] not in excluded] == deck[:7]


def test_n_larger_than_pool() -> None:
    states: dict[int, DeckState] = {i: State("like") for i in range(1, 196)}
    deck = select_deck(IDS, states, 1, 50, NOW, exclude=[196])
    assert {i for i, _ in deck} == {197, 198, 199, 200}
    assert select_deck([], {}, 1, 5, NOW) == []
    assert select_deck(IDS, {}, 1, 0, NOW) == []


def test_removing_an_exclusion_restores_the_same_rank() -> None:
    base = select_deck(IDS, {}, 9, 30, NOW)
    victim = base[5][0]
    without = select_deck(IDS, {}, 9, 30, NOW, exclude=[victim])
    assert victim not in {i for i, _ in without}
    assert [p for p in base if p[0] != victim] == without[:29]
    assert select_deck(IDS, {}, 9, 30, NOW, exclude=[]) == base
    # Excluding a later film leaves the earlier ranks untouched.
    assert select_deck(IDS, {}, 9, 5, NOW, exclude=[base[10][0]]) == base[:5]


def test_scores_independent_of_filters() -> None:
    full = dict(select_deck(IDS, {}, 5, 200, NOW))
    states: dict[int, DeckState] = {i: State("like") for i in range(1, 100)}
    filtered = select_deck(IDS, states, 5, 200, NOW)
    assert all(full[i] == s for i, s in filtered)
