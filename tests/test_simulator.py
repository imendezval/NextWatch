import numpy as np
import pandas as pd
import pytest

from apps.eval.simulator import (
    ShownCard,
    SimParams,
    SimUser,
    history_feedback,
    rank_for_user,
    relevant_for_ranking,
    run_session,
    split_user,
)
from apps.recsys.policy import Action, Card, UserState

PARAMS = SimParams()


def _ratings(rows: list[tuple[int, float, int]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["movie_id", "rating", "timestamp"])


def _user() -> SimUser:
    return SimUser(
        user_id=7,
        cutoff_ts=100,
        pre={1: 4.0, 2: 2.5, 3: 3.0, 4: 5.0, 5: 0.5},
        post=frozenset({10, 11}),
    )


# ---- label mapping -------------------------------------------------------


@pytest.mark.parametrize(
    ("movie_id", "expected"),
    [
        (1, Action.LIKE),  # exactly like_threshold
        (4, Action.LIKE),
        (2, Action.DISLIKE),  # exactly dislike_threshold
        (5, Action.DISLIKE),
        (3, Action.SEEN_NEUTRAL),
        (10, Action.WATCHLIST),
        (999, Action.SKIP),
    ],
)
def test_label_mapping(movie_id: int, expected: Action) -> None:
    assert _user().label(movie_id) == expected


def test_superstar_only_labelled_when_threshold_is_set() -> None:
    user = _user()  # ratings: 1: 4.0, 2: 2.5, 3: 3.0, 4: 5.0, 5: 0.5
    assert SimParams().superstar_threshold is None
    assert {user.label(m) for m in user.pre} == {
        Action.LIKE,
        Action.DISLIKE,
        Action.SEEN_NEUTRAL,
    }
    star = SimParams(superstar_threshold=4.5)
    assert user.label(4, star) == Action.SUPERSTAR
    assert user.label(1, star) == Action.LIKE  # below the star threshold
    assert user.label(3, star) == Action.SEEN_NEUTRAL
    assert user.label(5, star) == Action.DISLIKE
    assert user.label(10, star) == Action.WATCHLIST
    exact = SimParams(superstar_threshold=4.0)  # >= : exactly at the threshold
    assert user.label(1, exact) == Action.SUPERSTAR


def test_label_never_not_for_me() -> None:
    user = _user()
    labels = {user.label(m) for m in range(0, 50)}
    assert Action.NOT_FOR_ME not in labels


def test_label_custom_params() -> None:
    user = _user()
    strict = SimParams(like_threshold=4.5, dislike_threshold=3.0)
    assert user.label(1, strict) == Action.SEEN_NEUTRAL
    assert user.label(3, strict) == Action.DISLIKE
    assert user.label(4, strict) == Action.LIKE


# ---- split_user ----------------------------------------------------------


def test_split_basic() -> None:
    rows = [(i, 4.0, 10 * i) for i in range(1, 11)]  # ts 10..100
    user = split_user(1, _ratings(rows), SimParams(cutoff_quantile=0.8))
    # int(0.8 * 10) = 8 -> sorted position 8 -> ts 90
    assert user.cutoff_ts == 90
    assert list(user.pre) == list(range(1, 9))
    assert user.post == {9, 10}


def test_split_sorted_input_order_independent() -> None:
    rows = [(i, float(i % 5 + 1), 10 * i) for i in range(1, 11)]
    a = split_user(1, _ratings(rows), PARAMS)
    b = split_user(1, _ratings(rows[::-1]), PARAMS)
    assert a == b


def test_split_ties_at_cutoff_go_post() -> None:
    # sorted ts: 1,2,3,4,5,5,5,8,9,10 ; int(0.5 * 10) = 5 -> ts 5, three films tie
    ts = [1, 2, 3, 4, 5, 5, 5, 8, 9, 10]
    rows = [(i + 1, 3.0, t) for i, t in enumerate(ts)]
    user = split_user(1, _ratings(rows), SimParams(cutoff_quantile=0.5))
    assert user.cutoff_ts == 5
    assert list(user.pre) == [1, 2, 3, 4]
    assert user.post == {5, 6, 7, 8, 9, 10}


def test_split_ties_ordered_by_movie_id() -> None:
    rows = [(9, 3.0, 1), (3, 3.0, 1), (5, 3.0, 1), (7, 3.0, 2), (1, 3.0, 3)]
    user = split_user(1, _ratings(rows), SimParams(cutoff_quantile=0.8))
    # n=5, int(4.0)=4 -> ts 3
    assert user.cutoff_ts == 3
    assert list(user.pre) == [3, 5, 9, 7]  # (ts, movie_id) order
    assert user.post == {1}


def test_split_quantile_last_index() -> None:
    rows = [(1, 4.0, 1), (2, 4.0, 2), (3, 4.0, 3)]
    user = split_user(1, _ratings(rows), SimParams(cutoff_quantile=1.0))
    assert user.cutoff_ts == 3  # clamped to n - 1
    assert list(user.pre) == [1, 2]
    assert user.post == {3}


def test_split_quantile_zero_everything_post() -> None:
    rows = [(1, 4.0, 1), (2, 4.0, 2)]
    user = split_user(1, _ratings(rows), SimParams(cutoff_quantile=0.0))
    assert user.cutoff_ts == 1
    assert user.pre == {}
    assert user.post == {1, 2}


def test_split_single_rating() -> None:
    user = split_user(1, _ratings([(5, 4.0, 50)]), PARAMS)
    assert user.cutoff_ts == 50
    assert user.pre == {}
    assert user.post == {5}


def test_split_duplicate_movie_keeps_latest() -> None:
    rows = [(1, 1.0, 10), (2, 4.0, 20), (1, 5.0, 30), (3, 3.0, 40), (4, 3.0, 50)]
    user = split_user(1, _ratings(rows), SimParams(cutoff_quantile=0.75))
    # after dedup: 2@20, 1@30, 3@40, 4@50 -> n=4, idx 3 -> ts 50
    assert user.cutoff_ts == 50
    assert user.pre == {2: 4.0, 1: 5.0, 3: 3.0}
    assert user.post == {4}


def test_split_duplicate_same_timestamp_keeps_last_row() -> None:
    rows = [(1, 2.0, 10), (1, 4.5, 10), (2, 3.0, 20)]
    user = split_user(1, _ratings(rows), SimParams(cutoff_quantile=1.0))
    assert user.pre == {1: 4.5}


def test_split_empty_raises() -> None:
    with pytest.raises(ValueError):
        split_user(1, _ratings([]), PARAMS)


def test_split_carries_params_into_labels() -> None:
    rows = [(1, 4.0, 1), (2, 3.0, 2), (3, 3.0, 3)]
    user = split_user(
        1, _ratings(rows), SimParams(like_threshold=3.0, cutoff_quantile=1.0)
    )
    assert user.label(1) == Action.LIKE
    assert user.label(2) == Action.LIKE
    assert user.label(3) == Action.WATCHLIST


# ---- history / relevance -------------------------------------------------


def test_history_feedback_order_and_actions() -> None:
    user = split_user(
        1,
        _ratings([(3, 4.5, 3), (1, 2.0, 1), (2, 3.0, 2), (9, 5.0, 9), (8, 5.0, 8)]),
        SimParams(cutoff_quantile=0.6),
    )
    # n=5, idx 3 -> ts 8
    assert history_feedback(user) == [
        (1, Action.DISLIKE),
        (2, Action.SEEN_NEUTRAL),
        (3, Action.LIKE),
    ]


def test_relevant_for_ranking() -> None:
    user = _user()
    assert relevant_for_ranking(user, np.array([1, 10, 12], dtype=np.int64)) == {10}
    assert relevant_for_ranking(user, np.array([], dtype=np.int64)) == frozenset()


# ---- policies for tests --------------------------------------------------


class RandomPolicy:
    name = "random"

    def next_cards(self, state: UserState, n: int) -> list[Card]:
        cand = state.candidates()
        rng = np.random.default_rng([state.seed, state.user_id, len(state.feedback)])
        pick = rng.permutation(cand)[:n]
        return [Card(int(m), "random") for m in pick]


class FixedPolicy:
    def __init__(self, ids: list[int]) -> None:
        self.name = "fixed"
        self.ids = ids

    def next_cards(self, state: UserState, n: int) -> list[Card]:
        return [Card(m, "fixed") for m in self.ids]


ELIGIBLE = np.arange(1, 41, dtype=np.int64)


def _big_user() -> SimUser:
    return SimUser(
        user_id=3,
        cutoff_ts=100,
        pre={1: 5.0, 2: 1.0, 3: 3.0, 4: 4.0},
        post=frozenset({5, 6, 7}),
    )


# ---- run_session ---------------------------------------------------------


def test_run_session_shape_and_labels() -> None:
    user = _big_user()
    shown = run_session(
        RandomPolicy(), user, ELIGIBLE, batch_size=4, n_rounds=3, seed=1
    )
    assert len(shown) == 12
    assert [s.round for s in shown] == [r for r in range(3) for _ in range(4)]
    assert [s.position for s in shown] == [p for _ in range(3) for p in range(4)]
    assert len({s.movie_id for s in shown}) == 12
    assert all(s.source == "random" for s in shown)
    for s in shown:
        assert s.action == user.label(s.movie_id)
        assert s.action != Action.NOT_FOR_ME


def test_run_session_deterministic() -> None:
    user = _big_user()
    a = run_session(RandomPolicy(), user, ELIGIBLE, 5, 4, seed=42)
    b = run_session(RandomPolicy(), user, ELIGIBLE, 5, 4, seed=42)
    c = run_session(RandomPolicy(), user, ELIGIBLE, 5, 4, seed=43)
    assert a == b
    assert a != c


def test_run_session_cold_start_feedback_grows() -> None:
    seen_lengths: list[int] = []

    class Spy:
        name = "spy"

        def next_cards(self, state: UserState, n: int) -> list[Card]:
            seen_lengths.append(len(state.feedback))
            return [Card(int(m), "spy") for m in state.candidates()[:n]]

    run_session(Spy(), _big_user(), ELIGIBLE, 3, 3, seed=0)
    assert seen_lengths == [0, 3, 6]


def test_run_session_stops_on_empty() -> None:
    eligible = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    shown = run_session(RandomPolicy(), _big_user(), eligible, 3, 10, seed=0)
    assert len(shown) == 5  # 3 then 2, then candidates run out
    assert max(s.round for s in shown) == 1


def test_run_session_zero_rounds() -> None:
    assert run_session(RandomPolicy(), _big_user(), ELIGIBLE, 3, 0, seed=0) == []


@pytest.mark.parametrize(
    ("ids", "msg"),
    [
        ([1, 1], "duplicate"),
        ([999], "ineligible"),
        ([1, 2, 3, 4], "more than"),
    ],
)
def test_run_session_contract_violations(ids: list[int], msg: str) -> None:
    with pytest.raises(ValueError, match=msg) as exc:
        run_session(FixedPolicy(ids), _big_user(), ELIGIBLE, 3, 1, seed=0)
    assert "fixed" in str(exc.value)


def test_run_session_already_shown_raises() -> None:
    with pytest.raises(ValueError, match="already-shown"):
        run_session(FixedPolicy([1, 2]), _big_user(), ELIGIBLE, 2, 2, seed=0)


# ---- rank_for_user -------------------------------------------------------


def test_rank_for_user_excludes_history_and_sees_order() -> None:
    user = _big_user()
    captured: list[list[tuple[int, Action]]] = []

    class Spy:
        name = "spy"

        def next_cards(self, state: UserState, n: int) -> list[Card]:
            captured.append(list(state.feedback))
            return [Card(int(m), "spy") for m in state.candidates()[:n]]

    ranked = rank_for_user(Spy(), user, ELIGIBLE, k=5, seed=0)
    assert captured == [
        [
            (1, Action.LIKE),
            (2, Action.DISLIKE),
            (3, Action.SEEN_NEUTRAL),
            (4, Action.LIKE),
        ]
    ]
    assert ranked == [5, 6, 7, 8, 9]
    assert not set(ranked) & set(user.pre)


def test_rank_for_user_history_outside_eligible_still_excluded() -> None:
    user = _big_user()
    eligible = np.arange(3, 20, dtype=np.int64)  # films 1, 2 pre-cutoff but ineligible
    seen_feedback: list[int] = []

    class Spy:
        name = "spy"

        def next_cards(self, state: UserState, n: int) -> list[Card]:
            seen_feedback.extend(m for m, _ in state.feedback)
            return [Card(int(m), "spy") for m in state.candidates()[:n]]

    ranked = rank_for_user(Spy(), user, eligible, k=3, seed=0)
    assert seen_feedback == [1, 2, 3, 4]
    assert ranked == [5, 6, 7]


def test_rank_for_user_does_not_leak_post_cutoff() -> None:
    user = _big_user()

    class Spy:
        name = "spy"

        def next_cards(self, state: UserState, n: int) -> list[Card]:
            assert not state.shown & set(user.post)
            assert all(a != Action.WATCHLIST for _, a in state.feedback)
            return []

    assert rank_for_user(Spy(), user, ELIGIBLE, k=5, seed=0) == []


def test_rank_for_user_deterministic_and_validated() -> None:
    user = _big_user()
    a = rank_for_user(RandomPolicy(), user, ELIGIBLE, 10, seed=5)
    b = rank_for_user(RandomPolicy(), user, ELIGIBLE, 10, seed=5)
    c = rank_for_user(RandomPolicy(), user, ELIGIBLE, 10, seed=6)
    assert a == b
    assert a != c
    with pytest.raises(ValueError, match="already-shown"):
        rank_for_user(FixedPolicy([1]), user, ELIGIBLE, 3, seed=0)
    with pytest.raises(ValueError, match="more than"):
        rank_for_user(FixedPolicy([10, 11, 12]), user, ELIGIBLE, 2, seed=0)


def test_shown_card_fields() -> None:
    s = ShownCard(movie_id=1, action=Action.SKIP, round=0, position=2, source="x")
    assert (s.movie_id, s.action, s.round, s.position, s.source) == (
        1,
        Action.SKIP,
        0,
        2,
        "x",
    )
