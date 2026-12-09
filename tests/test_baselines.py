import numpy as np

from apps.eval.simulator import SimUser, rank_for_user, run_session
from apps.recsys.baselines import (
    GenrePolicy,
    GenreWeights,
    PopularityPolicy,
    RandomPolicy,
)
from apps.recsys.items import ItemIndex
from apps.recsys.policy import Action, UserState


def _items() -> ItemIndex:
    # 10 films, 3 genres. popularity has a tie between ids 3 and 4.
    n = 10
    pop = np.array([5.0, 9.0, 7.0, 7.0, 1.0, 3.0, 8.0, 2.0, 6.0, 4.0])
    genres = np.zeros((n, 3), dtype=bool)
    genres[0] = [1, 0, 0]  # id 1: A
    genres[1] = [0, 1, 0]  # id 2: B
    genres[2] = [1, 0, 0]  # id 3: A
    genres[3] = [0, 0, 1]  # id 4: C
    genres[4] = [1, 0, 0]  # id 5: A
    genres[5] = [1, 1, 0]  # id 6: A+B
    genres[6] = [0, 1, 0]  # id 7: B
    genres[7] = [0, 0, 1]  # id 8: C
    genres[8] = [0, 0, 1]  # id 9: C
    genres[9] = [0, 0, 0]  # id 10: none
    return ItemIndex(
        movie_ids=np.arange(1, n + 1, dtype=np.int64),
        popularity=pop,
        release_ts=np.zeros(n, dtype=np.int64),
        genres=genres,
        genre_ids=np.array([10, 20, 30], dtype=np.int64),
    )


def _state(
    eligible: list[int], feedback: list[tuple[int, Action]] | None = None, seed: int = 0
) -> UserState:
    return UserState(
        user_id=3,
        eligible=np.array(sorted(eligible), dtype=np.int64),
        feedback=feedback or [],
        seed=seed,
    )


ALL = list(range(1, 11))


def _ids(cards) -> list[int]:  # type: ignore[no-untyped-def]
    return [c.movie_id for c in cards]


# ---- contract via the simulator -----------------------------------------


def _sim_user() -> SimUser:
    return SimUser(
        user_id=3,
        cutoff_ts=100,
        pre={1: 5.0, 2: 1.0},
        post=frozenset({6, 7}),
    )


def test_all_baselines_respect_contract_in_session_and_rank_mode() -> None:
    items = _items()
    eligible = np.arange(1, 11, dtype=np.int64)
    user = _sim_user()
    for policy in (RandomPolicy(items), PopularityPolicy(items), GenrePolicy(items)):
        cards = run_session(policy, user, eligible, batch_size=3, n_rounds=3, seed=1)
        ids = [c.movie_id for c in cards]
        assert len(ids) == 9
        assert len(set(ids)) == 9
        assert all(c.source == policy.name for c in cards)
        ranked = rank_for_user(policy, user, eligible, 4, seed=1)
        assert len(ranked) == 4
        assert not set(ranked) & {1, 2}


def test_session_exhausts_small_pool_without_error() -> None:
    items = _items()
    eligible = np.array([1, 2, 3], dtype=np.int64)
    for policy in (RandomPolicy(items), PopularityPolicy(items), GenrePolicy(items)):
        cards = run_session(policy, _sim_user(), eligible, 2, 5, 0)
        assert sorted(c.movie_id for c in cards) == [1, 2, 3]


def test_same_eligible_set_only() -> None:
    items = _items()
    st = _state([2, 4, 6, 8], [(2, Action.SKIP)])
    for policy in (RandomPolicy(items), PopularityPolicy(items), GenrePolicy(items)):
        out = _ids(policy.next_cards(st, 10))
        assert sorted(out) == [4, 6, 8]


# ---- random --------------------------------------------------------------


def test_random_deterministic_per_seed_and_differs_across_seeds() -> None:
    p = RandomPolicy(_items())
    a = _ids(p.next_cards(_state(ALL, seed=1), 5))
    assert a == _ids(p.next_cards(_state(ALL, seed=1), 5))
    others = {tuple(_ids(p.next_cards(_state(ALL, seed=s), 5))) for s in range(2, 8)}
    assert any(o != tuple(a) for o in others)
    assert len(set(a)) == 5


def test_random_differs_across_users_and_rounds() -> None:
    p = RandomPolicy(_items())
    s1 = _state(ALL, seed=1)
    s2 = UserState(user_id=4, eligible=s1.eligible, feedback=[], seed=1)
    outs = {tuple(_ids(p.next_cards(s, 10))) for s in (s1, s2)}
    assert len(outs) == 2


# ---- popularity ----------------------------------------------------------


def test_popularity_order_and_tie_break() -> None:
    p = PopularityPolicy(_items())
    # pops: id2=9, id7=8, id3=7, id4=7, id9=6, id1=5, ...
    assert _ids(p.next_cards(_state(ALL), 6)) == [2, 7, 3, 4, 9, 1]


def test_popularity_skips_shown_and_ineligible() -> None:
    p = PopularityPolicy(_items())
    st = _state([1, 2, 3, 4], [(2, Action.LIKE)])
    assert _ids(p.next_cards(st, 10)) == [3, 4, 1]


# ---- genre ---------------------------------------------------------------


def test_genre_cold_start_equals_popularity() -> None:
    items = _items()
    g = GenrePolicy(items)
    pop = PopularityPolicy(items)
    assert _ids(g.next_cards(_state(ALL), 10)) == _ids(pop.next_cards(_state(ALL), 10))


def test_genre_like_pulls_genre_up() -> None:
    g = GenrePolicy(_items())
    st = _state([2, 3, 4, 5, 6, 7, 8, 9, 10], [(1, Action.LIKE)])  # likes A
    out = _ids(g.next_cards(st, 9))
    # A films first: id3 and id5 (score 1, by popularity), then id6 (A+B, 1/sqrt2),
    # then the zero-score rest by popularity.
    assert out == [3, 5, 6, 2, 7, 4, 9, 10, 8]


def test_genre_superstar_counts_as_a_like() -> None:
    g = GenrePolicy(_items())
    pool = [2, 3, 4, 5, 6, 7, 8, 9, 10]
    like = g.next_cards(_state(pool, [(1, Action.LIKE)]), 9)
    star = g.next_cards(_state(pool, [(1, Action.SUPERSTAR)]), 9)
    assert star == like
    assert GenreWeights(like=2.0).of(Action.SUPERSTAR) == 2.0


def test_genre_dislike_pushes_genre_down() -> None:
    g = GenrePolicy(_items())
    st = _state([2, 3, 4, 5, 6, 7, 8, 9, 10], [(1, Action.DISLIKE)])  # dislikes A
    out = _ids(g.next_cards(st, 9))
    # zero-score films by popularity, then A+B (-0.707), then pure A (-1)
    assert out == [2, 7, 4, 9, 10, 8, 6, 3, 5]


def test_genre_weights_and_ignored_actions() -> None:
    items = _items()
    # skip / seen_neutral carry no weight
    g = GenrePolicy(items)
    st = _state(ALL[1:], [(1, Action.SKIP), (5, Action.SEEN_NEUTRAL)])
    pop = PopularityPolicy(items)
    assert _ids(g.next_cards(st, 9)) == _ids(pop.next_cards(st, 9))
    # custom weights: watchlist counts, not_for_me negative
    st2 = _state([2, 3, 4, 5, 7], [(1, Action.WATCHLIST)])
    assert _ids(g.next_cards(st2, 2)) == [3, 5]
    g2 = GenrePolicy(items, GenreWeights(watchlist=0.0))
    assert _ids(g2.next_cards(st2, 5)) == _ids(
        PopularityPolicy(items).next_cards(st2, 5)
    )
    st3 = _state([3, 8, 5], [(4, Action.NOT_FOR_ME)])  # not C (id8 is C)
    assert _ids(g.next_cards(st3, 3)) == [3, 5, 8]
    assert _ids(
        GenrePolicy(items, GenreWeights(not_for_me=0.0)).next_cards(st3, 3)
    ) == [
        3,
        8,
        5,
    ]


def test_genre_ignores_feedback_not_in_index() -> None:
    g = GenrePolicy(_items())
    st = _state(ALL, [(999, Action.LIKE), (-5, Action.DISLIKE)])
    cold = _ids(g.next_cards(_state(ALL), 10))
    assert _ids(g.next_cards(st, 10)) == cold


def test_genre_score_normalised_by_genre_count() -> None:
    g = GenrePolicy(_items())
    st = _state([6, 3], [(1, Action.LIKE)])
    cards = g.next_cards(st, 2)
    assert _ids(cards) == [3, 6]
    assert cards[0].score == 1.0
    assert abs((cards[1].score or 0.0) - 1 / np.sqrt(2)) < 1e-9
