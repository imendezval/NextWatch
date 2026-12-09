from dataclasses import asdict

import numpy as np
import pytest
import scipy.sparse as sp  # type: ignore[import-untyped]

from apps.features.io import normalized_rows
from apps.recsys.deck.profile import (
    ProfileParams,
    TasteProfile,
    build_profile,
    interest_scores,
    latest_actions,
)
from apps.recsys.items import ItemIndex
from apps.recsys.policy import Action, UserState

L, D, W, N, S = (  # like, dislike, watchlist, not_for_me, skip
    Action.LIKE,
    Action.DISLIKE,
    Action.WATCHLIST,
    Action.NOT_FOR_ME,
    Action.SKIP,
)
NEUTRAL = Action.SEEN_NEUTRAL
STAR = Action.SUPERSTAR

# Catalog: ids 1-6 sci-fi (axis 0), 7-12 romcom (axis 1), 13-16 horror (axis 2),
# 17-20 documentary (axis 3). Small deterministic noise on the last 4 columns.
_D = 8
_AXIS = {**dict.fromkeys(range(1, 7), 0), **dict.fromkeys(range(7, 13), 1)}
_AXIS.update(dict.fromkeys(range(13, 17), 2))
_AXIS.update(dict.fromkeys(range(17, 21), 3))


def _dense() -> np.ndarray:
    rng = np.random.default_rng(7)
    X = np.zeros((20, _D))
    for i in range(20):
        X[i, _AXIS[i + 1]] = 1.0
        X[i, 4:] = np.abs(rng.normal(0.0, 0.05, 4))
    return X


def _items() -> ItemIndex:
    return ItemIndex(
        movie_ids=np.arange(1, 21, dtype=np.int64),
        popularity=np.arange(20, 0, -1, dtype=np.float64),
        release_ts=np.zeros(20, dtype=np.int64),
        genres=np.zeros((20, 1), dtype=bool),
        genre_ids=np.array([1], dtype=np.int64),
    )


def _xn() -> sp.csr_matrix:
    return normalized_rows(sp.csr_matrix(_dense()))


def _state(feedback: list[tuple[int, Action]]) -> UserState:
    return UserState(
        user_id=1,
        eligible=np.arange(1, 21, dtype=np.int64),
        feedback=feedback,
        seed=0,
    )


def _build(
    feedback: list[tuple[int, Action]],
    params: ProfileParams = ProfileParams(),
    seed: int = 0,
) -> TasteProfile:
    return build_profile(_state(feedback), _items(), _xn(), params, seed)


def _group_mean(ids: range) -> np.ndarray:
    m = np.asarray(_xn()[np.array(ids) - 1].mean(axis=0)).ravel()
    return m / np.linalg.norm(m)


def _likes(ids: range) -> list[tuple[int, Action]]:
    return [(i, L) for i in ids]


def _same(a: TasteProfile, b: TasteProfile) -> None:
    assert a.version == b.version
    for name in (
        "interests",
        "interest_mass",
        "neg_rows",
        "neg_weights",
        "neg_radii",
        "seen_rows",
    ):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


# --- roadmap Done-when -------------------------------------------------------


def test_scifi_plus_romcoms_gives_two_interests_not_one_average() -> None:
    fb = _likes(range(1, 13))
    prof = _build(fb)
    assert prof.version == "p2"
    assert prof.interests.shape == (2, _D)
    np.testing.assert_allclose(np.linalg.norm(prof.interests, axis=1), 1.0)
    np.testing.assert_allclose(prof.interest_mass, [6.0, 6.0])

    scifi, romcom = _group_mean(range(1, 7)), _group_mean(range(7, 13))
    cos = prof.interests @ np.stack([scifi, romcom]).T  # interest x group
    assert cos.max(axis=1).min() > 0.9
    assert set(cos.argmax(axis=1)) == {0, 1}  # the interests point at different groups

    # a single average (k forced to 1) sits between the groups and scores both lower
    one = _build(fb, ProfileParams(max_k=1))
    assert one.interests.shape == (1, _D)
    xn = _xn()
    for group in (range(1, 7), range(7, 13)):
        rows = np.array(group) - 1
        multi = interest_scores(prof, xn, rows).mean()
        single = interest_scores(one, xn, rows).mean()
        assert multi > 0.9
        assert single < 0.8
        assert multi - single > 0.15


# --- k rule ------------------------------------------------------------------


def test_no_likes_means_no_interests() -> None:
    prof = _build([])
    assert prof.interests.shape == (0, _D)
    assert prof.interests.dtype == np.float64
    assert prof.interest_mass.shape == (0,)
    prof = _build([(1, D), (2, NEUTRAL), (3, S)], ProfileParams(w_meh=0.0))
    assert prof.interests.shape == (0, _D)


@pytest.mark.parametrize("n_likes", [1, 4, 5, 9])
def test_few_likes_give_one_interest(n_likes: int) -> None:
    # 5 <= n_likes <= 9 -> 1 // 5 .. 9 // 5 = 1; fewer than 5 -> 0 -> at least 1
    assert _build(_likes(range(1, n_likes + 1))).interests.shape[0] == 1


def test_k_grows_with_likes_and_is_capped_by_max_k() -> None:
    fb = [(i, L) for i in range(1, 21)]  # 20 likes -> 20 // 5 = 4 clusters
    assert _build(fb).interests.shape[0] == 4
    assert _build(fb, ProfileParams(max_k=3)).interests.shape[0] == 3
    assert _build(fb, ProfileParams(likes_per_interest=2)).interests.shape[0] == 5
    assert (
        _build(fb, ProfileParams(likes_per_interest=2, max_k=9)).interests.shape[0] <= 9
    )


def test_k_never_exceeds_distinct_positive_rows() -> None:
    p = ProfileParams(likes_per_interest=1)
    prof = _build([(1, L), (1, L), (7, L)], p)  # two distinct films
    assert prof.interests.shape[0] == 2
    assert _build([(3, L), (3, L), (3, L)], p).interests.shape[0] == 1


def test_watchlist_only_user_gets_one_interest() -> None:
    prof = _build([(1, W), (2, W), (7, W)])
    assert prof.interests.shape == (1, _D)
    np.testing.assert_allclose(prof.interest_mass, [1.5])  # 3 x w_watchlist
    assert prof.seen_rows.size == 0  # a watchlist is not a seen film


def test_watchlist_weight_and_does_not_count_as_a_like_for_k() -> None:
    # 5 likes -> k = 1 even with many watchlist films; the mean is weighted
    fb: list[tuple[int, Action]] = _likes(range(1, 6)) + [(i, W) for i in range(7, 13)]
    prof = _build(fb, ProfileParams(w_watchlist=0.5))
    assert prof.interests.shape[0] == 1
    np.testing.assert_allclose(prof.interest_mass, [5 + 6 * 0.5])
    heavy = _build(fb, ProfileParams(w_watchlist=1.0)).interests[0]
    light = _build(fb, ProfileParams(w_watchlist=0.1)).interests[0]
    assert heavy[1] > prof.interests[0][1] > light[1]  # romcom axis


def test_single_interest_is_the_weighted_mean() -> None:
    prof = _build([(1, L), (2, L)])
    expected = np.asarray(_xn()[[0, 1]].sum(axis=0)).ravel()
    expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(prof.interests[0], expected, atol=1e-6)


# --- labels, skips, anchors, seen ---------------------------------------------


def test_skips_change_nothing() -> None:
    base = [(1, L), (7, L), (3, D), (4, W), (5, N), (6, NEUTRAL)]
    noisy = [
        (9, S),
        (1, L),
        (2, S),
        (7, L),
        (3, D),
        (4, W),
        (1, S),
        (5, N),
        (6, NEUTRAL),
    ]
    noisy += [(3, S)]
    _same(_build(base), _build(noisy))


def test_seen_neutral_only_goes_to_seen_rows_when_w_meh_is_zero() -> None:
    prof = _build([(2, NEUTRAL), (9, NEUTRAL)], ProfileParams(w_meh=0.0))
    assert prof.interests.shape == (0, _D)
    assert prof.neg_rows.size == 0
    np.testing.assert_array_equal(prof.seen_rows, [1, 8])  # rows are id - 1


def test_meh_joins_the_positives_with_a_tiny_weight_when_w_meh_is_positive() -> None:
    fb = [(1, L), (2, L), (9, NEUTRAL)]
    off = _build(fb, ProfileParams(w_meh=0.0))
    on = _build(fb, ProfileParams(w_meh=0.1))
    np.testing.assert_allclose(off.interest_mass, [2.0])
    np.testing.assert_allclose(on.interest_mass, [2.1])
    assert on.interests[0][1] > off.interests[0][1]  # pulled toward the romcom axis
    np.testing.assert_array_equal(on.seen_rows, off.seen_rows)  # seen either way
    # meh alone is enough for one interest, but never counts as a like for k
    only = _build([(9, NEUTRAL)], ProfileParams(w_meh=0.1))
    assert only.interests.shape == (1, _D)
    many = [(i, NEUTRAL) for i in range(1, 21)]
    assert _build(many, ProfileParams(w_meh=0.1)).interests.shape[0] == 1


def test_superstar_pulls_harder_than_a_like() -> None:
    p = ProfileParams(w_meh=0.0)
    star = _build([(1, L), (7, STAR)], p)
    like = _build([(1, L), (7, L)], p)
    np.testing.assert_allclose(star.interest_mass, [3.0])  # 1 + w_superstar
    assert star.interests[0][1] > like.interests[0][1]  # toward film 7 (romcom)
    assert star.interests[0][0] < like.interests[0][0]
    # ... and a 2x star equals two likes of the same film in the mean
    twice = _build([(1, L), (7, L), (7, STAR)], p)
    assert twice.interests.shape[0] == 1


def test_superstar_counts_for_k_like_a_like() -> None:
    fb = [(i, STAR) for i in range(1, 11)]  # 10 stars -> 10 // 5 = 2 clusters
    assert _build(fb).interests.shape[0] == 2
    mixed = [(i, L) for i in range(1, 6)] + [(i, STAR) for i in range(7, 12)]
    assert _build(mixed).interests.shape[0] == 2
    # meh and watchlist do not count
    other = (
        [(i, L) for i in range(1, 5)] + [(i, W) for i in range(7, 13)] + [(5, NEUTRAL)]
    )
    assert _build(other).interests.shape[0] == 1


def test_superstar_with_w_superstar_one_matches_likes_exactly() -> None:
    p = ProfileParams(w_superstar=1.0, w_meh=0.0)
    all_like = _likes(range(1, 13)) + [(13, D), (14, N), (15, W), (16, NEUTRAL)]
    swapped = [(m, STAR if m in (2, 4, 7, 9, 11) else a) for m, a in all_like]
    assert swapped != all_like
    _same(_build(all_like, p, seed=3), _build(swapped, p, seed=3))
    # also in the k = 1 branch
    _same(_build([(1, L), (7, L)], p), _build([(1, STAR), (7, L)], p))


def test_zero_weight_positives_do_not_break_the_profile() -> None:
    p = ProfileParams(w_superstar=0.0, w_meh=0.0)
    only_stars = _build([(1, STAR), (2, STAR)], p)
    assert only_stars.interests.shape == (0, _D)  # no mass -> no interest
    np.testing.assert_array_equal(only_stars.seen_rows, [0, 1])
    mixed = _build(_likes(range(1, 13)) + [(13, STAR), (14, STAR)], p)
    assert mixed.interests.shape[0] >= 1
    assert np.isfinite(mixed.interests).all()
    assert (mixed.interest_mass > 0).all()


def test_seen_rows_cover_like_dislike_neutral_in_feedback_order_deduplicated() -> None:
    fb = [(5, L), (9, NEUTRAL), (2, D), (7, N), (4, W), (5, L), (11, S), (3, L)]
    prof = _build(fb)
    # like 5 (last seen at index 5), neutral 9, dislike 2, like 3; not_for_me / watchlist excluded
    np.testing.assert_array_equal(prof.seen_rows, [8, 1, 4, 2])


def test_dislike_and_not_for_me_anchors_have_their_own_weight_and_radius() -> None:
    prof = _build([(3, D), (8, N), (4, D), (9, N)])
    np.testing.assert_array_equal(
        prof.neg_rows, [2, 3, 7, 8]
    )  # dislikes, then not_for_me
    np.testing.assert_allclose(prof.neg_weights, [1.0, 1.0, 0.5, 0.5])
    np.testing.assert_allclose(prof.neg_radii, [0.6, 0.6, 0.45, 0.45])
    assert prof.neg_rows.dtype == np.int64
    assert prof.neg_weights.dtype == prof.neg_radii.dtype == np.float64

    p = ProfileParams(
        w_dislike=2.0, dislike_radius=0.8, nfm_weight=0.25, nfm_radius=0.3
    )
    prof = _build([(3, D), (8, N)], p)
    np.testing.assert_allclose(prof.neg_weights, [2.0, 0.25])
    np.testing.assert_allclose(prof.neg_radii, [0.8, 0.3])


def test_max_neg_anchors_keeps_the_most_recent_negatives() -> None:
    # Order of last action: 3D 8N 4D 9N 1D 10N; the cap keeps the last four, which are
    # then listed dislikes first, not_for_me second (each in feedback order).
    fb = [(3, D), (8, N), (4, D), (9, N), (1, D), (10, N)]
    prof = _build(fb, ProfileParams(max_neg_anchors=4))
    np.testing.assert_array_equal(prof.neg_rows, [3, 0, 8, 9])
    np.testing.assert_allclose(prof.neg_weights, [1.0, 1.0, 0.5, 0.5])
    np.testing.assert_allclose(prof.neg_radii, [0.6, 0.6, 0.45, 0.45])
    # A re-rated film counts at the position of its last action; skips do not count.
    fb2 = [(3, D), (4, D), (5, D), (3, D), (6, S)]
    prof = _build(fb2, ProfileParams(max_neg_anchors=2))
    np.testing.assert_array_equal(prof.neg_rows, [4, 2])
    # A cap above the number of negatives changes nothing; positives are unaffected.
    assert _build(fb, ProfileParams(max_neg_anchors=100)).neg_rows.size == 6
    assert (
        _build([(12, L), *fb], ProfileParams(max_neg_anchors=1)).interests.shape[0] == 1
    )


def test_not_for_me_is_weaker_and_wider_than_dislike_by_default() -> None:
    p = ProfileParams()
    assert p.nfm_weight < p.w_dislike
    assert p.nfm_radius < p.dislike_radius  # lower cosine threshold = wider


def test_not_for_me_does_not_count_as_seen_or_positive() -> None:
    prof = _build([(8, N)])
    assert prof.interests.shape == (0, _D)
    assert prof.seen_rows.size == 0


def test_last_action_wins() -> None:
    prof = _build([(1, L), (2, L), (1, D)])
    np.testing.assert_array_equal(prof.neg_rows, [0])  # film 1 is now a dislike
    assert prof.interest_mass.tolist() == [1.0]  # only film 2 is positive
    np.testing.assert_array_equal(prof.seen_rows, [1, 0])  # order of last occurrence
    back = _build([(1, D), (1, L)])
    assert back.neg_rows.size == 0
    assert back.interest_mass.tolist() == [1.0]


def test_latest_actions_order_and_values() -> None:
    fb = [(1, L), (2, D), (1, N), (3, S), (2, L)]
    got = latest_actions(fb)
    assert list(got.items()) == [(1, N), (3, S), (2, L)]
    assert latest_actions([]) == {}


def test_films_outside_the_index_are_ignored() -> None:
    inside = [(1, L), (7, L), (3, D), (5, NEUTRAL)]
    outside = [
        (999, L),
        (1, L),
        (-4, D),
        (7, L),
        (3, D),
        (1000, N),
        (5, NEUTRAL),
        (2000, W),
    ]
    _same(_build(inside), _build(outside))
    only_outside = _build([(999, L), (1000, D)])
    assert only_outside.interests.shape == (0, _D)
    assert only_outside.neg_rows.size == only_outside.seen_rows.size == 0


# --- determinism ---------------------------------------------------------------


def test_build_is_deterministic() -> None:
    fb = _likes(range(1, 13)) + [(13, D), (14, N), (15, NEUTRAL)]
    _same(_build(fb), _build(fb))
    _same(_build(fb, seed=3), _build(fb, seed=3))


def test_interest_order_does_not_depend_on_kmeans_labels() -> None:
    # well-separated groups of different size: order is by descending mass
    fb = _likes(range(1, 7)) + _likes(range(7, 11)) + _likes(range(17, 21))  # 6 / 4 / 4
    ref = _build(fb, ProfileParams(likes_per_interest=4, max_k=3), seed=0)
    assert ref.interests.shape[0] == 3
    assert ref.interest_mass.tolist() == [6.0, 4.0, 4.0]
    for seed in range(1, 6):
        other = _build(fb, ProfileParams(likes_per_interest=4, max_k=3), seed=seed)
        np.testing.assert_allclose(other.interests, ref.interests, atol=1e-9)
        np.testing.assert_allclose(other.interest_mass, ref.interest_mass)


def test_feedback_order_does_not_change_the_interests() -> None:
    fb = _likes(range(1, 13))
    shuffled = [fb[i] for i in np.random.default_rng(5).permutation(len(fb))]
    a, b = _build(fb), _build(shuffled)
    np.testing.assert_array_equal(a.interests, b.interests)
    np.testing.assert_array_equal(a.interest_mass, b.interest_mass)


# --- params --------------------------------------------------------------------


def test_from_cfg_round_trips_the_defaults() -> None:
    defaults = ProfileParams()
    assert ProfileParams.from_cfg(asdict(defaults)) == defaults
    assert ProfileParams.from_cfg({}) == defaults
    assert defaults.version == "p2"
    assert (defaults.w_superstar, defaults.w_meh) == (2.0, 0.1)
    custom = ProfileParams.from_cfg({"version": "p2", "max_k": 3, "nfm_radius": 0.4})
    assert (custom.version, custom.max_k, custom.nfm_radius) == ("p2", 3, 0.4)
    assert custom.likes_per_interest == 5
    assert defaults.max_neg_anchors == 100
    assert ProfileParams.from_cfg({"max_neg_anchors": 7}).max_neg_anchors == 7


def test_from_cfg_unknown_key_raises() -> None:
    with pytest.raises(ValueError, match="max_kk"):
        ProfileParams.from_cfg({"max_kk": 3})


@pytest.mark.parametrize(
    "bad",
    [
        {"max_k": 0},
        {"likes_per_interest": 0},
        {"max_k": 2.5},
        {"max_k": True},
        {"max_neg_anchors": 0},
        {"max_neg_anchors": 1.5},
        {"w_watchlist": -0.1},
        {"w_superstar": -0.1},
        {"w_meh": -1},
        {"w_meh": "tiny"},
        {"w_superstar": True},
        {"w_dislike": -1},
        {"nfm_weight": -0.5},
        {"dislike_radius": 0.0},
        {"dislike_radius": 1.5},
        {"nfm_radius": -0.2},
        {"nfm_radius": "wide"},
        {"version": ""},
    ],
)
def test_from_cfg_validates_ranges(bad: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        ProfileParams.from_cfg(bad)


# --- interest_scores -------------------------------------------------------------


def test_interest_scores_zero_without_interests() -> None:
    prof = _build([(3, D)])
    out = interest_scores(prof, _xn(), np.array([0, 5, 9]))
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, np.zeros(3))
    assert interest_scores(prof, _xn(), np.empty(0, dtype=np.int64)).shape == (0,)


def test_interest_scores_is_max_cosine_over_interests() -> None:
    prof = _build(_likes(range(1, 13)))
    xn = _xn()
    rows = np.array([0, 3, 6, 11, 12, 16, 5])
    got = interest_scores(prof, xn, rows)
    assert got.dtype == np.float64 and got.shape == (len(rows),)
    expected = (xn[rows].toarray().astype(np.float64) @ prof.interests.T).max(axis=1)
    np.testing.assert_allclose(got, expected, atol=1e-6)
    # liked films score high, an unrelated genre scores near zero
    assert got[0] > 0.9 and got[2] > 0.9
    assert got[5] < 0.2
    # scoring a large row set (full-catalog path) agrees with the sliced path
    full = interest_scores(prof, xn, np.arange(20))
    np.testing.assert_allclose(full[rows], got, atol=1e-6)
