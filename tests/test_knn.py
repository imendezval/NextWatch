import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp  # type: ignore[import-untyped]

from apps.eval import similar
from apps.eval.simulator import SimUser, rank_for_user, run_session
from apps.features.io import ItemVectors, normalized_rows
from apps.recsys.baselines import PopularityPolicy
from apps.recsys.items import ItemIndex
from apps.recsys.knn import KnnPolicy, KnnWeights, similar_items
from apps.recsys.policy import Action, UserState

_DENSE = np.array(
    [
        [1, 0, 0],  # f1 axis 0
        [1, 0.2, 0],  # f2 close to f1
        [0, 1, 0],  # f3 axis 1
        [0, 1, 0.1],  # f4 close to f3
        [1, 1, 0],  # f5 between axes 0 and 1
        [0, 0, 1],  # f6 axis 2, orthogonal to everything else
    ],
    dtype=np.float32,
)


def _items() -> ItemIndex:
    return ItemIndex(
        movie_ids=np.arange(1, 7, dtype=np.int64),
        popularity=np.array([1.0, 6.0, 5.0, 4.0, 3.0, 2.0]),
        release_ts=np.zeros(6, dtype=np.int64),
        genres=np.zeros((6, 1), dtype=bool),
        genre_ids=np.array([1], dtype=np.int64),
    )


def _vectors(ids: np.ndarray | None = None) -> ItemVectors:
    return ItemVectors(
        movie_ids=np.arange(1, 7, dtype=np.int64) if ids is None else ids,
        X=sp.csr_matrix(_DENSE),
        blocks={"text": slice(0, 3)},
        missing={"text": np.zeros(6, dtype=bool)},
        weights={"text": 1.0},
    )


def _state(feedback: list[tuple[int, Action]]) -> UserState:
    return UserState(
        user_id=1,
        eligible=np.arange(1, 7, dtype=np.int64),
        feedback=feedback,
        seed=0,
    )


def _ids(cards) -> list[int]:  # type: ignore[no-untyped-def]
    return [c.movie_id for c in cards]


def test_like_centroid_order() -> None:
    p = KnnPolicy(_items(), _vectors())
    cards = p.next_cards(_state([(1, Action.LIKE)]), 10)
    # cosine to f1: f2 ~0.98, f5 ~0.71, the rest 0 and ordered by popularity
    assert _ids(cards) == [2, 5, 3, 4, 6]
    assert all(c.source == "knn-tfidf" for c in cards)
    assert cards[0].score == pytest.approx(1 / np.sqrt(1.04), abs=1e-5)
    assert cards[1].score == pytest.approx(1 / np.sqrt(2), abs=1e-5)


def test_superstar_is_weighted_like_a_like() -> None:
    items, vec = _items(), _vectors()
    fbs: list[list[tuple[int, Action]]] = [
        [(1, Action.LIKE)],
        [(1, Action.LIKE), (3, Action.WATCHLIST)],
    ]
    for fb in fbs:
        star: list[tuple[int, Action]] = [
            (m, Action.SUPERSTAR if a == Action.LIKE else a) for m, a in fb
        ]
        want = KnnPolicy(items, vec).next_cards(_state(fb), 10)
        got = KnnPolicy(items, vec).next_cards(_state(star), 10)
        assert got == want
    assert KnnWeights().of(Action.SUPERSTAR) == KnnWeights().of(Action.LIKE)
    assert KnnWeights(like=3.0).of(Action.SUPERSTAR) == 3.0


def test_two_likes_centroid() -> None:
    p = KnnPolicy(_items(), _vectors())
    cards = p.next_cards(_state([(1, Action.LIKE), (3, Action.LIKE)]), 10)
    # profile is axes 0 and 1 equally: f5 matches best
    assert _ids(cards)[0] == 5
    assert set(_ids(cards)[1:3]) == {2, 4}


def test_watchlist_weight() -> None:
    items, vec = _items(), _vectors()
    fb = [(1, Action.LIKE), (3, Action.WATCHLIST)]
    half = _ids(KnnPolicy(items, vec).next_cards(_state(fb), 10))
    # axis 0 weight 1, axis 1 weight 0.5: f2 (axis 0) beats f4 (axis 1)
    assert half.index(2) < half.index(4)
    heavy = KnnPolicy(items, vec, KnnWeights(like=1.0, watchlist=2.0))
    h = _ids(heavy.next_cards(_state(fb), 10))
    assert h.index(4) < h.index(2)
    zero = KnnPolicy(items, vec, KnnWeights(like=1.0, watchlist=0.0))
    only_like = KnnPolicy(items, vec).next_cards(_state(fb[:1]), 10)
    # f3 is shown in the first state, so compare after dropping it
    z = _ids(zero.next_cards(_state(fb), 10))
    assert z == [m for m in _ids(only_like) if m != 3]


def test_negative_and_neutral_feedback_ignored() -> None:
    p = KnnPolicy(_items(), _vectors())
    base = _ids(p.next_cards(_state([(1, Action.LIKE)]), 10))
    noisy = [
        (1, Action.LIKE),
        (3, Action.DISLIKE),
        (4, Action.NOT_FOR_ME),
        (6, Action.SEEN_NEUTRAL),
    ]
    out = _ids(p.next_cards(_state(noisy), 10))
    # the disliked axis does not push anything down: remaining order is unchanged
    assert out == [m for m in base if m in {2, 5}]
    # only negative feedback: nothing positive to centre on -> cold start
    neg = p.next_cards(_state([(3, Action.DISLIKE)]), 10)
    assert all(c.source == "knn-tfidf:cold" for c in neg)


def test_cold_start_equals_popularity() -> None:
    items = _items()
    p = KnnPolicy(items, _vectors())
    st = _state([(2, Action.SKIP)])
    cold = p.next_cards(st, 10)
    pop = PopularityPolicy(items).next_cards(st, 10)
    assert _ids(cold) == _ids(pop)
    assert [c.score for c in cold] == [c.score for c in pop]
    assert all(c.source == "knn-tfidf:cold" for c in cold)
    assert _ids(p.next_cards(_state([]), 3)) == [2, 3, 4]


def test_contract_via_simulator() -> None:
    p = KnnPolicy(_items(), _vectors())
    eligible = np.arange(1, 7, dtype=np.int64)
    user = SimUser(
        user_id=3, cutoff_ts=100, pre={1: 5.0, 3: 1.0}, post=frozenset({2, 5})
    )
    cards = run_session(p, user, eligible, batch_size=2, n_rounds=3, seed=1)
    ids = [c.movie_id for c in cards]
    assert len(ids) == 6 and len(set(ids)) == 6
    ranked = rank_for_user(p, user, eligible, 3, seed=1)
    assert ranked[0] == 2 and not set(ranked) & {1, 3}


def test_misaligned_movie_ids_raise() -> None:
    bad = np.array([1, 2, 3, 4, 5, 7], dtype=np.int64)
    with pytest.raises(ValueError):
        KnnPolicy(_items(), _vectors(bad))


def test_similar_items_excludes_self() -> None:
    items = _items()
    Xn = normalized_rows(_vectors().X)
    nb = similar_items(Xn, items, 1, 3)
    assert [m for m, _ in nb] == [2, 5, 3]
    assert nb[0][1] == pytest.approx(1 / np.sqrt(1.04), abs=1e-6)
    assert len(similar_items(Xn, items, 1, 99)) == 5
    with pytest.raises(KeyError):
        similar_items(Xn, items, 999, 3)


def test_similar_cli_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ids = np.arange(1, 7, dtype=np.int64)
    X = sp.csr_matrix(_DENSE)
    np.savez(
        tmp_path / "v.npz",
        movie_ids=ids,
        data=X.data,
        indices=X.indices,
        indptr=X.indptr,
        shape=np.array(X.shape),
        missing_text=np.zeros(6, dtype=bool),
    )
    manifest = {
        "blocks": [{"name": "text", "offset": 0, "dim": 3}],
        "weights": {"text": 1.0},
    }
    (tmp_path / "m.json").write_text(json.dumps(manifest))
    pd.DataFrame(
        {
            "movie_id": ids,
            "title": ["The Godfather", "Frozen", "A", "B", "C", "D"],
            "release_date": [
                "1972-03-14",
                "2013-11-20",
                "2000-01-01",
                "2001-01-01",
                "2002-01-01",
                "2003-01-01",
            ],
            "popularity": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    ).to_parquet(tmp_path / "movies.parquet")
    pd.DataFrame({"movie_id": ids}).to_parquet(tmp_path / "catalog.parquet")
    out = tmp_path / "out.md"
    monkeypatch.setattr(
        "sys.argv",
        [
            "similar",
            "--vectors",
            str(tmp_path / "v.npz"),
            "--manifest",
            str(tmp_path / "m.json"),
            "--movies",
            str(tmp_path / "movies.parquet"),
            "--catalog",
            str(tmp_path / "catalog.parquet"),
            "--k",
            "2",
            "--out",
            str(out),
        ],
    )
    similar.main()
    lines = out.read_text().strip().splitlines()
    assert len(lines) == 2 + len(similar.CHECK_TITLES)
    godfather = next(ln for ln in lines if ln.startswith("| The Godfather"))
    assert "Frozen (2013)" in godfather
    toy = next(ln for ln in lines if ln.startswith("| Toy Story"))
    assert "[not in catalog]" in toy
