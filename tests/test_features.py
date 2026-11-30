import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp  # type: ignore[import-untyped]

from apps.features.build import (
    BLOCKS,
    build,
    build_blocks,
    collection_block,
    params_hash,
    text_block,
    write_outputs,
)
from apps.features.io import (
    ItemVectors,
    load_item_vectors,
    normalized_rows,
    replace_block,
)

FIX = Path(__file__).parent / "fixtures" / "M3.1"
TABLES = (
    "movies",
    "movie_genres",
    "movie_keywords",
    "movie_cast",
    "movie_crew",
    "movie_countries",
    "movie_collection",
)


def _tables() -> dict[str, pd.DataFrame]:
    return {t: pd.read_csv(FIX / f"{t}.csv") for t in TABLES}


def _params() -> dict[str, Any]:
    return json.loads((FIX / "params.json").read_text())


def _ids(tables: dict[str, pd.DataFrame]) -> np.ndarray:
    return np.sort(tables["movies"]["movie_id"].to_numpy(dtype=np.int64))


def _row(ids: np.ndarray, movie_id: int) -> int:
    return int(np.flatnonzero(ids == movie_id)[0])


def _written(tmp_path: Path, params: dict[str, Any] | None = None) -> tuple[Path, Path]:
    t = _tables()
    payload, manifest = build(_ids(t), t, params or _params(), "vtest")
    write_outputs(tmp_path, payload, manifest)
    return tmp_path / "item_vectors.npz", tmp_path / "manifest.json"


def _cos(X: sp.csr_matrix, a: int, b: int) -> float:
    Xn = normalized_rows(X)
    return float((Xn[a] @ Xn[b].T).toarray()[0, 0])


def test_block_shapes_and_unit_norm() -> None:
    t = _tables()
    ids = _ids(t)
    blocks = build_blocks(ids, t, _params())
    assert tuple(blocks) == BLOCKS
    for name, (M, missing) in blocks.items():
        assert M.shape[0] == len(ids), name
        assert M.dtype == np.float32, name
        assert missing.dtype == bool and missing.shape == (len(ids),), name
        norms = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
        np.testing.assert_allclose(norms[~missing], 1.0, rtol=1e-5, err_msg=name)
        assert (norms[missing] == 0).all(), name
    dims = {n: b[0].shape[1] for n, b in blocks.items()}
    assert dims["genre"] == 11  # distinct genre ids in the fixture
    assert dims["era"] == 22  # 11 decades one-hot + 11 smoothed
    assert dims["runtime"] == 10  # 9 edges -> 10 bins
    assert dims["pop"] == 9  # 3 features x 3 bins


def test_missing_overview_gives_zero_text_row_and_flag() -> None:
    t = _tables()
    ids = _ids(t)
    M, missing = text_block(ids, t["movies"], t["movie_keywords"], _params()["text"])
    r = _row(ids, 10)  # no overview, tagline or keywords
    assert missing[r] and M[r].nnz == 0
    assert missing.sum() == 1


def test_keyword_tokens_survive_tokenization() -> None:
    t = _tables()
    ids = _ids(t)
    movies = t["movies"].copy()
    movies["overview"] = ""
    movies["tagline"] = ""
    M, missing = text_block(ids, movies, t["movie_keywords"], _params()["text"])
    # only keywords left: films with keywords still get a text vector
    assert not missing[_row(ids, 1)]
    assert M.shape[1] > 0
    assert missing[_row(ids, 10)] and missing[_row(ids, 11)]
    # films sharing the same keywords are identical
    assert _cos(M, _row(ids, 1), _row(ids, 2)) == pytest.approx(1.0, abs=1e-5)


def test_missing_people_runtime_collection_and_others() -> None:
    t = _tables()
    ids = _ids(t)
    blocks = build_blocks(ids, t, _params())
    r11, r10 = _row(ids, 11), _row(ids, 10)
    for name in ("people", "runtime", "era", "genre", "origin", "collection"):
        assert blocks[name][1][r11], name
        assert blocks[name][0][r11].nnz == 0, name
    assert not blocks["text"][1][r11]  # it has an overview
    assert not blocks["pop"][1][r11]
    assert blocks["people"][1][r10]  # no crew or cast for film 10
    assert not blocks["runtime"][1][r10]
    # top-5 cast: film 1 has an actor at cast_order 9 who must not count
    assert not blocks["people"][1][_row(ids, 1)]


def test_zero_runtime_is_missing() -> None:
    t = _tables()
    movies = t["movies"].copy()
    movies.loc[movies["movie_id"] == 4, "runtime"] = 0
    blocks = build_blocks(_ids(t), {**t, "movies": movies}, _params())
    assert blocks["runtime"][1][_row(_ids(t), 4)]


def test_collection_one_hot_only_for_collections_with_two_films() -> None:
    t = _tables()
    ids = _ids(t)
    M, missing = collection_block(ids, t["movie_collection"], {"min_films": 2})
    assert M.shape[1] == 2  # collections 900 and 901; 902 has one film
    assert missing[_row(ids, 12)]  # singleton collection
    assert missing[_row(ids, 6)]  # no collection
    assert M[_row(ids, 1)].nnz == 1
    assert _cos(M, _row(ids, 1), _row(ids, 3)) == pytest.approx(1.0)
    assert _cos(M, _row(ids, 1), _row(ids, 4)) == 0.0
    assert missing.sum() == len(ids) - 5


def test_weighted_dot_equals_weighted_sum_of_block_cosines(tmp_path: Path) -> None:
    npz, man = _written(tmp_path)
    w = {"text": 1.0, "genre": 0.6, "people": 0.8, "era": 0.3, "runtime": 0.1,
         "origin": 0.3, "collection": 0.4, "pop": 0.1}  # fmt: skip
    iv = load_item_vectors(npz, man)
    raw = load_item_vectors(npz, man, weights={k: 1.0 for k in w})
    ids = iv.movie_ids
    for a, b in [(1, 2), (1, 4), (6, 7), (8, 9), (3, 12)]:
        ra, rb = _row(ids, a), _row(ids, b)
        dot = float((iv.X[ra] @ iv.X[rb].T).toarray()[0, 0])
        expected = sum(
            w[n] * _cos(sp.csr_matrix(raw.X[:, sl]), ra, rb)
            for n, sl in raw.blocks.items()
        )
        assert dot == pytest.approx(expected, abs=1e-5)


def test_weight_override_and_zero_removes_block(tmp_path: Path) -> None:
    npz, man = _written(tmp_path)
    full = load_item_vectors(npz, man)
    iv = load_item_vectors(npz, man, weights={"pop": 0.0, "text": 2.0})
    assert (
        "pop" not in iv.blocks and "pop" not in iv.weights and "pop" not in iv.missing
    )
    assert iv.X.shape[1] == full.X.shape[1] - (
        full.blocks["pop"].stop - full.blocks["pop"].start
    )
    assert iv.weights["text"] == 2.0
    assert iv.blocks["text"] == slice(0, full.blocks["text"].stop)
    np.testing.assert_allclose(
        iv.X[:, iv.blocks["text"]].toarray(),
        full.X[:, full.blocks["text"]].toarray() * np.sqrt(2.0),
        rtol=1e-5,
    )
    with pytest.raises(KeyError):
        load_item_vectors(npz, man, weights={"nope": 1.0})


def test_replace_block(tmp_path: Path) -> None:
    npz, man = _written(tmp_path)
    iv = load_item_vectors(npz, man)
    n = len(iv.movie_ids)
    M = np.random.default_rng(0).normal(size=(n, 4))
    out = replace_block(iv, "genre", M)
    assert isinstance(out, ItemVectors)
    assert (
        out.X.shape[1]
        == iv.X.shape[1] - (iv.blocks["genre"].stop - iv.blocks["genre"].start) + 4
    )
    assert out.blocks["genre"] == slice(
        iv.blocks["genre"].start, iv.blocks["genre"].start + 4
    )
    assert out.blocks["people"].start == out.blocks["genre"].stop  # offsets recomputed
    assert out.weights == iv.weights
    row_norm = np.linalg.norm(out.X[:, out.blocks["genre"]].toarray(), axis=1)
    np.testing.assert_allclose(row_norm, np.sqrt(iv.weights["genre"]), rtol=1e-5)
    # other blocks untouched
    np.testing.assert_array_equal(
        out.X[:, out.blocks["text"]].toarray(), iv.X[:, iv.blocks["text"]].toarray()
    )
    with pytest.raises(ValueError):
        replace_block(iv, "genre", M[:-1])
    with pytest.raises(KeyError):
        replace_block(load_item_vectors(npz, man, weights={"genre": 0.0}), "genre", M)


def test_normalized_rows_keeps_zero_rows() -> None:
    X = sp.csr_matrix(np.array([[3.0, 4.0], [0.0, 0.0], [0.0, 2.0]], dtype=np.float32))
    out = normalized_rows(X).toarray()
    np.testing.assert_allclose(out, [[0.6, 0.8], [0.0, 0.0], [0.0, 1.0]], rtol=1e-6)


def test_params_hash_changes_with_params(tmp_path: Path) -> None:
    p = _params()
    q = json.loads(json.dumps(p))
    assert params_hash(p) == params_hash(q)
    q["era"]["sigma_years"] = 9
    assert params_hash(p) != params_hash(q)
    _, man = _written(tmp_path / "a")
    _, man2 = _written(tmp_path / "b", q)
    m1, m2 = (json.loads(m.read_text()) for m in (man, man2))
    assert (
        m1["params_hash"] == params_hash(p) and m1["params_hash"] != m2["params_hash"]
    )
    assert m1["n_items"] == 12 and m1["catalog_version"] == "vtest"
    assert [b["name"] for b in m1["blocks"]] == list(BLOCKS)
    assert m1["blocks"][1]["offset"] == m1["blocks"][0]["dim"]


def test_golden_top3_neighbours(tmp_path: Path) -> None:
    npz, man = _written(tmp_path)
    iv = load_item_vectors(npz, man)
    Xn = normalized_rows(iv.X)
    sim = (Xn @ Xn.T).toarray()
    np.fill_diagonal(sim, -np.inf)
    got = {
        str(int(m)): [
            int(iv.movie_ids[j]) for j in np.argsort(-sim[i], kind="stable")[:3]
        ]
        for i, m in enumerate(iv.movie_ids)
    }
    expected = json.loads((FIX / "expected_neighbours.json").read_text())
    assert got == expected
