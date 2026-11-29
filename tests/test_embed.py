from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from apps.features.embed import build_texts, embed_texts


class FakeEncoder:
    """Stand-in for SentenceTransformer: returns a fixed-length vector per text."""

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> Any:
        self.calls.append(list(texts))
        out = np.array(
            [[float(len(t)), 1.0, 0.0, 2.0][: self.dim] for t in texts],
            dtype=np.float64,
        )
        if normalize_embeddings:
            out = out / np.linalg.norm(out, axis=1, keepdims=True)
        return out

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim


def _catalog(ids: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"movie_id": ids, "catalog_version": ["v1.1"] * len(ids)})


def test_build_texts_recipe_and_order() -> None:
    catalog = _catalog([30, 10, 20])
    movies = pd.DataFrame(
        {
            "movie_id": [10, 20, 30, 99],
            "overview": ["Ov ten", None, "Ov thirty", "not in catalog"],
            "tagline": ["Tag ten", "Tag twenty", None, "x"],
        }
    )
    keywords = pd.DataFrame(
        {
            "movie_id": [10, 10, 10, 30],
            "keyword_id": [7, 3, 5, 1],
            "keyword_name": ["seven", "three", None, "one"],
        }
    )
    out = build_texts(catalog, movies, keywords)
    assert out["movie_id"].tolist() == [10, 20, 30]
    assert out["text"].tolist() == [
        "Tag ten Ov ten Keywords: three, seven",
        "Tag twenty",
        "Ov thirty Keywords: one",
    ]


def test_build_texts_empty_when_nothing_exists() -> None:
    catalog = _catalog([1, 2])
    movies = pd.DataFrame({"movie_id": [1], "overview": [None], "tagline": [""]})
    keywords = pd.DataFrame({"movie_id": [], "keyword_id": [], "keyword_name": []}).astype(
        {"movie_id": "int64", "keyword_id": "int64"}
    )
    out = build_texts(catalog, movies, keywords)
    assert out["text"].tolist() == ["", ""]


def test_build_texts_keywords_only() -> None:
    catalog = _catalog([5])
    movies = pd.DataFrame({"movie_id": [5], "overview": [""], "tagline": [None]})
    keywords = pd.DataFrame(
        {"movie_id": [5, 5], "keyword_id": [9, 2], "keyword_name": ["b", "a"]}
    )
    out = build_texts(catalog, movies, keywords)
    assert out["text"].tolist() == ["Keywords: a, b"]


def test_embed_texts_zero_rows_for_empty_and_shapes() -> None:
    enc = FakeEncoder(dim=4)
    texts = ["hello", "", "   ", "a longer text"]
    E = embed_texts(texts, "unused", batch_size=2, encoder=enc)
    assert E.shape == (4, 4)
    assert E.dtype == np.float32
    assert np.all(E[1] == 0) and np.all(E[2] == 0)
    norms = np.linalg.norm(E[[0, 3]], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)
    assert enc.calls == [["hello", "a longer text"]]


def test_embed_texts_all_empty_skips_model() -> None:
    enc = FakeEncoder(dim=3)
    E = embed_texts(["", ""], "unused", batch_size=8, encoder=enc)
    assert E.shape == (2, 3)
    assert E.dtype == np.float32
    assert not np.any(E)
    assert enc.calls == []
