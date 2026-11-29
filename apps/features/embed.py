"""Sentence embeddings for the text block of movie features.

Text recipe per film: tagline + " " + overview + " Keywords: k1, k2, ..."
(keywords sorted by keyword_id, the suffix only when keywords exist), stripped.
Films with no text get an all-zero embedding row and ``missing_text=True``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TEXT_RECIPE = (
    "text = tagline + ' ' + overview + (' Keywords: ' + ', '.join(keyword_name "
    "sorted by keyword_id) if any keywords); stripped; '' when none of the three "
    "exist. Films are catalog films sorted by movie_id."
)
ENCODE_CHUNK = 2000


class Encoder(Protocol):
    """The part of sentence_transformers.SentenceTransformer that is used here."""

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> Any: ...

    def get_sentence_embedding_dimension(self) -> int | None: ...


def build_texts(
    catalog: pd.DataFrame, movies: pd.DataFrame, keywords: pd.DataFrame
) -> pd.DataFrame:
    """Return one text row per catalog film, sorted by movie_id.

    catalog: movie_id (the films to cover).
    movies: movie_id, overview, tagline.
    keywords: movie_id, keyword_id, keyword_name.
    """
    ids = pd.DataFrame({"movie_id": catalog["movie_id"].astype("int64")})
    ids = ids.drop_duplicates().sort_values("movie_id", ignore_index=True)

    meta = movies[["movie_id", "overview", "tagline"]].drop_duplicates("movie_id")
    frame = ids.merge(meta, on="movie_id", how="left")

    kw = keywords[["movie_id", "keyword_id", "keyword_name"]].dropna(
        subset=["keyword_name"]
    )
    kw = kw.sort_values(["movie_id", "keyword_id"], kind="stable")
    kw_text = kw.groupby("movie_id", sort=False)["keyword_name"].agg(
        lambda names: ", ".join(str(n) for n in names)
    )
    keyword_text = frame["movie_id"].map(kw_text).fillna("")

    tagline = frame["tagline"].fillna("").astype(str)
    overview = frame["overview"].fillna("").astype(str)
    keyword_part = keyword_text.map(lambda s: f" Keywords: {s}" if s else "")
    text = (tagline + " " + overview + keyword_part).str.strip()

    out = pd.DataFrame(
        {"movie_id": frame["movie_id"].astype("int64"), "text": text.astype(str)}
    )
    return out.reset_index(drop=True)


def _load_model(model_name: str) -> Encoder:
    # The Xet transfer path fails behind this container's proxy; plain HTTPS works.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    # Only the embed env ships sentence-transformers, so mypy may not see it.
    from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

    return SentenceTransformer(model_name)


def embed_texts(
    texts: list[str],
    model_name: str,
    batch_size: int,
    encoder: Encoder | None = None,
) -> np.ndarray:
    """Return an L2-normalized float32 (n x dim) matrix.

    Empty texts are not sent to the model; their rows are all zeros.
    ``encoder`` lets tests pass a stand-in; by default the named
    sentence-transformers model is loaded.
    """
    if encoder is None:
        encoder = _load_model(model_name)

    nonempty = [i for i, t in enumerate(texts) if t.strip()]
    if nonempty:
        chunks: list[np.ndarray] = []
        for start in range(0, len(nonempty), ENCODE_CHUNK):
            part = [texts[i] for i in nonempty[start : start + ENCODE_CHUNK]]
            vectors = encoder.encode(
                part,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            chunks.append(np.asarray(vectors, dtype=np.float32))
            done = min(start + ENCODE_CHUNK, len(nonempty))
            log.info("encoded %d / %d texts", done, len(nonempty))
        encoded = np.concatenate(chunks, axis=0)
        dim = int(encoded.shape[1])
    else:
        encoded = np.zeros((0, 0), dtype=np.float32)
        dim = int(encoder.get_sentence_embedding_dimension() or 0)

    out = np.zeros((len(texts), dim), dtype=np.float32)
    if nonempty:
        out[np.asarray(nonempty, dtype=np.int64)] = encoded
    return out


def _torch_threads() -> int | None:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return None
    return int(torch.get_num_threads())


def _read_catalog_version(catalog: pd.DataFrame) -> str:
    versions = sorted(catalog["catalog_version"].dropna().astype(str).unique())
    if len(versions) != 1:
        raise ValueError(f"expected one catalog_version, found {versions}")
    return versions[0]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--curated-dir", type=Path, required=True)
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    started = time.perf_counter()

    catalog = pd.read_parquet(args.catalog)
    movies = pd.read_parquet(args.curated_dir / "movies.parquet")
    keywords = pd.read_parquet(args.curated_dir / "movie_keywords.parquet")
    catalog_version = _read_catalog_version(catalog)
    log.info("catalog %s: %d films", catalog_version, catalog["movie_id"].nunique())

    frame = build_texts(catalog, movies, keywords)
    texts = frame["text"].tolist()
    missing = np.array([not t.strip() for t in texts], dtype=bool)
    log.info("texts built: %d films, %d missing text", len(texts), int(missing.sum()))

    E = embed_texts(texts, args.model, args.batch_size)
    log.info("embedding matrix %s", E.shape)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        movie_ids=frame["movie_id"].to_numpy(dtype=np.int64),
        E=E.astype(np.float32),
        missing_text=missing,
    )

    seconds = round(time.perf_counter() - started, 2)
    manifest = {
        "model": args.model,
        "dim": int(E.shape[1]),
        "n_items": int(len(frame)),
        "n_missing": int(missing.sum()),
        "catalog_version": catalog_version,
        "text_recipe": TEXT_RECIPE,
        "seconds": seconds,
        "torch_threads": _torch_threads(),
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log.info("wrote %s and %s in %.1fs", args.out, args.manifest, seconds)


if __name__ == "__main__":
    main()
