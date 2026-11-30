"""Build item feature vectors from TMDB metadata (no user data).

Each block builder returns an (n_items x d) float32 CSR matrix with L2-normalized
rows plus a bool `missing` array. A missing row is all zero with missing=True.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]
from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[import-untyped]

from apps.features.io import normalized_rows

BLOCKS = ("text", "genre", "people", "era", "runtime", "origin", "collection", "pop")
WRITER_JOBS = ("Screenplay", "Writer", "Story", "Novel", "Author")
COMPOSER_JOB = "Original Music Composer"
FIRST_DECADE = 1920
LAST_DECADE = 2020

Block = tuple[sp.csr_matrix, np.ndarray]


def _finish(X: Any, n: int, d: int | None = None) -> Block:
    """L2-normalize rows of X and flag all-zero rows as missing."""
    X = sp.csr_matrix(X, dtype=np.float32)
    if d is not None and X.shape != (n, d):
        raise ValueError(f"block shape {X.shape} != {(n, d)}")
    X = normalized_rows(X)
    X.eliminate_zeros()
    missing = np.diff(X.indptr) == 0
    return X, missing


def _indicator(rows: np.ndarray, cols: np.ndarray, n: int, d: int) -> sp.csr_matrix:
    """n x d 0/1 matrix with ones at (rows, cols); duplicates collapse."""
    M = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, d)
    )
    M.data[:] = 1.0
    return M


def _row_of(ids: np.ndarray, movie_ids: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Row positions of movie_ids in the sorted `ids`, and a mask of those found."""
    arr = movie_ids.to_numpy(dtype=np.int64)
    pos = np.minimum(np.searchsorted(ids, arr), len(ids) - 1)
    ok = ids[pos] == arr if len(ids) else np.zeros(len(arr), dtype=bool)
    return pos[ok], ok


def _tfidf(docs: list[str], **kw: Any) -> sp.csr_matrix:
    """TF-IDF of docs; an empty vocabulary gives an (n x 0) matrix."""
    try:
        return sp.csr_matrix(
            TfidfVectorizer(dtype=np.float32, **kw).fit_transform(docs)
        )
    except ValueError:  # no terms survive min_df/max_df
        return sp.csr_matrix((len(docs), 0), dtype=np.float32)


def _join_tokens(ids: np.ndarray, movie_ids: pd.Series, tokens: pd.Series) -> list[str]:
    """One space-joined token string per catalog row."""
    rows, ok = _row_of(ids, movie_ids)
    tok = tokens.to_numpy()[ok]
    docs: list[list[str]] = [[] for _ in range(len(ids))]
    for r, t in zip(rows.tolist(), tok.tolist(), strict=True):
        docs[r].append(t)
    return [" ".join(d) for d in docs]


def text_block(
    ids: np.ndarray, movies: pd.DataFrame, keywords: pd.DataFrame, p: dict[str, Any]
) -> Block:
    """TF-IDF over tagline + overview words + keyword tokens `kw<keyword_id>`."""
    m = movies.drop_duplicates("movie_id").set_index("movie_id").reindex(ids)
    kw = _join_tokens(
        ids, keywords["movie_id"], "kw" + keywords["keyword_id"].astype(str)
    )
    prose = (
        m["tagline"].fillna("").astype(str) + " " + m["overview"].fillna("").astype(str)
    )
    docs = [f"{a} {b}".strip() for a, b in zip(prose.tolist(), kw, strict=True)]
    X = _tfidf(
        docs,
        stop_words="english",
        sublinear_tf=True,
        max_features=int(p["max_features"]),
        min_df=int(p["min_df"]),
        max_df=float(p["max_df"]),
    )
    return _finish(X, len(ids))


def genre_block(ids: np.ndarray, genres: pd.DataFrame) -> Block:
    """Multi-hot over genre_ids."""
    gids = np.sort(genres["genre_id"].unique().astype(np.int64))
    rows, ok = _row_of(ids, genres["movie_id"])
    cols = np.searchsorted(gids, genres["genre_id"].to_numpy(dtype=np.int64)[ok])
    return _finish(_indicator(rows, cols, len(ids), len(gids)), len(ids), len(gids))


def people_block(
    ids: np.ndarray, cast: pd.DataFrame, crew: pd.DataFrame, p: dict[str, Any]
) -> Block:
    """TF-IDF over dir/wri/cast/comp person tokens."""
    top = cast[cast["cast_order"] < int(p["top_cast"])]
    job = crew["job"]
    parts = [
        (crew[job == "Director"], "dir"),
        (crew[job.isin(WRITER_JOBS)], "wri"),
        (crew[job == COMPOSER_JOB], "comp"),
        (top, "cast"),
    ]
    movie = pd.concat([d["movie_id"] for d, _ in parts], ignore_index=True)
    tokens = pd.concat(
        [pfx + d["person_id"].astype(str) for d, pfx in parts], ignore_index=True
    )
    docs = _join_tokens(ids, movie, tokens)
    X = _tfidf(
        docs,
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,
        min_df=int(p["min_df"]),
    )
    return _finish(X, len(ids))


def _years(ids: np.ndarray, movies: pd.DataFrame) -> np.ndarray:
    """Release year per catalog row as float, NaN when missing or invalid."""
    m = movies.drop_duplicates("movie_id").set_index("movie_id").reindex(ids)
    dates = pd.to_datetime(m["release_date"], errors="coerce", utc=True)
    return dates.dt.year.to_numpy(dtype=np.float64, na_value=np.nan)


def era_block(ids: np.ndarray, movies: pd.DataFrame, p: dict[str, Any]) -> Block:
    """Decade one-hot concatenated with Gaussian-smoothed year, then L2."""
    n = len(ids)
    centres = np.arange(FIRST_DECADE, LAST_DECADE + 1, 10) + 5.0
    d = len(centres)
    year = _years(ids, movies)
    valid = np.isfinite(year)
    y = np.where(valid, year, centres[0])
    dec = np.clip(((y - FIRST_DECADE) // 10).astype(np.int64), 0, d - 1)
    onehot = np.zeros((n, d), dtype=np.float32)
    onehot[np.arange(n), dec] = 1.0
    sigma = float(p["sigma_years"])
    rbf = np.exp(-((y[:, None] - centres[None, :]) ** 2) / (2 * sigma**2))
    X = np.hstack([onehot, rbf.astype(np.float32)])
    X[~valid] = 0.0
    return _finish(X, n, 2 * d)


def runtime_block(ids: np.ndarray, movies: pd.DataFrame, p: dict[str, Any]) -> Block:
    """One-hot runtime bins; the last bin is open-ended."""
    m = movies.drop_duplicates("movie_id").set_index("movie_id").reindex(ids)
    rt = m["runtime"].to_numpy(dtype=np.float64, na_value=np.nan)
    edges = np.asarray(p["edges"], dtype=np.float64)
    valid = np.isfinite(rt) & (rt > 0)
    rows = np.flatnonzero(valid)
    cols = np.searchsorted(edges, rt[valid], side="right")
    return _finish(
        _indicator(rows, cols, len(ids), len(edges) + 1), len(ids), len(edges) + 1
    )


def _folded_columns(values: pd.Series, min_count: int) -> tuple[list[str], np.ndarray]:
    """Kept values (>= min_count catalog films), plus per-row column index
    (kept value or the trailing `other` column)."""
    counts = values.value_counts()
    kept = sorted(counts[counts >= min_count].index.tolist())
    pos = {v: i for i, v in enumerate(kept)}
    cols = values.map(lambda v: pos.get(v, len(kept))).to_numpy(dtype=np.int64)
    return kept, cols


def origin_block(
    ids: np.ndarray, movies: pd.DataFrame, countries: pd.DataFrame, p: dict[str, Any]
) -> Block:
    """Original language one-hot + countries multi-hot, rare values -> `other`."""
    n = len(ids)
    min_count = int(p["min_count"])
    m = movies.drop_duplicates("movie_id").set_index("movie_id").reindex(ids)
    lang = m["original_language"].astype("object")
    has_lang = lang.notna() & (lang.astype(str) != "")
    lang_rows = np.flatnonzero(has_lang.to_numpy())
    kept_l, lang_cols = _folded_columns(lang[has_lang].astype(str), min_count)
    L = _indicator(lang_rows, lang_cols, n, len(kept_l) + 1)

    c = countries.dropna(subset=["iso_3166_1"])
    rows, ok = _row_of(ids, c["movie_id"])
    iso = c["iso_3166_1"].astype(str)[ok]
    # Rarity is judged on catalog films only (one count per film and country).
    seen = pd.DataFrame({"r": rows, "iso": iso.to_numpy()}).drop_duplicates()
    kept_c, cc = _folded_columns(seen["iso"], min_count)
    C = _indicator(seen["r"].to_numpy(), cc, n, len(kept_c) + 1)
    return _finish(sp.hstack([L, C], format="csr"), n)


def collection_block(
    ids: np.ndarray, collection: pd.DataFrame, p: dict[str, Any]
) -> Block:
    """One-hot per collection with at least `min_films` catalog films."""
    rows, ok = _row_of(ids, collection["movie_id"])
    cid = collection["collection_id"].to_numpy(dtype=np.int64)[ok]
    pair = pd.DataFrame({"r": rows, "c": cid}).drop_duplicates()
    counts = pair["c"].value_counts()
    kept = np.sort(counts[counts >= int(p["min_films"])].index.to_numpy())
    pair = pair[pair["c"].isin(kept)]
    cols = np.searchsorted(kept, pair["c"].to_numpy())
    return _finish(
        _indicator(pair["r"].to_numpy(), cols, len(ids), len(kept)),
        len(ids),
        len(kept),
    )


def pop_block(ids: np.ndarray, movies: pd.DataFrame, p: dict[str, Any]) -> Block:
    """Quantile-bin one-hots of log1p(popularity), log1p(vote_count), vote_average."""
    n = len(ids)
    nb = int(p["n_bins"])
    m = movies.drop_duplicates("movie_id").set_index("movie_id").reindex(ids)
    feats = [
        np.log1p(m["popularity"].to_numpy(dtype=np.float64, na_value=np.nan)),
        np.log1p(m["vote_count"].to_numpy(dtype=np.float64, na_value=np.nan)),
        m["vote_average"].to_numpy(dtype=np.float64, na_value=np.nan),
    ]
    valid = np.all([np.isfinite(f) for f in feats], axis=0)
    rows = np.flatnonzero(valid)
    mats = []
    for f in feats:
        edges = np.quantile(f[valid], np.arange(1, nb) / nb) if valid.any() else []
        cols = np.searchsorted(np.asarray(edges), f[valid], side="right")
        mats.append(_indicator(rows, cols, n, nb))
    return _finish(sp.hstack(mats, format="csr"), n, 3 * nb)


def build_blocks(
    ids: np.ndarray, tables: dict[str, pd.DataFrame], params: dict[str, Any]
) -> dict[str, Block]:
    """All blocks, in BLOCKS order, for the catalog rows `ids` (sorted)."""
    return {
        "text": text_block(
            ids, tables["movies"], tables["movie_keywords"], params["text"]
        ),
        "genre": genre_block(ids, tables["movie_genres"]),
        "people": people_block(
            ids, tables["movie_cast"], tables["movie_crew"], params["people"]
        ),
        "era": era_block(ids, tables["movies"], params["era"]),
        "runtime": runtime_block(ids, tables["movies"], params["runtime"]),
        "origin": origin_block(
            ids, tables["movies"], tables["movie_countries"], params["origin"]
        ),
        "collection": collection_block(
            ids, tables["movie_collection"], params["collection"]
        ),
        "pop": pop_block(ids, tables["movies"], params["pop"]),
    }


def params_hash(params: dict[str, Any]) -> str:
    """sha256 of the json-dumped `features` params with sorted keys."""
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()


def build(
    ids: np.ndarray,
    tables: dict[str, pd.DataFrame],
    params: dict[str, Any],
    catalog_version: str = "unknown",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build the npz payload and the manifest for catalog rows `ids`."""
    t0 = time.perf_counter()
    ids = np.asarray(ids, dtype=np.int64)
    if len(ids) > 1 and not (np.diff(ids) > 0).all():
        raise ValueError("ids must be sorted and unique")
    blocks = build_blocks(ids, tables, params)
    X = sp.csr_matrix(
        sp.hstack([b[0] for b in blocks.values()], format="csr", dtype=np.float32)
    )
    payload: dict[str, np.ndarray] = {
        "data": X.data,
        "indices": X.indices,
        "indptr": X.indptr,
        "shape": np.asarray(X.shape, dtype=np.int64),
        "movie_ids": ids,
    }
    info = []
    offset = 0
    for name, (M, missing) in blocks.items():
        payload[f"missing_{name}"] = missing
        info.append(
            {
                "name": name,
                "offset": offset,
                "dim": int(M.shape[1]),
                "n_missing": int(missing.sum()),
            }
        )
        offset += int(M.shape[1])
    manifest = {
        "feature_version": params["version"],
        "catalog_version": catalog_version,
        "n_items": int(len(ids)),
        "params_hash": params_hash(params),
        "blocks": info,
        "weights": {k: float(v) for k, v in params["weights"].items()},
        "build_seconds": round(time.perf_counter() - t0, 2),
    }
    return payload, manifest


_TABLE_COLUMNS = {
    "movies": [
        "movie_id", "overview", "tagline", "release_date", "runtime", "popularity",
        "vote_count", "vote_average", "original_language",
    ],
    "movie_genres": ["movie_id", "genre_id"],
    "movie_keywords": ["movie_id", "keyword_id"],
    "movie_cast": ["movie_id", "person_id", "cast_order"],
    "movie_crew": ["movie_id", "person_id", "job"],
    "movie_countries": ["movie_id", "iso_3166_1"],
    "movie_collection": ["movie_id", "collection_id"],
}  # fmt: skip


def read_tables(curated_dir: Path | str) -> dict[str, pd.DataFrame]:
    return {
        name: pd.read_parquet(Path(curated_dir) / f"{name}.parquet", columns=cols)
        for name, cols in _TABLE_COLUMNS.items()
    }


def write_outputs(
    out_dir: Path | str, payload: dict[str, np.ndarray], manifest: dict[str, Any]
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "item_vectors.npz", **payload)  # type: ignore[arg-type]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", default="data/curated/catalog.parquet")
    ap.add_argument("--curated-dir", default="data/curated")
    ap.add_argument("--out-dir", default="data/features")
    ap.add_argument("--params", default="params.yaml")
    args = ap.parse_args(argv)
    params = yaml.safe_load(Path(args.params).read_text())["features"]
    catalog = pd.read_parquet(args.catalog)
    ids = np.sort(catalog["movie_id"].to_numpy(dtype=np.int64))
    version = (
        str(catalog["catalog_version"].iloc[0])
        if "catalog_version" in catalog and len(catalog)
        else "unknown"
    )
    payload, manifest = build(ids, read_tables(args.curated_dir), params, version)
    write_outputs(args.out_dir, payload, manifest)
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
