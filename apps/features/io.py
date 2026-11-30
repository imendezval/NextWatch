"""Load stored item vectors and apply block weights."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp  # type: ignore[import-untyped]


def normalized_rows(X: sp.csr_matrix) -> sp.csr_matrix:
    """L2-normalize each row; all-zero rows stay zero."""
    X = sp.csr_matrix(X, dtype=np.float32)
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    inv = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0)
    return sp.csr_matrix(sp.diags(inv.astype(np.float32)) @ X)


@dataclass(frozen=True)
class ItemVectors:
    """Weighted item vectors over the catalog, rows sorted by movie_id.

    X columns of each block are scaled by sqrt(weight), so the dot product of
    two rows equals the weighted sum of the per-block cosines.
    blocks: block name -> column slice of X (blocks with weight 0 are absent).
    missing: block name -> bool array, True where the block has no data.
    """

    movie_ids: np.ndarray
    X: sp.csr_matrix
    blocks: dict[str, slice]
    missing: dict[str, np.ndarray]
    weights: dict[str, float]


def load_item_vectors(
    npz_path: Path | str,
    manifest_path: Path | str,
    weights: dict[str, float] | None = None,
) -> ItemVectors:
    """Load the stored (unweighted) vectors and apply block weights.

    Weights default to the manifest's; `weights` overrides per block. A block
    with weight 0 is dropped from X.
    """
    manifest = json.loads(Path(manifest_path).read_text())
    w = {b["name"]: float(manifest["weights"][b["name"]]) for b in manifest["blocks"]}
    for name, value in (weights or {}).items():
        if name not in w:
            raise KeyError(f"unknown block: {name}")
        w[name] = float(value)
    if any(v < 0 for v in w.values()):
        raise ValueError("block weights must be >= 0")
    with np.load(npz_path) as z:
        movie_ids = z["movie_ids"].astype(np.int64)
        shape = tuple(int(s) for s in z["shape"])
        full = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=shape)
        full_missing = {
            b["name"]: z[f"missing_{b['name']}"] for b in manifest["blocks"]
        }
    if len(movie_ids) > 1 and not (np.diff(movie_ids) > 0).all():
        raise ValueError("movie_ids must be sorted and unique")
    pieces: list[sp.csr_matrix] = []
    blocks: dict[str, slice] = {}
    missing: dict[str, np.ndarray] = {}
    col = 0
    for b in manifest["blocks"]:
        name = b["name"]
        if w[name] == 0:
            continue
        part = sp.csr_matrix(full[:, b["offset"] : b["offset"] + b["dim"]])
        pieces.append(sp.csr_matrix(part * np.float32(np.sqrt(w[name]))))
        blocks[name] = slice(col, col + b["dim"])
        missing[name] = full_missing[name]
        col += b["dim"]
    X = (
        sp.csr_matrix(sp.hstack(pieces, format="csr", dtype=np.float32))
        if pieces
        else sp.csr_matrix((len(movie_ids), 0), dtype=np.float32)
    )
    return ItemVectors(
        movie_ids=movie_ids,
        X=X,
        blocks=blocks,
        missing=missing,
        weights={k: v for k, v in w.items() if v != 0},
    )


def replace_block(
    iv: ItemVectors, name: str, M: sp.spmatrix | np.ndarray
) -> ItemVectors:
    """Swap one block's columns for M (n_items x d, row-aligned).

    M is L2-normalized per row and scaled by sqrt of the block's weight, so it
    behaves like any other block. Offsets of later blocks are recomputed.
    """
    if name not in iv.blocks:
        raise KeyError(f"block not present: {name}")
    if M.shape[0] != iv.X.shape[0]:
        raise ValueError("replacement block is not row-aligned with the items")
    new = normalized_rows(sp.csr_matrix(M)) * np.float32(np.sqrt(iv.weights[name]))
    pieces: list[sp.csr_matrix] = []
    blocks: dict[str, slice] = {}
    col = 0
    for b, sl in iv.blocks.items():
        part = sp.csr_matrix(new) if b == name else sp.csr_matrix(iv.X[:, sl])
        pieces.append(part)
        blocks[b] = slice(col, col + part.shape[1])
        col += part.shape[1]
    X = sp.csr_matrix(sp.hstack(pieces, format="csr", dtype=np.float32))
    return ItemVectors(iv.movie_ids, X, blocks, iv.missing, iv.weights)
