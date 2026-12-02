"""Fast cosines between a set of anchor films and all films (shared by the
history and discovery sources)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp  # type: ignore[import-untyped]


class AnchorSimilarity:
    """Max cosine of each film to a set of anchor films, fast on 20k x 49k.

    A plain sparse product of all films against 100 anchors is output-dense
    and takes ~150 ms. Instead the few columns that are non-zero for more
    than 1/20 of the films (genre, era, popularity blocks, common words) are
    held as one dense block and multiplied with BLAS; the rest stay sparse
    and only the columns the anchors touch are used. Xn must be
    row-normalized (rows are unit vectors, so a dot product is a cosine).
    """

    def __init__(self, Xn: sp.csr_matrix) -> None:
        self.Xn = sp.csr_matrix(Xn)
        n, d = self.Xn.shape
        counts = np.bincount(self.Xn.indices, minlength=d)
        self._is_heavy = counts > max(1, n // 20)
        self._heavy = np.flatnonzero(self._is_heavy)
        csc = self.Xn.tocsc()
        self._heavy_dense = csc[:, self._heavy].toarray()
        light = sp.csc_matrix(csc @ sp.diags((~self._is_heavy).astype(np.float32)))
        light.eliminate_zeros()
        self._light = light

    def sims(self, anchor_rows: np.ndarray, cand_rows: np.ndarray) -> np.ndarray:
        """float64 array (len(cand_rows), len(anchor_rows)) of dot products
        between candidate rows and anchor rows (unclipped)."""
        a = self.Xn[anchor_rows]
        sims = self._heavy_dense @ a[:, self._heavy].toarray().T
        cols = np.unique(a.indices)
        cols = cols[~self._is_heavy[cols]]
        if len(cols):
            sims += self._light[:, cols] @ a[:, cols].T.toarray()
        return np.asarray(sims[cand_rows], dtype=np.float64)

    def max_cos(self, anchor_rows: np.ndarray, cand_rows: np.ndarray) -> np.ndarray:
        """float64 array: for each cand row, the max dot product with any
        anchor row (unclipped)."""
        return np.asarray(self.sims(anchor_rows, cand_rows).max(axis=1))
