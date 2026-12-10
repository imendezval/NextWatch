import numpy as np
import scipy.sparse as sp  # type: ignore[import-untyped]

from apps.features.io import normalized_rows
from apps.recsys.deck.similarity import AnchorSimilarity


def _random_xn() -> sp.csr_matrix:
    """400 films x 60 columns: columns 0-4 are dense (heavy: non-zero for
    far more than 1/20 of the films), 5-29 are mid, 30-59 are rare (a few
    films each), so both sides of the heavy threshold are exercised."""
    rng = np.random.default_rng(0)
    dense = np.zeros((400, 60), dtype=np.float32)
    dense[:, :5] = rng.random((400, 5))
    mid = rng.random((400, 25)) * (rng.random((400, 25)) < 0.15)
    dense[:, 5:30] = mid
    rare = rng.random((400, 30)) * (rng.random((400, 30)) < 0.01)
    dense[:, 30:] = rare
    dense[:, 59] = 0.0
    dense[7, 59] = 1.0  # a column used by a single film
    dense[399] = 0.0  # an all-zero row stays zero
    return normalized_rows(sp.csr_matrix(dense))


def test_sims_match_plain_product() -> None:
    Xn = _random_xn()
    sim = AnchorSimilarity(Xn)
    assert sim._is_heavy[:5].all() and not sim._is_heavy[30:].any()
    anchors = np.array([7, 3, 150, 399, 20, 250], dtype=np.int64)
    cand = np.array([0, 7, 399, 12, 12, 301, 88], dtype=np.int64)
    want = np.asarray((Xn[cand] @ Xn[anchors].T).todense(), dtype=np.float64)
    got = sim.sims(anchors, cand)
    assert got.dtype == np.float64 and got.shape == (len(cand), len(anchors))
    assert np.abs(got - want).max() < 1e-5
    assert np.abs(sim.max_cos(anchors, cand) - want.max(axis=1)).max() < 1e-5
    # All films against many anchors, and empty candidate lists.
    every = np.arange(Xn.shape[0])
    anchors = np.arange(0, 400, 5)
    want = np.asarray((Xn @ Xn[anchors].T).todense(), dtype=np.float64)
    assert np.abs(sim.sims(anchors, every) - want).max() < 1e-5
    assert sim.sims(anchors, np.empty(0, dtype=np.int64)).shape == (0, len(anchors))
