"""Content kNN baseline: positive-centroid profile over item vectors.

Brute-force cosine similarity, no index: one sparse mat-vec over the whole
catalog takes milliseconds at 20k items.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp  # type: ignore[import-untyped]

from apps.features.io import ItemVectors, normalized_rows
from apps.recsys.baselines import PopularityPolicy
from apps.recsys.items import ItemIndex
from apps.recsys.policy import LIKE_ACTIONS, Action, Card, UserState


@dataclass(frozen=True)
class KnnWeights:
    """Profile weight per action. Only positive signals count: dislike,
    not_for_me, skip and seen_neutral are ignored (positive centroid only).
    superstar counts as a like."""

    like: float = 1.0
    watchlist: float = 0.5

    def of(self, action: Action) -> float:
        if action in LIKE_ACTIONS:
            return self.like
        if action == Action.WATCHLIST:
            return self.watchlist
        return 0.0


def similar_items(
    Xn: sp.csr_matrix, items: ItemIndex, movie_id: int, k: int
) -> list[tuple[int, float]]:
    """Top-k cosine neighbours of movie_id (itself excluded), best first.

    Xn must be row-normalized and row-aligned with items. Ties break by
    movie_id ascending. KeyError if movie_id is not in the index.
    """
    row = int(items.rows([movie_id])[0])
    sims = np.asarray((Xn @ Xn[row].T).todense()).ravel().astype(np.float64)
    sims = np.round(sims, 9)
    sims[row] = -np.inf
    order = np.lexsort((items.movie_ids, -sims))[:k]
    return [(int(items.movie_ids[i]), float(sims[i])) for i in order if i != row]


class KnnPolicy:
    """Positive-centroid kNN on content vectors.

    Profile = sum of w(action) * Xn[row] over feedback films that are in the
    index with a positive weight (like, watchlist), L2-normalized. Score of a
    candidate = cosine(profile, film) via one sparse mat-vec over all items.
    Order by score desc, then TMDB popularity desc, then movie_id asc.

    Cold start: with no positive feedback in the index (or a zero profile)
    there is nothing to centre on, so the policy delegates to
    `PopularityPolicy` and returns its order and scores with
    `source=f"{name}:cold"`. This is the same order as the popularity
    baseline, so cold-start comparisons against it are fair and explicit.
    """

    def __init__(
        self,
        items: ItemIndex,
        vectors: ItemVectors,
        weights: KnnWeights = KnnWeights(),  # noqa: B008 (frozen dataclass)
        name: str = "knn-tfidf",
    ) -> None:
        if not np.array_equal(vectors.movie_ids, items.movie_ids):
            raise ValueError("vectors.movie_ids must equal items.movie_ids")
        self.items = items
        self.weights = weights
        self.name = name
        self.Xn = normalized_rows(vectors.X)
        self._cold = PopularityPolicy(items)

    def _profile(self, state: UserState) -> np.ndarray | None:
        ids = self.items.movie_ids
        rows: list[int] = []
        w: list[float] = []
        for movie_id, action in state.feedback:
            weight = self.weights.of(action)
            if weight <= 0.0:
                continue
            pos = int(np.searchsorted(ids, movie_id))
            if pos < len(ids) and ids[pos] == movie_id:
                rows.append(pos)
                w.append(weight)
        if not rows:
            return None
        prof = np.asarray(
            self.Xn[rows].T @ np.asarray(w, dtype=np.float32), dtype=np.float64
        ).ravel()
        norm = float(np.linalg.norm(prof))
        if norm == 0.0:
            return None
        return prof / norm

    def next_cards(self, state: UserState, n: int) -> list[Card]:
        cand = state.candidates()
        if len(cand) == 0 or n <= 0:
            return []
        prof = self._profile(state)
        if prof is None:
            return [
                Card(c.movie_id, f"{self.name}:cold", c.score)
                for c in self._cold.next_cards(state, n)
            ]
        scores = np.asarray(self.Xn @ prof.astype(np.float32), dtype=np.float64)
        rows = self.items.rows(cand)
        # Round so float summation order never decides a tie.
        score = np.round(scores[rows], 6)
        order = np.lexsort((cand, -self.items.popularity[rows], -score))[:n]
        return [Card(int(cand[i]), self.name, float(score[i])) for i in order]
