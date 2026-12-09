"""Baseline policies. All see the same candidates (`state.candidates()`).

Each returns the top n candidates, deterministically given (state, seed).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from apps.recsys.items import ItemIndex
from apps.recsys.policy import Action, Card, UserState


class RandomPolicy:
    """Seeded choice without replacement from the candidates."""

    name = "random"

    def __init__(self, items: ItemIndex) -> None:
        self.items = items

    def next_cards(self, state: UserState, n: int) -> list[Card]:
        cand = state.candidates()
        if len(cand) == 0 or n <= 0:
            return []
        rng = np.random.default_rng([state.seed, state.user_id, len(state.feedback)])
        pick = rng.choice(len(cand), size=min(n, len(cand)), replace=False)
        return [Card(int(cand[i]), self.name) for i in pick]


class PopularityPolicy:
    """TMDB popularity descending; ties by movie_id ascending."""

    name = "popularity"

    def __init__(self, items: ItemIndex) -> None:
        self.items = items

    def next_cards(self, state: UserState, n: int) -> list[Card]:
        cand = state.candidates()
        if len(cand) == 0 or n <= 0:
            return []
        rows = self.items.rows(cand)
        pop = self.items.popularity[rows]
        order = np.lexsort((cand, -pop))[:n]
        return [Card(int(cand[i]), self.name, float(pop[i])) for i in order]


@dataclass(frozen=True)
class GenreWeights:
    like: float = 1.0
    watchlist: float = 0.5
    dislike: float = -1.0
    not_for_me: float = -0.5

    def of(self, action: Action) -> float:
        """Weight of an action; superstar counts as a like; skip and seen_neutral
        carry none."""
        return {
            Action.LIKE: self.like,
            Action.SUPERSTAR: self.like,
            Action.WATCHLIST: self.watchlist,
            Action.DISLIKE: self.dislike,
            Action.NOT_FOR_ME: self.not_for_me,
        }.get(action, 0.0)


@dataclass
class GenrePolicy:
    """Genre-overlap baseline.

    User genre vector g = sum over feedback of w(action) * genres[row]; film
    score = genres[row] . g / sqrt(max(1, n_genres_of_film)). Order by score
    desc, then TMDB popularity desc, then movie_id asc. With no weighted
    feedback g = 0, so every score is 0 and the order is exactly the
    popularity order (cold start == popularity). Feedback films that are not
    in the index are ignored.
    """

    items: ItemIndex
    weights: GenreWeights = field(default_factory=GenreWeights)
    name: str = "genre"

    def __post_init__(self) -> None:
        self._genres = self.items.genres.astype(np.float64)
        self._norm = 1.0 / np.sqrt(np.maximum(1, self.items.genres.sum(axis=1)))

    def _user_vector(self, state: UserState) -> np.ndarray:
        g = np.zeros(self._genres.shape[1], dtype=np.float64)
        ids = self.items.movie_ids
        for movie_id, action in state.feedback:
            w = self.weights.of(action)
            if w == 0.0:
                continue
            pos = int(np.searchsorted(ids, movie_id))
            if pos < len(ids) and ids[pos] == movie_id:
                g += w * self._genres[pos]
        return g

    def next_cards(self, state: UserState, n: int) -> list[Card]:
        cand = state.candidates()
        if len(cand) == 0 or n <= 0:
            return []
        rows = self.items.rows(cand)
        g = self._user_vector(state)
        # Round so float summation order never decides a tie.
        score = np.round((self.items.genres[rows] @ g) * self._norm[rows], 9)
        order = np.lexsort((cand, -self.items.popularity[rows], -score))[:n]
        return [Card(int(cand[i]), self.name, float(score[i])) for i in order]
