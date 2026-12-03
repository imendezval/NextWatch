"""Explore source (M5.4, source "explore").

Shows films from corners of the catalog the user has not touched yet. A cell
is a (genre, decade) pair; a film occupies one cell per genre it has, all in
its release decade (a film with no genre or an unknown decade has no cells).

A candidate qualifies when its popularity percentile is at least
`min_pop_pct` and at least one of its cells has had no film in the user's
feedback (any action, skips included). Qualifying films are taken in a seeded
random order, at most one film per new cell per call: each picked film is
assigned to its first still-unclaimed unexplored cell (genre column order of
`ItemIndex.genres`). When fewer than n films can be picked that way, the rest
are filled from the other candidates above `min_pop_pct`, those whose least
visited cell has the fewest feedback films first (films with no cells last),
in the same seeded order.

Score of the i-th returned card (0-based) is `1 - i / n`: a deterministic
rank score in (0, 1] that is logged only; it is not comparable across sources.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from apps.recsys.deck.meta import ItemMeta
from apps.recsys.items import ItemIndex
from apps.recsys.policy import Card, UserState

_NO_CELLS = np.iinfo(np.int64).max


@dataclass(frozen=True)
class ExploreParams:
    """Tunables of the explore source; mirrors `params.yaml` `deck.explore`.

    min_pop_pct: films below this popularity percentile are never explored.
    """

    min_pop_pct: float = 0.3

    @classmethod
    def from_cfg(cls, cfg: Mapping[str, Any]) -> ExploreParams:
        """Build from the `deck.explore` dict; ValueError on unknown keys or
        out-of-range values. Missing keys keep their defaults."""
        unknown = sorted(set(cfg) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"unknown explore params: {unknown}")
        p = cls(**dict(cfg))
        v = p.min_pop_pct
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"explore.min_pop_pct must be a number, got {v!r}")
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"explore.min_pop_pct must be in [0, 1], got {v!r}")
        return p


class ExploreSource:
    """Genre x decade exploration source; implements `Policy`."""

    def __init__(
        self,
        items: ItemIndex,
        meta: ItemMeta,
        params: ExploreParams = ExploreParams(),  # noqa: B008 (frozen dataclass)
        name: str = "explore",
        seed: int = 0,
    ) -> None:
        n = len(items.movie_ids)
        if len(meta.decade) != n or items.genres.shape[0] != n:
            raise ValueError("meta must be aligned with items")
        self.items = items
        self.meta = meta
        self.params = params
        self.name = name
        self.seed = seed
        self._decades = np.unique(meta.decade[meta.decade >= 0])

    def _feedback_cell_counts(self, state: UserState) -> np.ndarray:
        """(n_genres, n_decades) count of feedback films in each cell."""
        g_n = self.items.genres.shape[1]
        counts = np.zeros((g_n, len(self._decades)), dtype=np.int64)
        ids = self.items.movie_ids
        fb = np.fromiter(state.shown, dtype=np.int64)
        if len(fb) == 0 or counts.size == 0:
            return counts
        pos = np.minimum(np.searchsorted(ids, fb), len(ids) - 1)
        rows = pos[ids[pos] == fb]
        dec = self.meta.decade[rows]
        known = dec >= 0
        rows, dec = rows[known], dec[known]
        r, g = np.nonzero(self.items.genres[rows])
        np.add.at(counts, (g, np.searchsorted(self._decades, dec)[r]), 1)
        return counts

    def rank(self, state: UserState, n: int, w_pop_scale: float = 1.0) -> list[Card]:
        """Up to n cards in the order described in the module docstring.
        `w_pop_scale` is unused; it is kept so every source has the same API."""
        cand = state.candidates()
        if len(cand) == 0 or n <= 0:
            return []
        rows = self.items.rows(cand)
        keep = self.items.popularity_pct[rows] >= self.params.min_pop_pct
        cand, rows = cand[keep], rows[keep]
        if len(cand) == 0:
            return []

        rng = np.random.default_rng(
            [self.seed, state.seed, state.user_id, len(state.feedback)]
        )
        perm = rng.permutation(len(cand))

        genres = self.items.genres[rows]
        has_cells = genres.shape[1] > 0 and len(self._decades) > 0
        picks: list[int] = []
        if has_cells:
            counts = self._feedback_cell_counts(state)
            dec = self.meta.decade[rows]
            known = dec >= 0
            d_idx = np.minimum(
                np.searchsorted(self._decades, dec), len(self._decades) - 1
            )
            cell_n = counts[:, d_idx].T  # (candidates, genres)
            unexplored = genres & (cell_n == 0) & known[:, None]
            qualifies = unexplored.any(axis=1)
            order = perm[qualifies[perm]]
            r, g = np.nonzero(unexplored)
            n_new_cells = len(np.unique(g * len(self._decades) + d_idx[r]))
            claimed: set[int] = set()
            for i in order:
                for gi in np.flatnonzero(unexplored[i]):
                    cell = int(gi) * len(self._decades) + int(d_idx[i])
                    if cell not in claimed:
                        claimed.add(cell)
                        picks.append(int(i))
                        break
                if len(picks) == n or len(claimed) == n_new_cells:
                    break

        if len(picks) < n:
            taken = np.zeros(len(cand), dtype=bool)
            taken[picks] = True
            rest = perm[~taken[perm]]
            if has_cells:
                visits = np.where(genres, cell_n, _NO_CELLS).min(axis=1)
                visits[~known] = _NO_CELLS
                rest = rest[np.argsort(visits[rest], kind="stable")]
            picks.extend(int(i) for i in rest[: n - len(picks)])

        return [
            Card(int(cand[i]), self.name, round(1.0 - rank / n, 9))
            for rank, i in enumerate(picks)
        ]

    def next_cards(self, state: UserState, n: int) -> list[Card]:
        return self.rank(state, n)
