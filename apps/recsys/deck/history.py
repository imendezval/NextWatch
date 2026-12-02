"""M5.2 history source: surface films the user has probably already seen.

A scoring rule, not a trained model. Each candidate scores

    s = w_pop * w_pop_scale * pop_pct
        + w_sim  * max over anchors cos(anchor, film)
        + w_coll * [same collection as a seen film]
        + w_people * [shares a director or top-3 cast member with a seen film]
        + w_era  * decade_affinity

Seen films are those whose last feedback action is in `SEEN_ACTIONS`; the
anchors are the `max_anchors` most recently seen. With no seen films (or all
boosts zero) the order is exactly `PopularityPolicy`'s.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import scipy.sparse as sp  # type: ignore[import-untyped]

from apps.recsys.deck.meta import ItemMeta
from apps.recsys.deck.similarity import AnchorSimilarity
from apps.recsys.items import ItemIndex
from apps.recsys.policy import SEEN_ACTIONS, Card, UserState


@dataclass(frozen=True)
class HistoryParams:
    """Weights of the history scoring rule (params.yaml `deck.history`).

    max_per_collection <= 0 disables the per-call collection cap.
    """

    w_pop: float = 1.0
    w_sim: float = 0.3
    w_coll: float = 0.3
    w_people: float = 0.2
    w_era: float = 0.1
    max_anchors: int = 100
    max_per_collection: int = 2

    @classmethod
    def from_cfg(cls, cfg: Mapping[str, Any]) -> HistoryParams:
        """Build from the `deck.history` mapping; ValueError on unknown keys."""
        defaults = cls()
        unknown = sorted(set(cfg) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"unknown deck.history keys: {unknown}")
        return cls(**{k: type(getattr(defaults, k))(v) for k, v in cfg.items()})


def _seen_rows(state: UserState, items: ItemIndex) -> np.ndarray:
    """Index rows of seen films, oldest first (by last occurrence in feedback).

    Last action wins; films not in the index are ignored.
    """
    last: dict[int, tuple[int, bool]] = {}
    for i, (movie_id, action) in enumerate(state.feedback):
        last[movie_id] = (i, action in SEEN_ACTIONS)
    seen = sorted((i, m) for m, (i, is_seen) in last.items() if is_seen)
    if not seen or len(items.movie_ids) == 0:
        return np.empty(0, dtype=np.int64)
    ids = np.array([m for _, m in seen], dtype=np.int64)
    pos = np.minimum(np.searchsorted(items.movie_ids, ids), len(items.movie_ids) - 1)
    return pos[items.movie_ids[pos] == ids].astype(np.int64)


def history_scores(
    state: UserState,
    items: ItemIndex,
    Xn: sp.csr_matrix,
    meta: ItemMeta,
    params: HistoryParams,
    cand_rows: np.ndarray,
    w_pop_scale: float = 1.0,
    sim: AnchorSimilarity | None = None,
) -> np.ndarray:
    """Unrounded history score of each candidate row (float64, aligned with
    cand_rows). Xn must be row-normalized and row-aligned with items. Pass a
    prebuilt `sim` (from the same Xn) to avoid rebuilding it on every call."""
    score = (params.w_pop * w_pop_scale) * items.popularity_pct[cand_rows]
    seen = _seen_rows(state, items)
    if len(seen) == 0:
        return score

    if params.w_sim != 0.0 and params.max_anchors > 0:
        anchors = seen[-params.max_anchors :]
        cos = (sim or AnchorSimilarity(Xn)).max_cos(anchors, cand_rows)
        score = score + params.w_sim * np.maximum(cos, 0.0)

    if params.w_coll != 0.0:
        seen_coll = np.unique(meta.collection[seen])
        seen_coll = seen_coll[seen_coll >= 0]
        coll = meta.collection[cand_rows]
        score = score + params.w_coll * np.isin(coll, seen_coll)

    if params.w_people != 0.0 and meta.people.shape[1] > 0:
        seen_people = np.asarray(meta.people[seen].sum(axis=0)).ravel() > 0
        shared = meta.people @ seen_people.astype(np.float32)
        score = score + params.w_people * (shared[cand_rows] > 0)

    if params.w_era != 0.0:
        dec = meta.decade[seen]
        dec = dec[dec >= 0]
        if len(dec):
            decades, counts = np.unique(dec, return_counts=True)
            cd = meta.decade[cand_rows]
            pos = np.minimum(np.searchsorted(decades, cd), len(decades) - 1)
            hit = (cd >= 0) & (decades[pos] == cd)
            affinity = np.where(hit, counts[pos] / counts.max(), 0.0)
            score = score + params.w_era * affinity
    return score


class HistorySource:
    """Policy form of the history scoring rule (source name `name`)."""

    def __init__(
        self,
        items: ItemIndex,
        Xn: sp.csr_matrix,
        meta: ItemMeta,
        params: HistoryParams = HistoryParams(),  # noqa: B008 (frozen dataclass)
        name: str = "history",
    ) -> None:
        n = len(items.movie_ids)
        if Xn.shape[0] != n:
            raise ValueError("Xn must have one row per item")
        if (
            len(meta.collection) != n
            or meta.people.shape[0] != n
            or len(meta.decade) != n
        ):
            raise ValueError("meta must be aligned with items")
        self.items = items
        self.Xn = Xn
        self._sim = AnchorSimilarity(Xn)
        self.meta = meta
        self.params = params
        self.name = name

    def rank(self, state: UserState, n: int, w_pop_scale: float = 1.0) -> list[Card]:
        """Top n candidates by history score (score desc, popularity desc,
        movie_id asc), at most `max_per_collection` per collection."""
        cand = state.candidates()
        if len(cand) == 0 or n <= 0:
            return []
        rows = self.items.rows(cand)
        score = np.round(
            history_scores(
                state,
                self.items,
                self.Xn,
                self.meta,
                self.params,
                rows,
                w_pop_scale,
                self._sim,
            ),
            9,
        )
        order = np.lexsort((cand, -self.items.popularity[rows], -score))
        cap = self.params.max_per_collection
        coll = self.meta.collection[rows]
        taken: dict[int, int] = {}
        picked: list[int] = []
        for i in order:
            c = int(coll[i])
            if cap > 0 and c >= 0:
                if taken.get(c, 0) >= cap:
                    continue
                taken[c] = taken.get(c, 0) + 1
            picked.append(int(i))
            if len(picked) == n:
                break
        return [Card(int(cand[i]), self.name, float(score[i])) for i in picked]

    def next_cards(self, state: UserState, n: int) -> list[Card]:
        return self.rank(state, n)
