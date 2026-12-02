"""Discovery source (M5.3, source "discovery").

Recommends unseen films the user will probably like:

    score = max_k cos(p_k, z) - penalty + w_pop * w_pop_scale * pop_pct
    penalty = max_j w_j * (alpha * max(cos(n_j, z), 0)
                           + radius_penalty * [cos(n_j, z) >= r_j])

p_k are the multi-interest centroids and n_j the negative anchors of the M5.1
profile. A film inside an anchor's radius takes a strong penalty, never a ban:
it can still be returned when nothing else is left. Candidates come from
`state.candidates()`, so seen, watchlisted and resolved films are filtered.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import scipy.sparse as sp  # type: ignore[import-untyped]

from apps.recsys.deck.niche import NicheParams
from apps.recsys.deck.niche import w_pop_scale as niche_w_pop_scale
from apps.recsys.deck.profile import (
    ProfileParams,
    TasteProfile,
    build_profile,
    interest_scores,
)
from apps.recsys.items import ItemIndex
from apps.recsys.policy import Card, UserState

# Tuning grid that lives in `deck.discovery` for now; not a parameter.
_IGNORED_KEYS = frozenset({"w_pop_grid"})


@dataclass(frozen=True)
class DiscoveryParams:
    """Tunables of the discovery score; mirrors `params.yaml` `deck.discovery`.

    alpha: weight of the soft penalty, proportional to the (weighted)
        cosine to the worst negative anchor.
    radius_penalty: extra penalty inside an anchor's radius.
    w_pop: weight of the popularity-percentile bonus (kept small).
    """

    alpha: float = 0.5
    radius_penalty: float = 1.0
    w_pop: float = 0.1

    @classmethod
    def from_cfg(cls, cfg: Mapping[str, Any]) -> DiscoveryParams:
        """Build from the `deck.discovery` dict. The tuning grid `w_pop_grid`
        is ignored; any other unknown key or a negative value is a ValueError.
        Missing keys keep their defaults."""
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(cfg) - known - _IGNORED_KEYS)
        if unknown:
            raise ValueError(f"unknown discovery params: {unknown}")
        p = cls(**{k: v for k, v in cfg.items() if k in known})
        for name in ("alpha", "radius_penalty", "w_pop"):
            v = getattr(p, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
                raise ValueError(f"discovery.{name} must be a number >= 0, got {v!r}")
        return p


def _anchor_matrix(profile: TasteProfile, Xn: sp.csr_matrix) -> np.ndarray | None:
    """Negative anchors as a dense (d, n_anchors) matrix in Xn's dtype, or None
    without anchors. Sparse x dense is about twice as fast as sparse x sparse
    here (the cosines to anchors are mostly nonzero), and this side is small."""
    if len(profile.neg_rows) == 0:
        return None
    return np.asarray(Xn[profile.neg_rows].T.toarray())


def _penalty(
    profile: TasteProfile,
    Xn: sp.csr_matrix,
    anchors: np.ndarray | None,
    rows: np.ndarray,
    params: DiscoveryParams,
) -> np.ndarray:
    """Negative-anchor penalty of each row, float64; zeros without anchors.
    Always >= 0 (weights and params are validated non-negative)."""
    if anchors is None or len(rows) == 0:
        return np.zeros(len(rows), dtype=np.float64)
    # Slicing copies, so a large `rows` is cheaper to score over the whole
    # catalog and index afterwards (same trade-off as `interest_scores`).
    if 4 * len(rows) >= Xn.shape[0]:
        sims = np.asarray(Xn @ anchors)[rows]
    else:
        sims = np.asarray(Xn[rows] @ anchors)
    sims = sims.astype(np.float64)
    per_anchor = profile.neg_weights[None, :] * (
        params.alpha * np.maximum(sims, 0.0)
        + params.radius_penalty * (sims >= profile.neg_radii[None, :])
    )
    return np.asarray(per_anchor.max(axis=1), dtype=np.float64)


def discovery_scores(
    profile: TasteProfile,
    items: ItemIndex,
    Xn: sp.csr_matrix,
    params: DiscoveryParams,
    cand_rows: np.ndarray,
    w_pop_scale: float = 1.0,
) -> np.ndarray:
    """Discovery score of each candidate row, float64, not rounded.

    interest_scores - penalty + w_pop * w_pop_scale * popularity_pct. With no
    interests the first term is 0; with no anchors the penalty is 0.
    """
    rows = np.asarray(cand_rows, dtype=np.int64)
    interest = interest_scores(profile, Xn, rows)
    penalty = _penalty(profile, Xn, _anchor_matrix(profile, Xn), rows, params)
    bonus = params.w_pop * w_pop_scale * items.popularity_pct[rows]
    return interest - penalty + bonus


class DiscoverySource:
    """Multi-interest discovery source; implements `Policy`.

    `rank` orders candidates by score desc, then TMDB popularity desc, then
    movie_id asc (scores rounded to 9 places first). Cold start (no
    positives, no anchors): all scores are the popularity bonus, so the order
    is by popularity. `next_cards` applies the per-user niche scale of
    `niche` (1.0 when niche weighting is disabled).
    """

    def __init__(
        self,
        items: ItemIndex,
        Xn: sp.csr_matrix,
        params: DiscoveryParams = DiscoveryParams(),  # noqa: B008 (frozen dataclass)
        profile_params: ProfileParams = ProfileParams(),  # noqa: B008
        niche: NicheParams = NicheParams(),  # noqa: B008
        name: str = "discovery",
        seed: int = 0,
    ) -> None:
        if Xn.shape[0] != len(items.movie_ids):
            raise ValueError("Xn rows must be aligned with items.movie_ids")
        self.items = items
        self.Xn = Xn
        self.params = params
        self.profile_params = profile_params
        self.niche = niche
        self.name = name
        self.seed = seed

    def rank(self, state: UserState, n: int, w_pop_scale: float = 1.0) -> list[Card]:
        cand = state.candidates()
        if len(cand) == 0 or n <= 0:
            return []
        profile = build_profile(
            state, self.items, self.Xn, self.profile_params, self.seed
        )
        rows = self.items.rows(cand)
        # The penalty is never negative, so interest + bonus is an upper bound
        # of the score. The penalty (the costly sparse product) is computed
        # only for candidates in descending bound order, until the n-th best
        # exact score beats the bound of everything left: same cards and
        # scores as scoring every candidate with `discovery_scores`.
        interest = interest_scores(profile, self.Xn, rows)
        bonus = self.params.w_pop * w_pop_scale * self.items.popularity_pct[rows]
        anchors = _anchor_matrix(profile, self.Xn)
        if anchors is None:
            idx = np.arange(len(cand))
            score = np.round(interest - 0.0 + bonus, 9)
        else:
            upper = np.round(interest + bonus, 9)
            by_upper = np.argsort(-upper, kind="stable")
            parts: list[np.ndarray] = []
            scores: list[np.ndarray] = []
            pos, chunk, best = 0, max(4 * n, 256), np.empty(0, dtype=np.float64)
            while pos < len(cand):
                take = by_upper[pos : pos + chunk]
                pos += len(take)
                pen = _penalty(profile, self.Xn, anchors, rows[take], self.params)
                sc = np.round(interest[take] - pen + bonus[take], 9)
                parts.append(take)
                scores.append(sc)
                best = np.sort(np.concatenate([best, sc]))[::-1][:n]
                if (
                    pos < len(cand)
                    and len(best) >= n
                    and best[n - 1] > upper[by_upper[pos]]
                ):
                    break
                chunk *= 2
            idx = np.concatenate(parts)
            score = np.concatenate(scores)
        order = np.lexsort((cand[idx], -self.items.popularity[rows[idx]], -score))[:n]
        return [Card(int(cand[idx[i]]), self.name, float(score[i])) for i in order]

    def next_cards(self, state: UserState, n: int) -> list[Card]:
        return self.rank(state, n, niche_w_pop_scale(state, self.items, self.niche))
