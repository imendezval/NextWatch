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
from apps.recsys.deck.similarity import AnchorSimilarity
from apps.recsys.items import ItemIndex
from apps.recsys.policy import Card, UserState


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
        """Build from the `deck.discovery` dict; ValueError on unknown keys or
        negative values. Missing keys keep their defaults."""
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(cfg) - known)
        if unknown:
            raise ValueError(f"unknown discovery params: {unknown}")
        p = cls(**{k: v for k, v in cfg.items() if k in known})
        for name in ("alpha", "radius_penalty", "w_pop"):
            v = getattr(p, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
                raise ValueError(f"discovery.{name} must be a number >= 0, got {v!r}")
        return p


def _penalty(
    profile: TasteProfile,
    sim: AnchorSimilarity,
    rows: np.ndarray,
    params: DiscoveryParams,
) -> np.ndarray:
    """Negative-anchor penalty of each row, float64; zeros without anchors.
    Always >= 0 (weights and params are validated non-negative)."""
    if len(profile.neg_rows) == 0 or len(rows) == 0:
        return np.zeros(len(rows), dtype=np.float64)
    sims = sim.sims(profile.neg_rows, rows)
    # In place on the (rows x anchors) block: w_j * (alpha * max(c, 0)
    # + radius_penalty * [c >= r_j]).
    inside = sims >= profile.neg_radii[None, :]
    np.maximum(sims, 0.0, out=sims)
    sims *= params.alpha
    sims += params.radius_penalty * inside
    sims *= profile.neg_weights[None, :]
    return np.asarray(sims.max(axis=1), dtype=np.float64)


def discovery_scores(
    profile: TasteProfile,
    items: ItemIndex,
    Xn: sp.csr_matrix,
    params: DiscoveryParams,
    cand_rows: np.ndarray,
    w_pop_scale: float = 1.0,
    sim: AnchorSimilarity | None = None,
) -> np.ndarray:
    """Discovery score of each candidate row, float64, not rounded.

    interest_scores - penalty + w_pop * w_pop_scale * popularity_pct. With no
    interests the first term is 0; with no anchors the penalty is 0. Pass a
    prebuilt `sim` (from the same Xn) to avoid rebuilding it on every call.
    """
    rows = np.asarray(cand_rows, dtype=np.int64)
    interest = interest_scores(profile, Xn, rows)
    if len(profile.neg_rows):
        penalty = _penalty(profile, sim or AnchorSimilarity(Xn), rows, params)
    else:
        penalty = np.zeros(len(rows), dtype=np.float64)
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
        self._sim = AnchorSimilarity(Xn)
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
        score = np.round(
            discovery_scores(
                profile, self.items, self.Xn, self.params, rows, w_pop_scale, self._sim
            ),
            9,
        )
        order = np.lexsort((cand, -self.items.popularity[rows], -score))[:n]
        return [Card(int(cand[i]), self.name, float(score[i])) for i in order]

    def next_cards(self, state: UserState, n: int) -> list[Card]:
        return self.rank(state, n, niche_w_pop_scale(state, self.items, self.niche))
