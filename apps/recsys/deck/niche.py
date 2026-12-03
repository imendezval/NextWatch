"""Niche-aware popularity weight (M5.3b).

A user whose seen films are mostly obscure gets a smaller popularity bonus in
the discovery and history sources, so their deck is not pulled toward
blockbusters. The niche score is shrunk toward a prior so a handful of films
barely moves it. Pure function of (state, items, params); nothing is stored.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from apps.recsys.deck.profile import latest_actions
from apps.recsys.items import ItemIndex
from apps.recsys.policy import SEEN_ACTIONS, UserState


@dataclass(frozen=True)
class NicheParams:
    """Tunables of the niche weighting; mirrors `params.yaml` `deck.niche`.

    enabled: off by default; when off, `w_pop_scale` is always 1.0.
    prior_strength / prior_u: the niche score is shrunk toward prior_u as if
        the user had prior_strength extra seen films with that score.
    beta: how strongly niche taste lowers the popularity weight, in [0, 1].
    min_scale: floor of the scale, in (0, 1].
    """

    enabled: bool = False
    prior_strength: float = 10.0
    prior_u: float = 0.5
    beta: float = 0.5
    min_scale: float = 0.5

    @classmethod
    def from_cfg(cls, cfg: Mapping[str, Any]) -> NicheParams:
        """Build from the `deck.niche` dict; ValueError on unknown keys or
        out-of-range values. Missing keys keep their defaults."""
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(cfg) - known)
        if unknown:
            raise ValueError(f"unknown niche params: {unknown}")
        p = cls(**dict(cfg))
        if not isinstance(p.enabled, bool):
            raise ValueError(f"niche.enabled must be a bool, got {p.enabled!r}")
        for name in ("prior_strength", "prior_u", "beta", "min_scale"):
            v = getattr(p, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"niche.{name} must be a number, got {v!r}")
        if p.prior_strength < 0:
            raise ValueError(
                f"niche.prior_strength must be >= 0, got {p.prior_strength!r}"
            )
        if not 0.0 <= p.prior_u <= 1.0:
            raise ValueError(f"niche.prior_u must be in [0, 1], got {p.prior_u!r}")
        if not 0.0 <= p.beta <= 1.0:
            raise ValueError(f"niche.beta must be in [0, 1], got {p.beta!r}")
        if not 0.0 < p.min_scale <= 1.0:
            raise ValueError(f"niche.min_scale must be in (0, 1], got {p.min_scale!r}")
        return p


def niche_score(state: UserState, items: ItemIndex, params: NicheParams) -> float:
    """How niche the user's taste is, in [0, 1] (1 = only obscure films).

    u = (n * (1 - m) + prior_strength * prior_u) / (n + prior_strength), where
    n counts the user's seen films (last action of the film in SEEN_ACTIONS,
    film in the index) and m is their mean `popularity_pct`. u = prior_u when
    n = 0. Independent of `params.enabled`.
    """
    last = latest_actions(state.feedback)
    ids = [m for m, a in last.items() if a in SEEN_ACTIONS]
    if ids and len(items.movie_ids):
        arr = np.asarray(ids, dtype=np.int64)
        pos = np.minimum(
            np.searchsorted(items.movie_ids, arr), len(items.movie_ids) - 1
        )
        pcts = items.popularity_pct[pos[items.movie_ids[pos] == arr]]
    else:
        pcts = np.empty(0, dtype=np.float64)
    n = len(pcts)
    if n == 0:
        return float(params.prior_u)
    one_minus_m = 1.0 - float(pcts.mean())
    return (n * one_minus_m + params.prior_strength * params.prior_u) / (
        n + params.prior_strength
    )


def w_pop_scale(state: UserState, items: ItemIndex, params: NicheParams) -> float:
    """Multiplier for a source's `w_pop`: 1.0 when niche weighting is off,
    else clip(1 - beta * u, min_scale, 1.0)."""
    if not params.enabled:
        return 1.0
    u = niche_score(state, items, params)
    return float(np.clip(1.0 - params.beta * u, params.min_scale, 1.0))
