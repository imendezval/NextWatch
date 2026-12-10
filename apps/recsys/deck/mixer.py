"""M5.4 deck mixer: one batch from the history, discovery and explore sources.

`DeckPolicy` (policy_version "deck-v1") is the single implementation of the
deck that the evaluation harness and the app both call.

1. Quotas. The history share `h` starts at `start[0]` and, once the user has
   `window` feedback entries, follows the seen-yield of the last `window`
   entries (the share that are like / dislike / seen_neutral): the more of the
   deck the user has already seen, the more history is worth showing. The
   explore share stays `start[2]`; discovery gets the rest.
2. Pools. Each source ranks `quota * pool_factor` candidates.
3. MMR. Per source, in the order history, discovery, explore, a greedy pass
   picks `lambda * rel - (1 - lambda) * max_cos` where `rel` is the source
   score min-max normalised within its pool (1 when all scores are equal) and
   `max_cos` the largest cosine to any film already in the batch, including
   films picked by earlier sources (negative cosines count as 0). A film
   already in the batch, or whose collection already has `max_per_collection`
   films in the batch, is skipped; films without a collection are never capped.
4. Fallback. A quota a source cannot fill (small pool, caps, duplicates) goes
   to discovery, then history, then explore, each asked for a bigger pool.
   Discovery's pool grows until it covers every candidate, so the batch
   reaches n whenever `state.candidates()` holds n films that satisfy the cap.
5. Order. The sources are interleaved by a largest-remainder schedule over the
   counts actually filled, so minority sources are spread through the batch;
   within a source the MMR pick order is kept. Cards keep the source name and
   raw score of the source that produced them.

Deterministic for the same state (including its seed) and parameters.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np
import scipy.sparse as sp  # type: ignore[import-untyped]

from apps.recsys.deck.discovery import DiscoveryParams, DiscoverySource
from apps.recsys.deck.explore import ExploreParams, ExploreSource
from apps.recsys.deck.history import HistoryParams, HistorySource
from apps.recsys.deck.meta import ItemMeta
from apps.recsys.deck.niche import NicheParams, w_pop_scale
from apps.recsys.deck.profile import ProfileParams
from apps.recsys.items import ItemIndex
from apps.recsys.policy import SEEN_ACTIONS, Card, UserState

POLICY_VERSION = "deck-v1"

_FILL_ORDER = ("history", "discovery", "explore")
_FALLBACK_ORDER = ("discovery", "history", "explore")
_DECK_KEYS = frozenset(
    {
        "seed",
        "batch_size",
        "profile",
        "history",
        "discovery",
        "niche",
        "explore",
        "mix",
    }
)


@dataclass(frozen=True)
class MixParams:
    """Tunables of the mixer; mirrors `params.yaml` `deck.mix`.

    start: (history, discovery, explore) shares, summing to 1.
    adaptive: when off the history share is always start[0].
    window: feedback entries the seen-yield is measured over.
    min_history / max_history: range of the adaptive history share.
    yield_ref: seen-yield at which the history share reaches max_history.
    mmr_lambda: 1 = relevance only, 0 = diversity only.
    pool_factor: each source ranks quota * pool_factor candidates.
    max_per_collection: cap per collection in one batch; 0 disables it.
    """

    start: tuple[float, float, float] = (0.7, 0.2, 0.1)
    adaptive: bool = True
    window: int = 50
    min_history: float = 0.3
    max_history: float = 0.8
    yield_ref: float = 0.5
    mmr_lambda: float = 0.8
    pool_factor: int = 3
    max_per_collection: int = 2

    @classmethod
    def from_cfg(cls, cfg: Mapping[str, Any]) -> MixParams:
        """Build from the `deck.mix` dict; ValueError on unknown keys or
        out-of-range values. Missing keys keep their defaults."""
        unknown = sorted(set(cfg) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"unknown mix params: {unknown}")
        raw = dict(cfg)
        if "start" in raw:
            s = raw["start"]
            if (
                isinstance(s, (str, bytes))
                or not isinstance(s, Sequence)
                or len(s) != 3
                or any(
                    isinstance(x, bool) or not isinstance(x, (int, float)) for x in s
                )
            ):
                raise ValueError(f"mix.start must be 3 numbers, got {s!r}")
            raw["start"] = (float(s[0]), float(s[1]), float(s[2]))
        p = cls(**raw)
        if any(not 0.0 <= x <= 1.0 for x in p.start) or abs(sum(p.start) - 1.0) > 1e-6:
            raise ValueError(
                f"mix.start must be in [0, 1] and sum to 1, got {p.start!r}"
            )
        if not isinstance(p.adaptive, bool):
            raise ValueError(f"mix.adaptive must be a bool, got {p.adaptive!r}")
        for name in ("window", "pool_factor"):
            v = getattr(p, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"mix.{name} must be an int >= 1, got {v!r}")
        v = p.max_per_collection
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"mix.max_per_collection must be an int >= 0, got {v!r}")
        for name in ("min_history", "max_history", "yield_ref", "mmr_lambda"):
            v = getattr(p, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"mix.{name} must be a number, got {v!r}")
        if not 0.0 <= p.min_history <= p.max_history <= 1.0:
            raise ValueError(
                "mix needs 0 <= min_history <= max_history <= 1, got "
                f"{p.min_history!r}, {p.max_history!r}"
            )
        if not 0.0 < p.yield_ref <= 1.0:
            raise ValueError(f"mix.yield_ref must be in (0, 1], got {p.yield_ref!r}")
        if not 0.0 <= p.mmr_lambda <= 1.0:
            raise ValueError(f"mix.mmr_lambda must be in [0, 1], got {p.mmr_lambda!r}")
        return p


def history_share(state: UserState, mix: MixParams) -> float:
    """Share of the batch given to the history source.

    start[0] when adaptive is off or the user has fewer than `window`
    feedback entries. Otherwise y = share of the last `window` entries whose
    action is in SEEN_ACTIONS and
    h = min_history + (max_history - min_history) * clip(y / yield_ref, 0, 1).
    """
    if not mix.adaptive or len(state.feedback) < mix.window:
        return float(mix.start[0])
    recent = state.feedback[-mix.window :]
    y = sum(1 for _, a in recent if a in SEEN_ACTIONS) / mix.window
    frac = min(max(y / mix.yield_ref, 0.0), 1.0)
    return float(mix.min_history + (mix.max_history - mix.min_history) * frac)


def _round(x: float) -> int:
    """Round half up, tolerant of float noise (0.7 * 5 = 3.5 -> 4)."""
    return math.floor(x + 0.5 + 1e-9)


def quotas(n: int, h: float, mix: MixParams) -> tuple[int, int, int]:
    """(history, discovery, explore) card counts for a batch of n.

    history = round(h * n) and explore = round(start[2] * n), halves rounding
    up; discovery gets the rest. History is served first and explore is cut
    back if the two together exceed n, so discovery is never negative and the
    three always sum to n.
    """
    n = max(n, 0)
    history = min(_round(h * n), n)
    explore = min(_round(mix.start[2] * n), n - history)
    return history, n - history - explore, explore


class _Batch:
    """Films picked so far for one batch."""

    def __init__(self) -> None:
        self.rows: list[int] = []
        self.ids: set[int] = set()
        self.per_collection: dict[int, int] = {}
        self.cards: dict[str, list[Card]] = {k: [] for k in _FILL_ORDER}

    def __len__(self) -> int:
        return len(self.rows)


class DeckPolicy:
    """The deck policy ("deck-v1"); implements `Policy`. See the module
    docstring for the algorithm."""

    def __init__(
        self,
        items: ItemIndex,
        Xn: sp.csr_matrix,
        meta: ItemMeta,
        history: HistorySource,
        discovery: DiscoverySource,
        explore: ExploreSource,
        mix: MixParams = MixParams(),  # noqa: B008 (frozen dataclass)
        niche: NicheParams = NicheParams(),  # noqa: B008
        name: str = POLICY_VERSION,
    ) -> None:
        n = len(items.movie_ids)
        if Xn.shape[0] != n:
            raise ValueError("Xn must have one row per item")
        if len(meta.collection) != n:
            raise ValueError("meta must be aligned with items")
        self.items = items
        self.Xn = sp.csr_matrix(Xn)
        self.meta = meta
        self.sources: dict[str, Any] = {
            "history": history,
            "discovery": discovery,
            "explore": explore,
        }
        self.mix = mix
        self.niche = niche
        self.name = name

    def _fill(
        self,
        key: str,
        quota: int,
        size: int,
        state: UserState,
        scale: float,
        batch: _Batch,
    ) -> int:
        """Greedy MMR: take up to `quota` new films from the top `size` of
        source `key` into `batch`; returns how many were taken."""
        source = self.sources[key]
        pool: list[Card] = (
            source.rank(state, size)
            if key == "explore"
            else source.rank(state, size, scale)
        )
        if not pool or quota <= 0:
            return 0
        rows = self.items.rows([c.movie_id for c in pool])
        scores = np.array([0.0 if c.score is None else c.score for c in pool])
        span = float(scores.max() - scores.min())
        rel = (scores - scores.min()) / span if span > 0 else np.ones(len(pool))
        Xp = self.Xn[rows]
        maxcos = np.zeros(len(pool))
        if batch.rows:
            cross = (Xp @ self.Xn[batch.rows].T).toarray()
            maxcos = np.maximum(maxcos, cross.max(axis=1))
        coll = self.meta.collection[rows]
        cap = self.mix.max_per_collection
        lam = self.mix.mmr_lambda
        taken = np.array([c.movie_id in batch.ids for c in pool])
        filled = 0
        while filled < quota:
            ok = ~taken
            if cap > 0:
                full = [c for c, k in batch.per_collection.items() if k >= cap]
                if full:
                    ok &= ~np.isin(coll, full)
            if not ok.any():
                break
            value = np.where(ok, np.round(lam * rel - (1.0 - lam) * maxcos, 9), -np.inf)
            j = int(np.argmax(value))
            taken[j] = True
            card = pool[j]
            batch.rows.append(int(rows[j]))
            batch.ids.add(card.movie_id)
            if coll[j] >= 0:
                c = int(coll[j])
                batch.per_collection[c] = batch.per_collection.get(c, 0) + 1
            batch.cards[key].append(card)
            filled += 1
            sim = (Xp @ self.Xn[int(rows[j])].T).toarray().ravel()
            maxcos = np.maximum(maxcos, sim)
        return filled

    def next_cards(self, state: UserState, n: int) -> list[Card]:
        n_cand = len(state.candidates())
        n = min(n, n_cand)
        if n <= 0:
            return []
        scale = w_pop_scale(state, self.items, self.niche)
        h = history_share(state, self.mix)
        quota = dict(zip(_FILL_ORDER, quotas(n, h, self.mix), strict=True))
        factor = self.mix.pool_factor

        batch = _Batch()
        for key in _FILL_ORDER:
            if quota[key] > 0:
                self._fill(key, quota[key], quota[key] * factor, state, scale, batch)

        for key in _FALLBACK_ORDER:
            size = (n + len(batch)) * factor
            while len(batch) < n:
                self._fill(key, n - len(batch), size, state, scale, batch)
                if key != "discovery" or size >= n_cand:
                    break
                size = min(size * 2, n_cand)
            if len(batch) >= n:
                break
        return _interleave(batch.cards)


def _interleave(cards: Mapping[str, list[Card]]) -> list[Card]:
    """Merge the per-source lists (MMR pick order each) by a largest-remainder
    schedule: at step t (1-based) emit from the source whose ideal count
    `count * (t - 0.5) / total` is furthest ahead of what it has emitted; ties
    go to history, discovery, explore."""
    total = sum(len(v) for v in cards.values())
    emitted = dict.fromkeys(_FILL_ORDER, 0)
    out: list[Card] = []
    for t in range(1, total + 1):
        best, best_gap = "", -math.inf
        for key in _FILL_ORDER:
            if emitted[key] >= len(cards[key]):
                continue
            gap = round(len(cards[key]) * (t - 0.5) / total - emitted[key], 9)
            if gap > best_gap:
                best, best_gap = key, gap
        out.append(cards[best][emitted[best]])
        emitted[best] += 1
    return out


def build_deck_policy(
    items: ItemIndex,
    Xn: sp.csr_matrix,
    meta: ItemMeta,
    deck_cfg: Mapping[str, Any],
    adaptive: bool | None = None,
    name: str | None = None,
) -> DeckPolicy:
    """Build a full deck from the `deck:` block of params.yaml.

    The one place the profile, history, discovery, niche, explore and mix
    sections and the seed are wired together. ValueError on an unknown
    top-level key or an invalid section. `adaptive` overrides `mix.adaptive`
    when given; `name` defaults to "deck-v1" for an adaptive mix and
    "deck-fixed" for a fixed-ratio one.
    """
    unknown = sorted(set(deck_cfg) - _DECK_KEYS)
    if unknown:
        raise ValueError(f"unknown deck keys: {unknown}")
    seed = deck_cfg.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"deck.seed must be an int, got {seed!r}")
    batch_size = deck_cfg.get("batch_size", 20)
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError(f"deck.batch_size must be an int >= 1, got {batch_size!r}")
    mix = MixParams.from_cfg(deck_cfg.get("mix", {}))
    if adaptive is not None:
        mix = replace(mix, adaptive=adaptive)
    niche = NicheParams.from_cfg(deck_cfg.get("niche", {}))
    history = HistorySource(
        items, Xn, meta, HistoryParams.from_cfg(deck_cfg.get("history", {}))
    )
    discovery = DiscoverySource(
        items,
        Xn,
        DiscoveryParams.from_cfg(deck_cfg.get("discovery", {})),
        ProfileParams.from_cfg(deck_cfg.get("profile", {})),
        niche,
        seed=seed,
    )
    explore = ExploreSource(
        items, meta, ExploreParams.from_cfg(deck_cfg.get("explore", {})), seed=seed
    )
    if name is None:
        name = POLICY_VERSION if mix.adaptive else "deck-fixed"
    return DeckPolicy(items, Xn, meta, history, discovery, explore, mix, niche, name)
