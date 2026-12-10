"""Gesture simulator: turns a MovieLens user's ratings into swipe labels.

Per-user time split at a cutoff. Eligibility at the cutoff is computed by the
caller as `items.eligible_at(user.cutoff_ts)`; nothing after the cutoff may
feed what a policy sees.

Mapping (see `SimUser.label`):
- rated before the cutoff, superstar_threshold set and rating >= it: superstar
- rated before the cutoff, rating >= like_threshold: like
- rated before the cutoff, rating <= dislike_threshold: dislike
- rated before the cutoff, in between: seen_neutral (seen, no preference label)
- rated at/after the cutoff: watchlist (unseen at the cutoff but will be watched)
- anything else: skip (MovieLens cannot tell disinterest from never having
  come across a film, so the simulator never produces not_for_me)
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from apps.recsys.policy import Action, Card, Policy, UserState


@dataclass(frozen=True)
class SimParams:
    like_threshold: float = 4.0
    dislike_threshold: float = 2.5
    cutoff_quantile: float = 0.8
    superstar_threshold: float | None = None


@dataclass(frozen=True)
class SimUser:
    """One user split at a cutoff.

    pre: movie_id -> rating for films rated strictly before cutoff_ts, in
        time order (timestamp, then movie_id); dict order is meaningful.
    post: movie_ids rated at or after cutoff_ts. Never shown to a policy as
        feedback; only used for labels and ranking relevance.
    """

    user_id: int
    cutoff_ts: int
    pre: dict[int, float]
    post: frozenset[int]
    params: SimParams = field(default_factory=SimParams)

    def label(self, movie_id: int, params: SimParams | None = None) -> Action:
        p = params or self.params
        rating = self.pre.get(movie_id)
        if rating is not None:
            if p.superstar_threshold is not None and rating >= p.superstar_threshold:
                return Action.SUPERSTAR
            if rating >= p.like_threshold:
                return Action.LIKE
            if rating <= p.dislike_threshold:
                return Action.DISLIKE
            return Action.SEEN_NEUTRAL
        if movie_id in self.post:
            return Action.WATCHLIST
        return Action.SKIP


@dataclass(frozen=True)
class ShownCard:
    movie_id: int
    action: Action
    round: int
    position: int
    source: str


def split_user(user_id: int, ratings: pd.DataFrame, params: SimParams) -> SimUser:
    """Split ratings (movie_id, rating, timestamp) at the user's cutoff.

    Rows are sorted by (timestamp, movie_id). A movie rated twice keeps its
    latest row. cutoff_ts is the timestamp at position int(q * n), clamped to
    n - 1; pre is timestamp < cutoff_ts, post is timestamp >= cutoff_ts.
    """
    if len(ratings) == 0:
        raise ValueError(f"user {user_id} has no ratings")
    df = ratings[["movie_id", "rating", "timestamp"]].sort_values(
        ["timestamp", "movie_id"], kind="stable"
    )
    df = df.drop_duplicates("movie_id", keep="last")
    n = len(df)
    idx = min(int(params.cutoff_quantile * n), n - 1)
    ts = df["timestamp"].to_numpy(dtype=np.int64)
    movie_ids = df["movie_id"].to_numpy(dtype=np.int64)
    cutoff_ts = int(ts[idx])
    before = ts < cutoff_ts
    pre = {
        int(m): float(r)
        for m, r in zip(movie_ids[before], df["rating"].to_numpy()[before])
    }
    post = frozenset(int(m) for m in movie_ids[~before])
    return SimUser(
        user_id=user_id, cutoff_ts=cutoff_ts, pre=pre, post=post, params=params
    )


def history_feedback(
    user: SimUser, params: SimParams | None = None
) -> list[tuple[int, Action]]:
    """All pre-cutoff films with their mapped action, in time order."""
    return [(m, user.label(m, params)) for m in user.pre]


def _validate(
    policy: Policy, cards: list[Card], state: UserState, n: int, eligible_set: set[int]
) -> None:
    name = policy.name
    if len(cards) > n:
        raise ValueError(
            f"policy {name!r} returned {len(cards)} cards, more than n={n}"
        )
    shown = state.shown
    seen: set[int] = set()
    for card in cards:
        mid = card.movie_id
        if mid in seen:
            raise ValueError(f"policy {name!r} returned duplicate movie_id {mid}")
        if mid not in eligible_set:
            raise ValueError(f"policy {name!r} returned ineligible movie_id {mid}")
        if mid in shown:
            raise ValueError(f"policy {name!r} returned already-shown movie_id {mid}")
        seen.add(mid)


def run_session(
    policy: Policy,
    user: SimUser,
    eligible: np.ndarray,
    batch_size: int,
    n_rounds: int,
    seed: int,
) -> list[ShownCard]:
    """Cold-start session: feedback starts empty and grows with each round."""
    eligible_set = {int(m) for m in eligible}
    feedback: list[tuple[int, Action]] = []
    out: list[ShownCard] = []
    for rnd in range(n_rounds):
        state = UserState(user.user_id, eligible, feedback, seed)
        cards = policy.next_cards(state, batch_size)
        _validate(policy, cards, state, batch_size, eligible_set)
        if not cards:
            break
        for pos, card in enumerate(cards):
            action = user.label(card.movie_id)
            feedback.append((card.movie_id, action))
            out.append(ShownCard(card.movie_id, action, rnd, pos, card.source))
    return out


def rank_for_user(
    policy: Policy, user: SimUser, eligible: np.ndarray, k: int, seed: int
) -> list[int]:
    """Rank mode: the policy sees the pre-cutoff history and returns top k.

    Pre-cutoff films outside `eligible` are still given as feedback, so they
    are excluded from the ranking and inform the profile.
    """
    state = UserState(user.user_id, eligible, history_feedback(user), seed)
    cards = policy.next_cards(state, k)
    _validate(policy, cards, state, k, {int(m) for m in eligible})
    return [c.movie_id for c in cards]


def relevant_for_ranking(
    user: SimUser, eligible: Collection[int] | np.ndarray
) -> frozenset[int]:
    """Post-cutoff films that are in eligible."""
    eligible_set = {int(m) for m in eligible}
    return frozenset(m for m in user.post if m in eligible_set)
