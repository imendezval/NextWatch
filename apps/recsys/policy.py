"""Policy interface: every recommender implements `Policy.next_cards`."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

import numpy as np


class Action(StrEnum):
    """What a user did with a card.

    SEEN_NEUTRAL is simulator-only: the film was seen and rated between the
    dislike and like thresholds, so it is known as seen but carries no
    preference label. The app itself never produces it.
    """

    LIKE = "like"
    DISLIKE = "dislike"
    WATCHLIST = "watchlist"
    NOT_FOR_ME = "not_for_me"
    SKIP = "skip"
    SEEN_NEUTRAL = "seen_neutral"


SEEN_ACTIONS = frozenset({Action.LIKE, Action.DISLIKE, Action.SEEN_NEUTRAL})
LABEL_ACTIONS = frozenset({Action.LIKE, Action.DISLIKE})


@dataclass(frozen=True)
class Card:
    movie_id: int
    source: str
    score: float | None = None


@dataclass
class UserState:
    """Everything a policy may look at for one user.

    eligible: sorted unique int64 movie_ids the policy may show.
    feedback: (movie_id, action) in order; everything already shown or known.
    """

    user_id: int
    eligible: np.ndarray
    feedback: list[tuple[int, Action]] = field(default_factory=list)
    seed: int = 0

    @property
    def shown(self) -> set[int]:
        return {movie_id for movie_id, _ in self.feedback}

    def candidates(self) -> np.ndarray:
        """Eligible movie_ids not yet in feedback, sorted."""
        shown = np.fromiter(self.shown, dtype=np.int64)
        return self.eligible[~np.isin(self.eligible, shown)]


class Policy(Protocol):
    name: str

    def next_cards(self, state: UserState, n: int) -> list[Card]:
        """Return the next cards to show.

        Contract: at most n cards, distinct movie_ids, every one in
        state.eligible and not in state.shown, best first. Must be
        deterministic given (state, state.seed).
        """
        ...
