import numpy as np

from apps.recsys.policy import (
    LABEL_ACTIONS,
    LIKE_ACTIONS,
    SEEN_ACTIONS,
    Action,
    Card,
    UserState,
)


def test_action_values_and_sets() -> None:
    assert Action.NOT_FOR_ME == "not_for_me"
    assert Action.SEEN_NEUTRAL == "seen_neutral"
    assert Action.SUPERSTAR == "superstar"
    assert SEEN_ACTIONS == {
        Action.LIKE,
        Action.SUPERSTAR,
        Action.DISLIKE,
        Action.SEEN_NEUTRAL,
    }
    assert LABEL_ACTIONS == {Action.LIKE, Action.SUPERSTAR, Action.DISLIKE}
    assert LIKE_ACTIONS == {Action.LIKE, Action.SUPERSTAR}


def test_card_defaults() -> None:
    card = Card(movie_id=3, source="pop")
    assert card.score is None


def test_user_state_shown_and_candidates() -> None:
    state = UserState(
        user_id=1,
        eligible=np.array([1, 2, 3, 5, 8], dtype=np.int64),
        feedback=[(2, Action.LIKE), (9, Action.SKIP), (5, Action.DISLIKE)],
    )
    assert state.shown == {2, 5, 9}
    assert state.candidates().tolist() == [1, 3, 8]
    assert state.seed == 0


def test_candidates_with_empty_feedback() -> None:
    state = UserState(user_id=1, eligible=np.array([4, 7], dtype=np.int64))
    assert state.shown == set()
    assert state.candidates().tolist() == [4, 7]
