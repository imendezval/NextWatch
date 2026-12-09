from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta

from apps.api.state import (
    ACTIONS,
    RERATE_ACTIONS,
    EventRecord,
    ImpressionRecord,
    ItemState,
    derive_states,
    is_resolved,
)

T0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
U, M = 1, 100


def ev(
    event_id: str,
    seq: int,
    action: str,
    supersedes: str | None = None,
    user_id: int = U,
    movie_id: int = M,
) -> EventRecord:
    ts = T0 + timedelta(minutes=seq)
    return EventRecord(
        event_id=event_id,
        seq=seq,
        user_id=user_id,
        movie_id=movie_id,
        action=action,
        client_ts=ts,
        server_ts=ts,
        supersedes_event_id=supersedes,
    )


def ts(seq: int) -> datetime:
    return T0 + timedelta(minutes=seq)


def one(events: list[EventRecord]) -> ItemState:
    states = derive_states(events)
    assert list(states) == [(U, M)]
    return states[(U, M)]


def summary(s: ItemState) -> tuple[str, str, bool, int, str, str]:
    return (s.seen, s.preference, s.on_watchlist, s.skip_count, s.action, s.event_id)


def test_constants() -> None:
    assert len(ACTIONS) == 13
    assert {"meh", "superstar", "watched_meh", "watched_superstar"} <= ACTIONS
    assert RERATE_ACTIONS == {
        "like",
        "dislike",
        "watchlist",
        "not_for_me",
        "meh",
        "superstar",
    }


def test_no_events_empty() -> None:
    assert derive_states([]) == {}


def test_like() -> None:
    s = one([ev("e1", 1, "like")])
    assert summary(s) == ("yes", "like", False, 0, "like", "e1")
    assert s.updated_at == ts(1)
    assert s.last_skip_at is None
    assert not is_resolved(ItemState(**{**s.__dict__, "action": "skip"}))
    assert is_resolved(s)


def test_dislike() -> None:
    assert summary(one([ev("e1", 1, "dislike")])) == (
        "yes",
        "dislike",
        False,
        0,
        "dislike",
        "e1",
    )


def test_watchlist() -> None:
    assert summary(one([ev("e1", 1, "watchlist")])) == (
        "no",
        "none",
        True,
        0,
        "watchlist",
        "e1",
    )


def test_not_for_me() -> None:
    s = one([ev("e1", 1, "not_for_me")])
    assert summary(s) == ("no", "not_for_me", False, 0, "not_for_me", "e1")


def test_skip() -> None:
    s = one([ev("e1", 1, "skip")])
    assert summary(s) == ("unknown", "none", False, 1, "skip", "e1")
    assert s.last_skip_at == ts(1)
    assert not is_resolved(s)


def test_skip_twice_and_three_times() -> None:
    s2 = one([ev("e1", 1, "skip"), ev("e2", 2, "skip")])
    assert summary(s2) == ("unknown", "none", False, 2, "skip", "e2")
    assert s2.last_skip_at == ts(2)
    s3 = one([ev("e1", 1, "skip"), ev("e2", 2, "skip"), ev("e3", 3, "skip")])
    assert summary(s3) == ("unknown", "none", False, 3, "skip", "e3")
    assert s3.last_skip_at == ts(3)


def test_skip_then_like_keeps_skip_count() -> None:
    s = one([ev("e1", 1, "skip"), ev("e2", 2, "like")])
    assert summary(s) == ("yes", "like", False, 1, "like", "e2")
    assert s.last_skip_at == ts(1)


def test_undo_of_each_action_removes_state() -> None:
    for action in ("like", "dislike", "watchlist", "not_for_me", "skip"):
        assert derive_states([ev("e1", 1, action), ev("u1", 2, "undo", "e1")]) == {}, (
            action
        )


def test_undo_of_watched_and_remove_reverts_to_watchlist() -> None:
    for action in ("watched_like", "watched_dislike", "watchlist_remove"):
        s = one(
            [ev("w", 1, "watchlist"), ev("e2", 2, action), ev("u", 3, "undo", "e2")]
        )
        assert summary(s) == ("no", "none", True, 0, "watchlist", "w"), action


def test_skip_like_undo_reverts_to_skip_state() -> None:
    s = one([ev("e1", 1, "skip"), ev("e2", 2, "like"), ev("u", 3, "undo", "e2")])
    assert summary(s) == ("unknown", "none", False, 1, "skip", "e1")
    assert s.last_skip_at == ts(1)
    assert s.updated_at == ts(1)


def test_undo_of_second_skip() -> None:
    s = one([ev("e1", 1, "skip"), ev("e2", 2, "skip"), ev("u", 3, "undo", "e2")])
    assert summary(s) == ("unknown", "none", False, 1, "skip", "e1")
    assert s.last_skip_at == ts(1)


def test_undo_targeting_undo_is_ignored() -> None:
    events = [ev("e1", 1, "like"), ev("u1", 2, "undo", "e1"), ev("u2", 3, "undo", "u1")]
    assert derive_states(events) == {}


def test_undo_with_unknown_target_is_noop() -> None:
    s = one([ev("e1", 1, "like"), ev("u1", 2, "undo", "nope")])
    assert summary(s) == ("yes", "like", False, 0, "like", "e1")


def test_rerate_to_each_action() -> None:
    expected = {
        "like": ("yes", "like", False),
        "dislike": ("yes", "dislike", False),
        "watchlist": ("no", "none", True),
        "not_for_me": ("no", "not_for_me", False),
        "meh": ("yes", "meh", False),
        "superstar": ("yes", "like", False),
    }
    for first in ("like", "dislike", "watchlist", "not_for_me", "meh", "superstar"):
        for new in RERATE_ACTIONS:
            s = one([ev("e1", 1, first), ev("r1", 2, new, "e1")])
            assert (s.seen, s.preference, s.on_watchlist) == expected[new]
            assert (s.skip_count, s.action, s.event_id) == (0, new, "r1")


def test_rerate_does_not_double_count_skips() -> None:
    s = one([ev("e1", 1, "skip"), ev("r1", 2, "like", "e1")])
    # The skip was superseded, so it no longer counts.
    assert summary(s) == ("yes", "like", False, 0, "like", "r1")


def test_undo_of_rerating_restores_earlier_rating() -> None:
    s = one(
        [ev("e1", 1, "like"), ev("r1", 2, "dislike", "e1"), ev("u", 3, "undo", "r1")]
    )
    assert summary(s) == ("yes", "like", False, 0, "like", "e1")


def test_rerate_chain_and_undo_latest() -> None:
    chain = [
        ev("e1", 1, "like"),
        ev("r1", 2, "dislike", "e1"),
        ev("r2", 3, "watchlist", "r1"),
    ]
    assert summary(one(chain)) == ("no", "none", True, 0, "watchlist", "r2")
    s = one([*chain, ev("u", 4, "undo", "r2")])
    assert summary(s) == ("yes", "dislike", False, 0, "dislike", "r1")


def test_watchlist_to_watched_like() -> None:
    s = one([ev("w", 1, "watchlist"), ev("x", 2, "watched_like")])
    assert summary(s) == ("yes", "like", False, 0, "watched_like", "x")


def test_watchlist_to_watched_dislike() -> None:
    s = one([ev("w", 1, "watchlist"), ev("x", 2, "watched_dislike")])
    assert summary(s) == ("yes", "dislike", False, 0, "watched_dislike", "x")


def test_watchlist_remove() -> None:
    s = one([ev("w", 1, "watchlist"), ev("x", 2, "watchlist_remove")])
    assert summary(s) == ("no", "none", False, 0, "watchlist_remove", "x")
    assert is_resolved(s)


def test_replay_follows_seq_not_input_order() -> None:
    events = [ev("e3", 3, "dislike", "e1"), ev("e1", 1, "like"), ev("e2", 2, "skip")]
    # e1 is superseded by e3; effective = e2 (seq 2), e3 (seq 3)
    s = one(events)
    assert summary(s) == ("yes", "dislike", False, 1, "dislike", "e3")
    assert one(list(reversed(events))) == s
    # Without supersede, later seq wins regardless of list order.
    flipped = [ev("b", 2, "dislike"), ev("a", 1, "like")]
    assert summary(one(flipped)) == ("yes", "dislike", False, 0, "dislike", "b")


def test_users_and_movies_do_not_interfere() -> None:
    events = [
        ev("a", 1, "like", user_id=1, movie_id=10),
        ev("b", 2, "dislike", user_id=2, movie_id=10),
        ev("c", 3, "watchlist", user_id=1, movie_id=11),
        ev(
            "d", 4, "undo", "a", user_id=2, movie_id=10
        ),  # wrong user's target: no effect on a
    ]
    states = derive_states(events)
    assert set(states) == {(1, 10), (2, 10), (1, 11)}
    assert states[(1, 10)].preference == "like"
    # "d" undoes "a" only within user 2/movie 10, where "a" does not exist: b stays.
    assert states[(2, 10)].preference == "dislike"
    assert states[(1, 11)].on_watchlist


def test_last_shown_at_is_max_per_pair() -> None:
    imps = [
        ImpressionRecord(U, M, ts(5)),
        ImpressionRecord(U, M, ts(9)),
        ImpressionRecord(U, M, ts(2)),
        ImpressionRecord(U, M + 1, ts(50)),
        ImpressionRecord(2, M, ts(60)),
    ]
    states = derive_states(
        [ev("e1", 1, "like"), ev("e2", 2, "like", movie_id=M + 2)], imps
    )
    assert states[(U, M)].last_shown_at == ts(9)
    assert states[(U, M + 2)].last_shown_at is None
    assert (U, M + 1) not in states  # impressions alone never create state


def test_property_global_equals_per_pair() -> None:
    rng = random.Random(1234)
    for _ in range(25):
        events: list[EventRecord] = []
        by_pair: dict[tuple[int, int], list[str]] = {}
        for seq in range(1, 41):
            user, movie = rng.randint(1, 2), rng.randint(1, 3)
            ids = by_pair.setdefault((user, movie), [])
            action = rng.choice(sorted(ACTIONS))
            target = rng.choice(ids) if ids and rng.random() < 0.5 else None
            if action == "undo" and target is None:
                target = rng.choice(ids) if ids else None
            event_id = f"e{seq}"
            ids.append(event_id)
            events.append(ev(event_id, seq, action, target, user, movie))
        rng.shuffle(events)
        combined = derive_states(events)
        per_pair: dict[tuple[int, int], ItemState] = {}
        for pair in {(e.user_id, e.movie_id) for e in events}:
            sub = [e for e in events if (e.user_id, e.movie_id) == pair]
            per_pair.update(derive_states(sub))
        assert combined == per_pair


# --- meh and superstar ------------------------------------------------------------------------


def test_meh_and_superstar_replay() -> None:
    meh = one([ev("e1", 1, "meh")])
    assert summary(meh) == ("yes", "meh", False, 0, "meh", "e1")
    assert not meh.superstar
    star = one([ev("e1", 1, "superstar")])
    assert summary(star) == ("yes", "like", False, 0, "superstar", "e1")
    assert star.superstar
    assert is_resolved(meh) and is_resolved(star)


def test_watched_meh_and_watched_superstar_resolve_the_watchlist() -> None:
    s = one([ev("w", 1, "watchlist"), ev("e2", 2, "watched_meh")])
    assert summary(s) == ("yes", "meh", False, 0, "watched_meh", "e2")
    assert not s.superstar
    s = one([ev("w", 1, "watchlist"), ev("e2", 2, "watched_superstar")])
    assert summary(s) == ("yes", "like", False, 0, "watched_superstar", "e2")
    assert s.superstar


def test_superstar_flag_is_cleared_by_every_other_rating() -> None:
    for action in ("like", "watched_like", "dislike", "watched_dislike", "meh"):
        s = one([ev("e1", 1, "superstar"), ev("e2", 2, action)])
        assert not s.superstar, action
    for action in ("watchlist", "not_for_me"):
        s = one([ev("e1", 1, "superstar"), ev("e2", 2, action)])
        assert not s.superstar and s.preference != "like", action
    # skip and watchlist_remove leave the flag alone
    for action in ("skip", "watchlist_remove"):
        s = one([ev("e1", 1, "superstar"), ev("e2", 2, action)])
        assert s.superstar and s.preference == "like", action


def test_like_rerate_removes_the_star_and_undo_restores_it() -> None:
    star = ev("e1", 1, "superstar")
    rerate = ev("e2", 2, "like", supersedes="e1")
    s = one([star, rerate])
    assert (s.preference, s.superstar, s.action) == ("like", False, "like")
    # Undoing the re-rate brings the superstar back.
    s = one([star, rerate, ev("u", 3, "undo", "e2")])
    assert (s.preference, s.superstar, s.action) == ("like", True, "superstar")
    # Re-rating a like up to superstar, and a superstar down to meh.
    s = one([ev("e1", 1, "like"), ev("e2", 2, "superstar", supersedes="e1")])
    assert (s.preference, s.superstar) == ("like", True)
    s = one([star, ev("e2", 2, "meh", supersedes="e1")])
    assert (s.preference, s.superstar) == ("meh", False)


def test_undo_of_new_ratings() -> None:
    for action in ("meh", "superstar"):
        assert derive_states([ev("e1", 1, action), ev("u1", 2, "undo", "e1")]) == {}
    for action in ("watched_meh", "watched_superstar"):
        s = one(
            [ev("w", 1, "watchlist"), ev("e2", 2, action), ev("u", 3, "undo", "e2")]
        )
        assert summary(s) == ("no", "none", True, 0, "watchlist", "w"), action
        assert not s.superstar
