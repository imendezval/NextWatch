"""Offline metrics for policies, computed per user and then aggregated.

Every metric here is a per-user number; `aggregate` averages across users with
a bootstrap confidence interval. Nothing is pooled over cards, so a user who
swipes many cards does not outweigh a user who swipes few. The exception is
`coverage`, which is a property of the whole population by nature.

Every metrics table must report `pop_pct` (mean TMDB popularity percentile of
the shown cards) next to the quality metrics, as a popularity-bias monitor.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Collection, Iterable, Sequence
from typing import Any

import numpy as np

from apps.eval.simulator import ShownCard, SimUser
from apps.recsys.items import ItemIndex
from apps.recsys.policy import LABEL_ACTIONS, SEEN_ACTIONS, Action

NAN = float("nan")

# Row-L2-normalised item vectors aligned to ItemIndex rows: a numpy ndarray or
# a scipy.sparse matrix (scipy is never imported here).
Vectors = Any

SESSION_KEYS = (
    "history_yield",
    "label_yield",
    "watchlist_yield",
    "tail_watchlist_yield",
    "ild",
    "pop_pct",
)
COHORTS = ("mainstream", "middle", "niche")


def _gram(vectors: Vectors, rows: np.ndarray) -> np.ndarray:
    sub = vectors[rows]
    g = sub @ sub.T
    if hasattr(g, "toarray"):
        g = np.asarray(g.todense())
    return np.asarray(g, dtype=np.float64)


def intra_list_diversity(vectors: Vectors | None, rows: np.ndarray) -> float:
    """Mean pairwise cosine distance (1 - cos) among rows; NaN for < 2 rows."""
    if vectors is None or len(rows) < 2:
        return NAN
    g = _gram(vectors, rows)
    iu = np.triu_indices(len(rows), k=1)
    return float(np.mean(1.0 - g[iu]))


def _pop_pct(items: ItemIndex, movie_ids: Sequence[int]) -> float:
    if len(movie_ids) == 0:
        return NAN
    return float(items.popularity_pct[items.rows(list(movie_ids))].mean())


def session_metrics(
    cards: Sequence[ShownCard],
    items: ItemIndex,
    vectors: Vectors | None,
    tail_pct: float = 0.5,
) -> dict[str, float]:
    """Metrics of one user's simulated session.

    history_yield: seen cards (like, dislike, seen_neutral) per 100 cards.
    label_yield: like or dislike per 100 cards.
    watchlist_yield: watchlist per 100 cards (discovery hits in the session).
    tail_watchlist_yield: watchlist cards on tail films (popularity_pct <
        tail_pct) per 100 cards; all cards are in the denominator.
    ild: mean over batches (grouped by ShownCard.round) of the mean pairwise
        cosine distance within the batch; batches with < 2 cards are ignored,
        NaN if none or if vectors is None.
    pop_pct: mean popularity percentile over all shown cards.
    """
    n = len(cards)
    if n == 0:
        return {k: NAN for k in SESSION_KEYS}
    actions = [c.action for c in cards]
    is_tail = items.popularity_pct[items.rows([c.movie_id for c in cards])] < tail_pct
    n_tail_watch = sum(
        a == Action.WATCHLIST and bool(t) for a, t in zip(actions, is_tail, strict=True)
    )
    batches: dict[int, list[int]] = defaultdict(list)
    for c in cards:
        batches[c.round].append(c.movie_id)
    ilds = []
    for ids in batches.values():
        if len(ids) >= 2:
            d = intra_list_diversity(vectors, items.rows(ids))
            if not math.isnan(d):
                ilds.append(d)
    return {
        "history_yield": 100.0 * sum(a in SEEN_ACTIONS for a in actions) / n,
        "label_yield": 100.0 * sum(a in LABEL_ACTIONS for a in actions) / n,
        "watchlist_yield": 100.0 * sum(a == Action.WATCHLIST for a in actions) / n,
        "tail_watchlist_yield": 100.0 * n_tail_watch / n,
        "ild": float(np.mean(ilds)) if ilds else NAN,
        "pop_pct": _pop_pct(items, [c.movie_id for c in cards]),
    }


def source_metrics(cards: Sequence[ShownCard]) -> dict[str, float]:
    """Per-source breakdown of one user's session.

    For each distinct `ShownCard.source` s in the session: `share:{s}` (fraction
    of the cards, 0 to 1), `history_yield:{s}` and `watchlist_yield:{s}` (per 100
    cards of that source). A source absent from the session has no keys at all
    (not NaN, not 0), so `aggregate` averages each key over the users that had
    that source. An empty session gives an empty dict.
    """
    n = len(cards)
    by_source: dict[str, list[Action]] = defaultdict(list)
    for c in cards:
        by_source[c.source].append(c.action)
    out: dict[str, float] = {}
    for s in sorted(by_source):
        actions = by_source[s]
        m = len(actions)
        out[f"share:{s}"] = m / n
        out[f"history_yield:{s}"] = 100.0 * sum(a in SEEN_ACTIONS for a in actions) / m
        out[f"watchlist_yield:{s}"] = (
            100.0 * sum(a == Action.WATCHLIST for a in actions) / m
        )
    return out


def ranking_metrics(
    ranked: Sequence[int],
    relevant: Collection[int],
    k: int,
    items: ItemIndex,
    vectors: Vectors | None,
    tail_pct: float = 0.5,
) -> dict[str, float]:
    """Discovery metrics of one user's top-k list against post-cutoff films.

    recall_at_k = hits in top k / |relevant|. It is NaN when `relevant` is
    empty (as are ndcg and hit rate); such users must be excluded upstream,
    and `aggregate` drops NaN values.
    ndcg_at_k uses binary relevance, DCG = sum 1/log2(rank + 1) with rank
    starting at 1, ideal over min(|relevant|, k).
    tail_recall_at_k = hits on tail relevant films / number of tail relevant
    films (tail: popularity_pct < tail_pct); NaN when the user has none.
    ild and pop_pct describe the top-k list itself.
    """
    top = list(ranked[:k])
    rel = set(relevant)
    out: dict[str, float] = {
        "ild": intra_list_diversity(vectors, items.rows(top)) if top else NAN,
        "pop_pct": _pop_pct(items, top),
    }
    if not rel:
        out.update(
            recall_at_k=NAN, ndcg_at_k=NAN, hit_rate_at_k=NAN, tail_recall_at_k=NAN
        )
        return out
    gains = [1.0 if m in rel else 0.0 for m in top]
    hits = sum(gains)
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), k)))
    out["recall_at_k"] = hits / len(rel)
    out["ndcg_at_k"] = dcg / ideal if ideal > 0 else 0.0
    out["hit_rate_at_k"] = 1.0 if hits > 0 else 0.0
    tail_rel = {m for m in rel if _is_tail(items, m, tail_pct)}
    out["tail_recall_at_k"] = (
        len(tail_rel.intersection(top)) / len(tail_rel) if tail_rel else NAN
    )
    return out


def _is_tail(items: ItemIndex, movie_id: int, tail_pct: float) -> bool:
    """True if the film is in the index and its popularity_pct < tail_pct."""
    pos = int(np.searchsorted(items.movie_ids, movie_id))
    if pos >= len(items.movie_ids) or items.movie_ids[pos] != movie_id:
        return False
    return bool(items.popularity_pct[pos] < tail_pct)


def coverage(shown_lists: Iterable[Iterable[int]], n_catalog: int) -> float:
    """Catalog coverage: |union of all shown movie_ids| / n_catalog.

    Aggregate across users by nature (it is not a per-user number), so it has
    no confidence interval over users.
    """
    union: set[int] = set()
    for lst in shown_lists:
        union.update(int(m) for m in lst)
    return len(union) / n_catalog if n_catalog > 0 else NAN


def user_pop_score(user: SimUser, items: ItemIndex, like_threshold: float) -> float:
    """Niche score of a user: mean popularity_pct of what they like.

    Mean over the films in `user.pre` rated >= like_threshold that are in the
    index; with none of those, mean over all `user.pre` films in the index; NaN
    if there are none at all. Only the pre-cutoff history is used, so nothing
    after the cutoff leaks into the score. A high score means a mainstream taste.
    """
    ids = np.fromiter(user.pre, dtype=np.int64, count=len(user.pre))
    ratings = np.fromiter(user.pre.values(), dtype=np.float64, count=len(user.pre))
    in_index = np.isin(ids, items.movie_ids)
    ids, ratings = ids[in_index], ratings[in_index]
    liked = ids[ratings >= like_threshold]
    chosen = liked if liked.size else ids
    if chosen.size == 0:
        return NAN
    return float(items.popularity_pct[items.rows(chosen)].mean())


def cohort_thresholds(scores: Sequence[float]) -> tuple[float, float]:
    """(low, high) = the 1/3 and 2/3 quantiles of the non-NaN scores; NaN, NaN if none."""
    v = np.asarray(scores, dtype=np.float64)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return (NAN, NAN)
    lo, hi = np.quantile(v, [1 / 3, 2 / 3])
    return (float(lo), float(hi))


def cohort_labels(scores: Sequence[float]) -> list[str]:
    """Tercile cohorts of user scores: mainstream / middle / niche.

    Terciles are taken over the non-NaN scores (`cohort_thresholds`). Cohorts
    are ordered by score, niche (lowest) < middle < mainstream (highest); a
    score equal to a threshold goes to the lower cohort: score <= low is
    niche, score <= high is middle, anything above is mainstream. NaN scores
    are middle. Deterministic, and independent of the order of the scores.
    """
    lo, hi = cohort_thresholds(scores)
    out: list[str] = []
    for x in scores:
        if math.isnan(x):
            out.append("middle")
        elif x <= lo:
            out.append("niche")
        elif x <= hi:
            out.append("middle")
        else:
            out.append("mainstream")
    return out


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    n_boot: int,
    seed: int,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """(mean, low, high): percentile bootstrap over users.

    NaN values are dropped. Deterministic for a given seed. Empty input gives
    (nan, nan, nan); a single value gives (v, v, v).
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return (NAN, NAN, NAN)
    mean = float(v.mean())
    if v.size == 1:
        return (mean, mean, mean)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    chunk = max(1, 2_000_000 // v.size)
    for start in range(0, n_boot, chunk):
        stop = min(n_boot, start + chunk)
        idx = rng.integers(0, v.size, size=(stop - start, v.size))
        means[start:stop] = v[idx].mean(axis=1)
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return (mean, float(low), float(high))


def aggregate(
    per_user: list[dict[str, float]], n_boot: int, seed: int
) -> dict[str, dict[str, float]]:
    """Per-user metric dicts -> {metric: {mean, ci_low, ci_high, n_users}}.

    Each user contributes one value per metric (NaN values are dropped and
    not counted in n_users); never pooled over cards.
    """
    names: list[str] = []
    for row in per_user:
        for k in row:
            if k not in names:
                names.append(k)
    out: dict[str, dict[str, float]] = {}
    for name in names:
        vals = [
            row[name] for row in per_user if name in row and not math.isnan(row[name])
        ]
        mean, lo, hi = bootstrap_ci(vals, n_boot, seed)
        out[name] = {
            "mean": mean,
            "ci_low": lo,
            "ci_high": hi,
            "n_users": float(len(vals)),
        }
    return out
