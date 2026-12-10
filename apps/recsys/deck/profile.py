"""Multi-interest taste profile (M5.1, profile_version "p2").

Pure and deterministic: the profile is a function of (feedback, items, Xn,
params, seed), rebuilt on every request. Nothing is trained or stored.

Positives (like, superstar, watchlist, and seen_neutral "Meh" at a tiny
weight) are clustered into k interest centroids so a user who likes sci-fi and
romcoms gets two interests, not one blurry average. A superstar weighs
`w_superstar` (about 2 likes). Dislikes and not_for_me films become negative
anchors with their own weight and radius. Skips are dropped before anything
else. Seen films always join `seen_rows`; with `w_meh == 0` a seen_neutral film
joins nothing else.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import scipy.sparse as sp  # type: ignore[import-untyped]
from sklearn.cluster import KMeans  # type: ignore[import-untyped]
from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

from apps.recsys.items import ItemIndex
from apps.recsys.policy import SEEN_ACTIONS, Action, UserState

_KMEANS_N_INIT = 3
_KMEANS_MAX_ITER = 50  # cap: the profile is rebuilt per request


@dataclass(frozen=True)
class ProfileParams:
    """Tunables of the profile; mirrors `params.yaml` `deck.profile`.

    dislike_radius / nfm_radius: cosine to an anchor at or above which its
    penalty applies. not_for_me is weaker (lower weight) and wider (lower
    cosine threshold) than dislike.
    w_superstar / w_meh: positive weight of a superstar and of a seen_neutral
    ("Meh") film, relative to a like at 1.0. Meh joins the positives only when
    w_meh > 0; w_superstar=1, w_meh=0 reproduces the pre-p2 profile.
    max_neg_anchors: only the most recent dislike / not_for_me films (by the
    position of their last action in feedback) become anchors; bounds the
    per-request cost of the discovery penalty.
    """

    version: str = "p2"
    max_k: int = 5
    likes_per_interest: int = 5
    w_watchlist: float = 0.5
    w_superstar: float = 2.0
    w_meh: float = 0.1
    w_dislike: float = 1.0
    dislike_radius: float = 0.6
    nfm_weight: float = 0.5
    nfm_radius: float = 0.45
    max_neg_anchors: int = 100

    @classmethod
    def from_cfg(cls, cfg: Mapping[str, Any]) -> ProfileParams:
        """Build from the `deck.profile` dict; ValueError on unknown keys or
        out-of-range values. Missing keys keep their defaults."""
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(cfg) - known)
        if unknown:
            raise ValueError(f"unknown profile params: {unknown}")
        p = cls(**dict(cfg))
        if not isinstance(p.version, str) or not p.version:
            raise ValueError("profile.version must be a non-empty string")
        for name in ("max_k", "likes_per_interest", "max_neg_anchors"):
            v = getattr(p, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"profile.{name} must be an int >= 1, got {v!r}")
        for name in ("w_watchlist", "w_superstar", "w_meh", "w_dislike", "nfm_weight"):
            v = getattr(p, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
                raise ValueError(f"profile.{name} must be a number >= 0, got {v!r}")
        for name in ("dislike_radius", "nfm_radius"):
            v = getattr(p, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"profile.{name} must be a number, got {v!r}")
            if not 0.0 < v <= 1.0:
                raise ValueError(f"profile.{name} must be in (0, 1], got {v!r}")
        return p


@dataclass(frozen=True)
class TasteProfile:
    """What the discovery source needs to know about one user.

    interests: (k, d) float64, rows L2-normalized, ordered by descending
        mass; shape (0, d) when the user has no positives.
    interest_mass: (k,) summed sample weight of each interest's members.
    neg_rows / neg_weights / neg_radii: negative anchors (dislikes first, then
        not_for_me), deduplicated, with per-anchor weight and radius.
    seen_rows: item rows of like / superstar / dislike / seen_neutral films in
        feedback order, deduplicated.
    """

    version: str
    interests: np.ndarray
    interest_mass: np.ndarray
    neg_rows: np.ndarray
    neg_weights: np.ndarray
    neg_radii: np.ndarray
    seen_rows: np.ndarray


def latest_actions(feedback: Sequence[tuple[int, Action]]) -> dict[int, Action]:
    """movie_id -> last action ("last action wins"), in the order of each
    film's last occurrence in `feedback`."""
    out: dict[int, Action] = {}
    for movie_id, action in feedback:
        out.pop(movie_id, None)
        out[movie_id] = action
    return out


def _l2_rows(M: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    return np.divide(M, norms, out=np.zeros_like(M), where=norms > 0)


def _interest_order(centroids: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """Descending mass, then ascending argmax column, then descending peak
    value: independent of KMeans label numbering."""
    peak_col = centroids.argmax(axis=1)
    peak_val = np.round(centroids.max(axis=1), 9)
    return np.lexsort((-peak_val, peak_col, -np.round(mass, 9)))


def build_profile(
    state: UserState,
    items: ItemIndex,
    Xn: sp.csr_matrix,
    params: ProfileParams = ProfileParams(),
    seed: int = 0,
) -> TasteProfile:
    """Build the taste profile of `state` over the normalized item matrix `Xn`.

    Skips are dropped before "last action wins" (a like followed by a skip is
    still a like). Films not in `items` are ignored. k = min(max_k,
    n_likes // likes_per_interest) where n_likes counts like and superstar
    films (not meh, not watchlist), at least 1 with any positive and at most
    the number of distinct positive films; k = 1 is the weighted mean, k > 1
    a weighted KMeans on the sparse positive rows (sorted by item row, so the
    result does not depend on feedback order). Clusters with no mass or a zero
    centroid are dropped. Same state, params and seed give identical arrays.
    """
    d = int(Xn.shape[1])
    latest = latest_actions([(m, a) for m, a in state.feedback if a != Action.SKIP])
    ids = np.fromiter(latest.keys(), dtype=np.int64, count=len(latest))
    acts = list(latest.values())
    if len(ids) and len(items.movie_ids):
        pos = np.minimum(
            np.searchsorted(items.movie_ids, ids), len(items.movie_ids) - 1
        )
        in_index = items.movie_ids[pos] == ids
    else:
        pos = np.zeros(len(ids), dtype=np.int64)
        in_index = np.zeros(len(ids), dtype=bool)
    rows = pos.astype(np.int64)

    def rows_of(*wanted: Action) -> np.ndarray:
        keep = [i for i, a in enumerate(acts) if in_index[i] and a in wanted]
        return rows[keep]

    like_rows = rows_of(Action.LIKE)
    star_rows = rows_of(Action.SUPERSTAR)
    wl_rows = rows_of(Action.WATCHLIST)
    meh_rows = rows_of(Action.SEEN_NEUTRAL) if params.w_meh > 0 else rows[:0]
    # Most recent negatives only; `latest` is ordered by last action.
    neg = [
        i
        for i, a in enumerate(acts)
        if in_index[i] and a in (Action.DISLIKE, Action.NOT_FOR_ME)
    ][-params.max_neg_anchors :]
    dis_rows = rows[[i for i in neg if acts[i] == Action.DISLIKE]]
    nfm_rows = rows[[i for i in neg if acts[i] == Action.NOT_FOR_ME]]
    seen = [i for i, a in enumerate(acts) if in_index[i] and a in SEEN_ACTIONS]

    pos_rows = np.concatenate([like_rows, star_rows, wl_rows, meh_rows])
    pos_w = np.concatenate(
        [
            np.ones(len(like_rows)),
            np.full(len(star_rows), params.w_superstar),
            np.full(len(wl_rows), params.w_watchlist),
            np.full(len(meh_rows), params.w_meh),
        ]
    )
    order = np.argsort(pos_rows, kind="stable")
    pos_rows, pos_w = pos_rows[order], pos_w[order]

    interests = np.empty((0, d), dtype=np.float64)
    mass = np.empty(0, dtype=np.float64)
    if len(pos_rows):
        n_likes = len(like_rows) + len(star_rows)
        k = min(params.max_k, n_likes // params.likes_per_interest)
        k = min(max(k, 1), len(pos_rows))
        # float64 + canonical format: sklearn re-validates sparse input many
        # times in k-means++, and this halves its cost.
        Xp = sp.csr_matrix(Xn[pos_rows], dtype=np.float64)
        Xp.sum_duplicates()
        if k == 1 or float(pos_w.sum()) <= 0.0:
            centroids = np.asarray(Xp.T @ pos_w, dtype=np.float64).reshape(1, d)
            labels = np.zeros(len(pos_rows), dtype=np.int64)
            k = 1
        else:
            km = KMeans(
                n_clusters=k,
                n_init=_KMEANS_N_INIT,
                max_iter=_KMEANS_MAX_ITER,
                random_state=seed,
            )
            # A per-request k-means on a few hundred rows gains nothing from threads and
            # suffers from oversubscription in a server.
            with threadpool_limits(limits=1, user_api="openmp"):
                km.fit(Xp, sample_weight=pos_w)
            centroids = np.asarray(km.cluster_centers_, dtype=np.float64)
            labels = np.asarray(km.labels_, dtype=np.int64)
        centroids = _l2_rows(centroids)
        mass_all = np.bincount(labels, weights=pos_w, minlength=k).astype(np.float64)
        keep_k = (mass_all > 0) & (np.linalg.norm(centroids, axis=1) > 0)
        centroids, mass_all = centroids[keep_k], mass_all[keep_k]
        if len(centroids):
            o = _interest_order(centroids, mass_all)
            interests, mass = centroids[o], mass_all[o]

    neg_rows = np.concatenate([dis_rows, nfm_rows]).astype(np.int64)
    neg_weights = np.concatenate(
        [
            np.full(len(dis_rows), params.w_dislike),
            np.full(len(nfm_rows), params.nfm_weight),
        ]
    ).astype(np.float64)
    neg_radii = np.concatenate(
        [
            np.full(len(dis_rows), params.dislike_radius),
            np.full(len(nfm_rows), params.nfm_radius),
        ]
    ).astype(np.float64)

    return TasteProfile(
        version=params.version,
        interests=interests,
        interest_mass=mass,
        neg_rows=neg_rows,
        neg_weights=neg_weights,
        neg_radii=neg_radii,
        seen_rows=rows[seen].astype(np.int64),
    )


def interest_scores(
    profile: TasteProfile, Xn: sp.csr_matrix, rows: np.ndarray
) -> np.ndarray:
    """Max over interests of cos(p_k, Xn[row]) for each row, float64; zeros
    when the profile has no interests."""
    rows = np.asarray(rows, dtype=np.int64)
    if profile.interests.shape[0] == 0 or len(rows) == 0:
        return np.zeros(len(rows), dtype=np.float64)
    # Multiply in Xn's own dtype (float32 in practice: no upcast copy of the
    # sparse matrix), then widen. Slicing copies, so a large `rows` is cheaper
    # to score over the whole catalog and index afterwards.
    C = profile.interests.T.astype(Xn.dtype)
    if 4 * len(rows) >= Xn.shape[0]:
        sims = np.asarray(Xn @ C)[rows]
    else:
        sims = np.asarray(Xn[rows] @ C)
    return sims.astype(np.float64).max(axis=1)
