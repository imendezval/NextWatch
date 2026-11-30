"""Cluster-diversified kNN: cap the number of cards per cluster in a deck.

The clusters are an unsupervised partition of the item vectors (M3.4). The
K=16 labels in `data/features/clusters.parquet` are a fallback: M3.4 found no
clear structure, and those labels are genre x era x origin cells. Whether the
cap helps is decided by the harness test (M3.5), not by this module.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from apps.recsys.items import ItemIndex
from apps.recsys.knn import KnnPolicy
from apps.recsys.policy import Card, UserState

_COLD_SUFFIX = ":cold"


def load_clusters(path: Path | str, items: ItemIndex) -> np.ndarray:
    """Cluster label per ItemIndex row, from a (movie_id, cluster) parquet.

    Raises ValueError if any catalog film has no label. Labels for films
    outside the index are ignored.
    """
    df = pd.read_parquet(path, columns=["movie_id", "cluster"])
    if df["movie_id"].duplicated().any():
        raise ValueError("clusters file has duplicate movie_ids")
    labels = df.set_index("movie_id")["cluster"].reindex(items.movie_ids)
    if labels.isna().any():
        missing = items.movie_ids[labels.isna().to_numpy()]
        raise ValueError(
            f"{len(missing)} catalog films have no cluster label, "
            f"e.g. {missing[:5].tolist()}"
        )
    return labels.to_numpy(dtype=np.int64)


class DiversifiedKnnPolicy:
    """kNN deck with at most `max_per_cluster` cards per cluster.

    Takes the top `n * pool_factor` kNN cards (score order, including kNN's
    cold-start popularity fallback), walks them in order and accepts a card
    while its cluster holds fewer than `max_per_cluster` accepted cards. If
    fewer than n cards pass, the remaining pool cards fill the deck in score
    order, so the deck is full whenever the pool is. Accepted cards keep
    their kNN score order.
    """

    def __init__(
        self,
        knn: KnnPolicy,
        clusters: np.ndarray,
        pool_factor: int = 5,
        max_per_cluster: int = 3,
        name: str = "knn-diverse",
    ) -> None:
        clusters = np.asarray(clusters)
        if clusters.shape != (len(knn.items.movie_ids),):
            raise ValueError("clusters must have one label per ItemIndex row")
        if pool_factor < 1 or max_per_cluster < 1:
            raise ValueError("pool_factor and max_per_cluster must be >= 1")
        self.knn = knn
        self.clusters = clusters
        self.pool_factor = pool_factor
        self.max_per_cluster = max_per_cluster
        self.name = name

    def next_cards(self, state: UserState, n: int) -> list[Card]:
        if n <= 0:
            return []
        pool = self.knn.next_cards(state, n * self.pool_factor)
        if not pool:
            return []
        source = (
            f"{self.name}{_COLD_SUFFIX}"
            if pool[0].source.endswith(_COLD_SUFFIX)
            else self.name
        )
        labels = self.clusters[self.knn.items.rows([c.movie_id for c in pool])]
        counts: dict[int, int] = {}
        accepted: list[int] = []
        for i, label in enumerate(labels.tolist()):
            if len(accepted) == n:
                break
            if counts.get(label, 0) < self.max_per_cluster:
                counts[label] = counts.get(label, 0) + 1
                accepted.append(i)
        if len(accepted) < n:
            taken = set(accepted)
            accepted += [i for i in range(len(pool)) if i not in taken][
                : n - len(accepted)
            ]
            accepted.sort()
        return [Card(pool[i].movie_id, source, pool[i].score) for i in accepted]
