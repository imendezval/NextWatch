# E002: Clustering experiments (M3.4)

**Experiment ID / date:** E002, 2026-11-29. Research track (decision D8): clustering ships only where it measurably beats plain nearest neighbours. This experiment only finds and measures candidate clusterings. Whether to adopt them is decided by the M3.5 harness test.

**Hypothesis:** The f1 item vectors (weighted text, genre, people, era, runtime, origin, collection and popularity blocks) contain stable, balanced clusters. After a TruncatedSVD to 100 dimensions, K-means with some K in {16, 32, 64, 128} gives labels that (a) are stable across seeds (mean pairwise ARI >= 0.6), (b) have no giant cluster (largest <= 10% of films), and (c) read as coherent on cluster cards. If yes, M3.5 can use the labels to diversify kNN lists.

**Data:**
- catalog_version: v1.1 (20,000 films), feature_version f1.
- MovieLens variant: none, item-only experiment (no user data, no ratings).
- git commit: 12d9edf plus the uncommitted M3.4 changes (the experiment code is `apps/cluster/experiments.py`).
- params hash: features `ed41329a24acf1a6a6b3531a00b0aff84f64c1a4fa1f89f1532ce986be8ceb98` (manifest); cluster params are the `cluster:` section of `params.yaml` (tracked by DVC, `dvc.lock`).

**Policy / model config:**
- `load_item_vectors` with the manifest block weights (sqrt-weighted columns), row L2-normalize, TruncatedSVD to 100 dims (explained variance 0.376), L2-normalize rows again so Euclidean K-means approximates cosine K-means.
- K-means: sklearn `KMeans` (full, not mini-batch), k-means++, `n_init=1` per seed, K in {16, 32, 64, 128}, 5 seeds each.
- HDBSCAN: sklearn `HDBSCAN`, `min_cluster_size=30`, `min_samples=10`, on the first 30 and on all 100 SVD dimensions (re-normalized).
- Silhouette: cosine, on one fixed random sample of 5,000 films, mean over the 5 seeds. Stability: mean pairwise ARI over the 10 seed pairs. HDBSCAN silhouette excludes noise.
- Choice rule: K qualifies when mean ARI >= 0.6 and the largest cluster is at most 10% of films in every seed. Among qualifying Ks take the best ARI; Ks within 0.02 ARI of it tie and the best silhouette wins. If none qualifies the verdict is "no clear structure".

**Split and seed:** No train/test split (unsupervised, item-only). SVD, sample and UMAP seed 0; K-means seeds 0 to 4. The written labels use seed 0.

**Baselines compared:** Shuffled labels with the same size distribution (silhouette -0.022; used for the block cohesion comparison below). No kNN baseline here; that comparison is M3.5.

**Results (+ confidence intervals), per-cohort notes:**

K-means, 5 seeds per K (stage runtime about 2 minutes on 4 CPUs). No confidence intervals: silhouette is a mean over 5 seeds on one fixed 5,000 film sample; the quantity that carries the verdict is the pairwise ARI.

| K | silhouette | stability (mean ARI) | largest cluster, seed 0 | largest cluster, worst seed | smallest / median / largest size (seed 0) | clusters < 20 films | inertia | qualifies |
|---|---|---|---|---|---|---|---|---|
| 16 | 0.125 | 0.534 | 8.6% | 10.8% | 595 / 1320 / 1724 | 0 | 10512 | no |
| 32 | 0.129 | 0.486 | 4.5% | 5.9% | 289 / 615 / 892 | 0 | 9387 | no |
| 64 | 0.137 | 0.473 | 2.6% | 2.9% | 86 / 308 / 527 | 0 | 8290 | no |
| 128 | 0.149 | 0.520 | 1.6% | 1.7% | 41 / 153 / 315 | 0 | 7198 | no |

HDBSCAN (min_cluster_size 30, min_samples 10):

| input | clusters | noise | silhouette (non-noise) | sizes (min / median / max) |
|---|---|---|---|---|
| first 30 SVD dims | 88 | 63.9% | 0.375 | 30 / 66 / 294 (1.5%) |
| all 100 SVD dims | 4 | 49.7% | 0.010 | 51 / 95 / 9823 (49.1%) |

**Reading the numbers.** Silhouette is low everywhere (0.12 to 0.15; shuffled labels give -0.02), so the clusters are only a little more separated than a partition of a continuous cloud would be. Stability is below the 0.6 bar at every K (0.47 to 0.53), and no K is clearly better: ARI dips at K=64 and rises again at K=128, so there is no natural K. HDBSCAN agrees. On 30 dims it keeps only 36% of films in 88 small tight groups (the high silhouette is partly selection: the noise points are exactly the ones that sit between groups). On all 100 dims it collapses to one blob holding half the films plus three tiny groups. Neither is a usable partition of the catalog.

**Chosen configuration:** none by the rule. Verdict: **no clear structure** at the stability bar of 0.6. The fallback (best ARI regardless of the rule) is K-means K=16, seed 0. Its labels are written to `data/features/clusters.parquet` (movie_id, cluster; 20,000 rows) so M3.5 can test them even though the rule is not met. K=16 does not even meet the share rule in its worst seed (10.8%). If M3.5 wants a finer partition the next candidate is K=128 (ARI 0.52, silhouette 0.149, no cluster above 1.7%), but a finer partition with ARI near 0.5 means about half of the pair assignments change between seeds.

**Cluster cards:** all 16 for the K=16 fallback are in [E002_cards.md](E002_cards.md) (genres, keywords by lift, 5 titles closest to the centroid with year). Examples, in the card format:

- Cluster 0 (1724 films): Horror 100%, Thriller 44%, Mystery 27%. Closest: Annabelle (2014); The Nun (2018); Eli (2019); The Curse of La Llorona (2019); The Visit (2015).
- Cluster 2 (1154 films): Family 90%, Adventure 61%, Animation 57%. Closest: Shrek the Third (2007); Horton Hears a Who! (2008); The SpongeBob SquarePants Movie (2004).
- Cluster 8 (729 films): Animation 70%, Action 57%, Science Fiction 43%; keywords shounen, Gojira, original video animation. Closest: Final Fantasy VII: Advent Children (2005); Pokemon Heroes (2002).
- Cluster 11 (937 films): Action 69%; keywords zatoichi, shaolin kung fu, spaghetti western. Closest: Golgo 13: Assignment Kowloon (1977); Death Duel (1977).

**UMAP (viewing only, not used for any decision):** 2D UMAP of the 100-dim vectors (n_neighbors 15, min_dist 0.1, cosine), coloured by the K=16 labels.

![UMAP coloured by K-means K=16 cluster](E002_umap.png)

The cloud has several small separated islands and two large continuous masses where colours overlap and mix. That matches the metrics: a few real pockets, otherwise a continuum.

**What drives the clusters.** For each cluster and block, cohesion is the mean within-cluster cosine of that block (squared centroid norm divided by the block weight). Compared with the same measure on shuffled labels:

| block | cohesion (K=16) | shuffled | ratio |
|---|---|---|---|
| genre | 0.569 | 0.240 | 2.4 |
| era | 0.477 | 0.243 | 2.0 |
| origin | 0.459 | 0.269 | 1.7 |
| pop | 0.277 | 0.201 | 1.4 |
| runtime | 0.192 | 0.169 | 1.1 |
| text | 0.0106 | 0.0074 | 1.4 |
| people | 0.0031 | 0.0012 | 2.5 |
| collection | 0.0006 | 0.0002 | 3.6 |

The clusters are cells of genre, era and origin. Text, people and collection vectors are very sparse, so their absolute cohesion is near zero for any grouping, and the ratios show only a weak pull. In the cards the strongest block is genre for 5 clusters, origin for 6 and era for 5 (by raw cohesion, which favours the dense blocks). Theme, cast and franchise, which are the signals kNN uses well, are not what K-means groups by.

**Failure examples:**
- Genre cells split by era and origin with no clean boundary. Drama is spread over clusters 4, 5, 6, 7 and 15 (2020s indie drama, 2010s drama, 2000s drama, 1960s to 70s European cinema, 1950s Hollywood), and Comedy over clusters 1, 3, 10, 12 and 14. A kNN list for a drama is often wholly inside one era cluster, which is what a diversity step would want to cut across, but the split is by decade of release rather than by anything a viewer would call a taste.
- Mixed clusters: cluster 13 (1633 films) mixes the Marvel and DC universes, black ops and British secret service into one blockbuster action cell (Maze Runner, Terminator: Dark Fate, Jurassic World, Vice); cluster 4 holds a music documentary keyword next to 2020s dramas.
- Arbitrary splits: the keyword cinepanettone (Italian Christmas comedy) is the top lift keyword of both cluster 1 and cluster 10; the seed-to-seed ARI of 0.53 says such splits move between runs.
- Keyword cards are weak evidence: the lift is large (x10 to x27) but each top keyword covers 0 to 2% of its cluster, so they show where small sub-groups sit, not what the cluster is about. Genres and the closest titles are the better description. (Shounen, cluster 8, 15% of the cluster, is the one clearly characteristic keyword.)
- Giant clusters: none in K-means (largest 8.6% at K=16). HDBSCAN on 100 dims is the giant-cluster failure (49% of films in one cluster).

**Decision:** Revise / no clear structure. By the documented rule no K-means configuration is adopted: stability is 0.47 to 0.53 against a 0.6 bar and silhouette is 0.12 to 0.15. HDBSCAN gives no usable partition either. The K=16, seed 0 fallback labels (`data/features/clusters.parquet`) are handed to M3.5 only as a cheap candidate to test; whether clustering is adopted in the product is decided by the M3.5 harness test against plain nearest neighbours (D8). These numbers do not predict that outcome either way.

**Next step:**
- M3.5: test the fallback labels (K=16) and, as a finer option, K=128 labels (rerun with `cluster.ks` restricted, seed 0) as a diversity constraint on kNN lists, against the baseline of plain kNN and against a simple rule such as "at most N per genre or decade".
- If a clustering is still wanted, try fixing the cause of low stability: cluster on the text and people blocks with lower weight on genre, era and origin, or cluster a kNN-graph community structure instead of Euclidean K-means.
- Only the SVD dimension (100) and the HDBSCAN prefix were tried; the sensitivity of ARI to `svd_dim` and to block weights is untested.
