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

## M3.5: cluster-diversified kNN (item-only check)

**Hypothesis (D8):** capping the number of cards per cluster in a kNN deck raises diversity and coverage at (near) equal relevance, and could help cold start or explanations. Whether it does is decided on MovieLens users in the harness (M2.R); MovieLens is not available yet, so this section holds only what can be computed without users.

**Policy:** `DiversifiedKnnPolicy` (`apps/recsys/diversified.py`). Take the top `n * pool_factor` kNN cards, walk them in score order, accept a card while its cluster has fewer than `max_per_cluster` accepted cards, then fill any shortfall from the rest of the pool in score order. Params: `recsys.diversify` (pool_factor 5, max_per_cluster 3). The clusters are the K=16, seed 0 fallback labels from M3.4. M3.4 found no clear structure (ARI about 0.5), and those labels are genre x era x origin cells, so the cap is a genre/era/origin spread constraint, not a taste partition.

**Item-only check:** 500 seed films sampled from the catalog (seed 0). For each, state = one LIKE on the seed film, everything else eligible, n = 20 cards per list. ILD is the mean pairwise cosine distance in the list; coverage is the share of the 20,000 catalog films appearing in any of the 500 lists (bootstrap over seeds; it depends on the number of seeds, so compare policies, not absolute values); sim to seed is the mean cosine between list films and the seed film (a relevance proxy, not a quality measure: it says nothing about whether a user likes the films); clusters per list is the mean number of distinct K=16 clusters; pop_pct is the mean popularity percentile. Cells are mean [95% bootstrap CI over seeds].

<!-- SEEDLISTS:E002 -->
| policy | ILD | coverage | sim to seed | clusters per list | pop_pct |
|---|---|---|---|---|---|
| knn-tfidf | 0.658 [0.654, 0.662] | 0.367 [0.356, 0.376] | 0.381 [0.378, 0.385] | 2.67 [2.56, 2.80] | 0.513 [0.491, 0.533] |
| knn-diverse | 0.684 [0.680, 0.688] | 0.357 [0.348, 0.366] | 0.370 [0.367, 0.373] | 5.17 [5.00, 5.34] | 0.521 [0.500, 0.539] |
<!-- /SEEDLISTS:E002 -->

**Harness (MovieLens users, M2.R):** not run. Every cell is pending; no number here is measured.

<!-- METRICS:E002 -->
| policy | history_yield | label_yield | watchlist_yield | recall@20 | ndcg@20 | ild | pop_pct | coverage |
|---|---|---|---|---|---|---|---|---|
| knn-tfidf | 14.4 [13.3, 15.5] | 10.6 [9.9, 11.4] | 2.6 [2.4, 2.8] | 0.040 [0.035, 0.046] | 0.050 [0.045, 0.056] | 0.707 [0.705, 0.710] | 0.856 [0.852, 0.861] | 0.150 |
| knn-diverse | 13.6 [12.7, 14.6] | 10.2 [9.5, 10.8] | 2.6 [2.4, 2.8] | 0.042 [0.037, 0.047] | 0.050 [0.045, 0.056] | 0.718 [0.716, 0.720] | 0.858 [0.854, 0.863] | 0.158 |

n = 605 users, ml-latest-small, seed 42, derived from MovieLens (research use only). Ranking-mode ild/pop_pct and hit rate are in data/eval/metrics.json.
<!-- /METRICS:E002 -->

**Interpretation of the seed-list numbers:** The cap does what it is built to do on the cluster axis and little else. Lists span 5.2 clusters instead of 2.7 (of 16), ILD rises from 0.658 to 0.684 (+0.026, CIs do not overlap), and the relevance proxy falls from 0.381 to 0.370 (-0.011, about 3%; CIs do not overlap but are close). Popularity percentile is unchanged within noise (0.513 vs 0.521). Coverage over the 500 lists does not improve: 0.357 vs 0.367, slightly lower (CIs overlap), because the cap pulls cards from deeper in the pool and those are the same broadly similar films for many seeds. On average 68% of a diversified list is the plain kNN list (13.7 of 20 cards). So on seed films the gain is a modest rise in intra-list diversity, bought with a small loss of similarity to the seed; there is no coverage gain. Two caveats: (1) the clusters are genre x era x origin cells, so a larger cluster count per list is mostly a larger genre/era/origin spread, and ILD (measured on the same vectors) moves only a little; (2) similarity to the seed is not preference. Whether users like the diversified decks as much (recall@20, history yield, cold-start yield) is exactly what is not measured here. Numbers above are from one run with seed 0 and params at the time of writing; the table is regenerated by `dvc repro seed_lists`.

**Decision (M3.5):** pending M2.R
