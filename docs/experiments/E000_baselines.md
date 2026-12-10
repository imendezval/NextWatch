# E000: Evaluation harness and baseline table

**Experiment ID / date:** E000 / 2026-11-29 (M2.R). The harness is built and tested on a synthetic MovieLens-format fixture. Every number below is pending: it is filled by `pixi run eval-real` once the MovieLens zip is in place. No harness number has been computed, estimated or written by hand.

## Hypothesis

Not a hypothesis test: this record fixes the yardstick. It states how every policy is scored, so that E001 to E003 compare policies on the same users, the same eligible films, the same K and the same session length. The reference points are `random` (the floor) and `popularity` (the bar a personalised policy has to clear on discovery, since popular films are rated by many users).

## Data

- Catalog: v1.1 (20,000 films) at the time of writing; the run records the actual `catalog_version` in `data/eval/metrics.json`.
- Features: `feature_version`, params hash and `catalog_version` are copied from `data/features/manifest.json` into the `meta` block of `data/eval/metrics.json`.
- MovieLens variant: pending M2.R (`eval.variant` in `params.yaml`, default `ml-latest-small`). MovieLens is licensed for research use only; its files are never committed, and every output derived from it says "derived from MovieLens (research use only)".
- Git commit and params hash: written to `meta.git_commit` and `meta.params_hash` by the run. Pending M2.R.
- Coverage of MovieLens by the catalog: `docs/reports/movielens_coverage.md` (written by the `movielens` stage, pending M2.R).

## Policy / model config

Six policies, all behind the same `Policy.next_cards` interface and all seeing the same candidates (`UserState.candidates()`):

| policy | what it does |
|---|---|
| `random` | seeded sample from the candidates |
| `popularity` | TMDB popularity descending |
| `genre` | genre-overlap profile (weights from `recsys.genre`) |
| `knn-tfidf` | positive-centroid kNN on the f1 vectors with the TF-IDF text block (E001) |
| `knn-embeddings` | the same kNN with the text block swapped for MiniLM sentence embeddings (E003) |
| `knn-diverse` | `knn-tfidf` with a cap of `recsys.diversify.max_per_cluster` cards per cluster (E002); wraps the embedding kNN instead when `recsys.text_source` is `embeddings` |

All tunables live in `params.yaml` (`eval.*`, `recsys.*`, `features.weights`). Policies are built once and reused for every user.

### Two modes

- **Session mode (cold start).** The policy starts with no feedback and serves `eval.n_rounds` rounds of `eval.batch_size` cards. After each round the simulator labels every card from the user's ratings and feeds the labels back. Metrics per user: `history_yield` (seen cards per 100), `label_yield` (like or dislike per 100), `watchlist_yield` (post-cutoff films per 100 cards), `ild` (mean over rounds of the pairwise cosine distance inside a round) and `pop_pct` (mean popularity percentile of the shown cards).
- **Ranking mode.** The policy is given the user's whole pre-cutoff history as feedback and returns its top `eval.k`. Metrics per user: `recall@k` and `ndcg@k` against the films the user rated after the cutoff that are eligible at the cutoff, plus hit rate, `ild` and `pop_pct` of the list (these three are in `data/eval/metrics.json` only).

`coverage` is the share of the catalog that appears in any user's cards (reported for session cards in the tables, and for ranking lists in `metrics.json`). It is a population property, so it has no confidence interval over users.

### Mapping rules (MovieLens rating to gesture)

Per user, ratings are sorted by (timestamp, movie_id) and split at the cutoff, the timestamp at position `int(eval.cutoff_quantile * n)`. A film is:

- `like` if rated before the cutoff with rating >= `eval.like_threshold` (4.0);
- `dislike` if rated before the cutoff with rating <= `eval.dislike_threshold` (2.5);
- `seen_neutral` if rated before the cutoff in between: the film is known as seen (so it counts toward `history_yield` and is never shown again) but carries no preference label, and the kNN profile ignores it;
- `watchlist` if rated at or after the cutoff: unseen at the cutoff but watched later;
- `skip` for anything else.

MovieLens never yields `not_for_me`: it cannot tell disinterest from never having come across a film, so the simulator does not invent that gesture. Anything that depends on `not_for_me` (its weight in the genre baseline) is exercised only in unit tests, not in these numbers.

### Leakage guards

- Nothing after a user's cutoff feeds that user's profile or session: policies see only pre-cutoff films as feedback, and in session mode they start with none.
- The eligible set of a user is `items.eligible_at(user.cutoff_ts)`: only films released at or before that user's cutoff. A film that came out after the cutoff is never shown to that user (tested).
- Ranking relevance is `relevant_for_ranking(user, eligible)`: post-cutoff films that are eligible. Users with no such film, and users with no pre-cutoff film, are dropped, and the counts per reason are in `meta.drops`.
- Item vectors are built from catalog metadata only, never from ratings, so they carry no user data. The IDF statistics are fitted on the whole catalog, which is item-side and not user-specific.
- Residual caveat: popularity is the TMDB `popularity` **snapshot** from ingest time, not the popularity at each user's cutoff. It feeds the `popularity` baseline, the popularity tie-breaks of every policy, the `pop` feature block and the `pop_pct` monitor. A film that is popular now may not have been then. This favours `popularity` on old cutoffs. Read it as a known bias, not as noise.

## Split and seed

- Per-user time split at `eval.cutoff_quantile` = 0.8; users need at least `eval.min_ratings` = 20 catalog ratings.
- Users are sorted by `user_id`, then `min(eval.n_users, available)` are drawn with `np.random.default_rng(eval.seed)` (seed 42). Every policy runs on exactly this sample, with the same seed for sessions and bootstrap.
- Sample size and drop counts: pending M2.R (`meta.n_users_sampled`, `meta.n_users_available`, `meta.drops`).
- Confidence intervals: percentile bootstrap over users, `eval.n_boot` = 1000 resamples, 95%. Every metric is computed per user and then aggregated, so a user who swipes more does not outweigh a user who swipes less.
- ILD is measured in one shared space (the weighted f1 vectors with the TF-IDF text block) for every policy, so no policy is scored in its own geometry.

## Baselines compared

`random`, `popularity` and `genre` are the baselines. `knn-tfidf`, `knn-embeddings` and `knn-diverse` are the candidates, discussed in E001, E003 and E002. The table below holds all six.

## Results (+ confidence intervals), per-cohort notes

Cell format: `mean [95% CI over users]`. Yields are per 100 cards. `pop_pct` is the mean popularity percentile of the shown cards (0 = least popular, 1 = most popular); it is reported next to every quality metric as a popularity-bias monitor.

<!-- METRICS:E000 -->
| policy | history_yield | label_yield | watchlist_yield | recall@20 | ndcg@20 | ild | pop_pct | coverage |
|---|---|---|---|---|---|---|---|---|
| random | 1.0 [0.8, 1.1] | 0.7 [0.6, 0.8] | 0.2 [0.2, 0.3] | 0.002 [0.001, 0.003] | 0.002 [0.001, 0.003] | 0.893 [0.893, 0.894] | 0.413 [0.410, 0.417] | 0.742 |
| popularity | 18.9 [17.5, 20.2] | 14.4 [13.4, 15.4] | 3.0 [2.8, 3.3] | 0.060 [0.053, 0.067] | 0.069 [0.062, 0.076] | 0.822 [0.821, 0.822] | 0.987 [0.987, 0.988] | 0.013 |
| genre | 8.5 [7.9, 9.2] | 6.4 [6.0, 6.9] | 1.4 [1.3, 1.5] | 0.015 [0.011, 0.019] | 0.021 [0.016, 0.025] | 0.743 [0.741, 0.746] | 0.749 [0.741, 0.758] | 0.272 |
| knn-tfidf | 14.4 [13.3, 15.5] | 10.6 [9.9, 11.4] | 2.6 [2.4, 2.8] | 0.040 [0.035, 0.046] | 0.050 [0.045, 0.056] | 0.707 [0.705, 0.710] | 0.856 [0.852, 0.861] | 0.150 |
| knn-embeddings | 14.0 [13.0, 15.1] | 10.4 [9.8, 11.2] | 2.6 [2.4, 2.8] | 0.035 [0.030, 0.041] | 0.046 [0.040, 0.052] | 0.715 [0.712, 0.717] | 0.853 [0.848, 0.857] | 0.149 |
| knn-diverse | 13.6 [12.7, 14.6] | 10.2 [9.5, 10.8] | 2.6 [2.4, 2.8] | 0.042 [0.037, 0.047] | 0.050 [0.045, 0.056] | 0.718 [0.716, 0.720] | 0.858 [0.854, 0.863] | 0.158 |

n = 605 users, ml-latest-small, seed 42, derived from MovieLens (research use only). Ranking-mode ild/pop_pct and hit rate are in data/eval/metrics.json.
<!-- /METRICS:E000 -->

Per-cohort notes (by history size, by decade): pending M2.R.

**Bias caveat.** MovieLens users skew towards popular, older and US-centric films, and a user who rated a film is not the same as a user who wanted to be shown it. Read every number as a relative comparison between policies, not as absolute truth.

## Failure examples

Pending M2.R. Once real numbers exist: users on whom `knn-tfidf` does worse than `popularity`, and what their histories look like.

## Decision: adopt / revise / reject

Pending M2.R. The harness itself is adopted: it is deterministic for a seed, covered by an end-to-end test on a synthetic MovieLens-format fixture, and the real run swaps only the input zip.

## Next step

1. Put the MovieLens zip in place and run `pixi run eval-real` (steps in `docs/experiments/README.md`).
2. Read the E000 to E003 tables, add per-cohort notes and failure examples, and write each record's decision.
3. If `knn-embeddings` beats `knn-tfidf`, set `recsys.text_source: embeddings` and record the change in `docs/DECISIONS.md`.
