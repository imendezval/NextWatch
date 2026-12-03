# E005: Discovery source

**Experiment ID / date:** E005 / 2026-12-02 (M5.3, M5.3b). Tuning and report numbers are filled by `apps/eval/deck_eval.py`; the Verdict is written by hand after the run.

## Question

Does the multi-interest discovery score (`max_k cos(p_k, z) - penalty + w_pop * pop_pct`, with a soft penalty from disliked-film anchors) recommend films the user goes on to watch at least as well as the kNN TF-IDF policy, while covering a real share of the catalog? The M5.3 bar, discovery alone, ranking mode, report half: recall@k and hit rate@k >= knn-tfidf's, coverage >= 5%.

## Setup

- Data: MovieLens (`eval.variant`), mapped to the v1.1 catalog. All numbers here are derived from MovieLens (research use only), and the weights are tuned on MovieLens (research licence).
- Users: the seeded sample of `eval.n_users` users, split by `apps.eval.evaluate.split_users` (`eval.split_frac`, seed `eval.seed`) into a tune half and a report half. Cohorts (mainstream / middle / niche) are terciles over the whole sample, so labels do not depend on the split.
- Ranking mode: the policy sees the pre-cutoff history and returns the top `eval.k`; relevant films are the post-cutoff films eligible at the cutoff. Session mode (cold start, `eval.deck_rounds` rounds) is reported next to it.
- Policies: `popularity`, `knn-tfidf`, `history` (E004), and four discovery variants (`apps/recsys/deck/discovery.py`): `discovery-lowpop` (a fixed low `w_pop`, `deck_tune.compare.low_w_pop`), `discovery` (tuned weights, niche weighting off), `discovery-niche` (the same plus `deck.niche`). Popularity means today's TMDB popularity, which favours films still famous now.
- Tuning (`python -m apps.eval.deck_eval tune`, tune half only, ranking mode): the full grid `deck_tune.discovery.w_pop` x `alpha`.
  - Objective: mean `recall_at_k`. Feasible only if ranking coverage >= `deck_tune.discovery.min_coverage`.
  - Ties (objective within 0.0005 of the best): higher `tail_recall_at_k`, then the lower `w_pop`.
  - Extra round (`deck_tune.extra_round`, owner request): `w_pop` in `{v/2, v, 1.5v}` and `alpha` in `{a/2, a, 2a}` around the chosen values, then the profile `max_k` in `{3, 5, 8}` x `likes_per_interest` in `{3, 5, 10}` with the chosen `w_pop` and `alpha`; each step is kept only if it strictly improves the objective.
  - The M5.1 profile fields not listed (radii, weights) and `radius_penalty` are not tuned.
- Report (`python -m apps.eval.deck_eval report`, report half only): every weight is read from `params.yaml`. Bootstrap CIs (`eval.n_boot`) over users; coverage has no CI. A bar check passes on the point estimate; where the two CIs overlap this record does not claim a clear win.
- Leakage: tuning sees tune-half users only and never evaluates a report-half user. Everything per user is pre-cutoff: the ranking sees only the history before the user's cutoff, and only films released by the cutoff are eligible.
- `not_for_me` cannot be tested here: MovieLens has no such signal and the simulator never produces it (it cannot tell disinterest from never having come across a film). Its handling (a weaker, wider negative anchor than dislike) is covered by unit tests only.
- Params, grids and the git commit of each run are in `data/eval/deck_tuning.json` and `data/eval/deck_metrics.json` (not committed).

## Tuning (tune half)

<!-- TUNING:E005 -->
Reference (tune half): knn-tfidf ranking recall@20 0.038 [0.031, 0.045], coverage (ranking) 0.055. Objective: ranking recall@20; feasible only with coverage (ranking) >= 0.05; ties within 0.0005 go to the higher tail_recall@20, then the lower w_pop.

| # | stage | w_pop | alpha | max_k | likes_per_interest | recall@20 | hit_rate@20 | tail_recall@20 | coverage (ranking) | feasible |  |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | params.yaml | 0.100 | 0.500 | 5 | 5 | 0.0435 | 0.477 | 0.0161 | 0.068 | yes |  |
| 2 | grid | 0.000 | 0.250 | 5 | 5 | 0.0410 | 0.444 | 0.0272 | 0.075 | yes |  |
| 3 | grid | 0.000 | 0.500 | 5 | 5 | 0.0361 | 0.421 | 0.0255 | 0.088 | yes |  |
| 4 | grid | 0.000 | 1.000 | 5 | 5 | 0.0347 | 0.411 | 0.0220 | 0.123 | yes |  |
| 5 | grid | 0.050 | 0.250 | 5 | 5 | 0.0450 | 0.480 | 0.0221 | 0.065 | yes |  |
| 6 | grid | 0.050 | 0.500 | 5 | 5 | 0.0416 | 0.467 | 0.0237 | 0.076 | yes |  |
| 7 | grid | 0.050 | 1.000 | 5 | 5 | 0.0421 | 0.457 | 0.0200 | 0.104 | yes |  |
| 8 | grid | 0.100 | 0.250 | 5 | 5 | 0.0480 | 0.513 | 0.0152 | 0.058 | yes |  |
| 9 | grid | 0.100 | 1.000 | 5 | 5 | 0.0433 | 0.480 | 0.0163 | 0.090 | yes |  |
| 10 | grid | 0.200 | 0.250 | 5 | 5 | 0.0539 | 0.556 | 0.0107 | 0.051 | yes |  |
| 11 | grid | 0.200 | 0.500 | 5 | 5 | 0.0498 | 0.526 | 0.0105 | 0.057 | yes |  |
| 12 | grid | 0.200 | 1.000 | 5 | 5 | 0.0465 | 0.487 | 0.0128 | 0.075 | yes |  |
| 13 | grid | 0.400 | 0.250 | 5 | 5 | 0.0620 | 0.609 | 0.0053 | 0.043 | no |  |
| 14 | grid | 0.400 | 0.500 | 5 | 5 | 0.0565 | 0.576 | 0.0062 | 0.047 | no |  |
| 15 | grid | 0.400 | 1.000 | 5 | 5 | 0.0511 | 0.513 | 0.0074 | 0.058 | yes |  |
| 16 | extra: w_pop x alpha | 0.100 | 0.125 | 5 | 5 | 0.0487 | 0.523 | 0.0168 | 0.055 | yes |  |
| 17 | extra: w_pop x alpha | 0.200 | 0.125 | 5 | 5 | 0.0552 | 0.563 | 0.0107 | 0.049 | no |  |
| 18 | extra: w_pop x alpha | 0.300 | 0.125 | 5 | 5 | 0.0587 | 0.589 | 0.0088 | 0.044 | no |  |
| 19 | extra: w_pop x alpha | 0.300 | 0.250 | 5 | 5 | 0.0563 | 0.573 | 0.0088 | 0.046 | no |  |
| 20 | extra: w_pop x alpha | 0.300 | 0.500 | 5 | 5 | 0.0539 | 0.546 | 0.0088 | 0.051 | yes |  |
| 21 | extra: profile | 0.300 | 0.500 | 3 | 3 | 0.0537 | 0.546 | 0.0055 | 0.050 | no |  |
| 22 | extra: profile | 0.300 | 0.500 | 3 | 5 | 0.0532 | 0.543 | 0.0055 | 0.050 | no |  |
| 23 | extra: profile | 0.300 | 0.500 | 3 | 10 | 0.0583 | 0.570 | 0.0010 | 0.047 | no |  |
| 24 | extra: profile | 0.300 | 0.500 | 5 | 3 | 0.0525 | 0.536 | 0.0102 | 0.052 | yes |  |
| 25 | extra: profile | 0.300 | 0.500 | 5 | 10 | 0.0572 | 0.579 | 0.0023 | 0.048 | no |  |
| 26 | extra: profile | 0.300 | 0.500 | 8 | 3 | 0.0568 | 0.570 | 0.0116 | 0.053 | yes | chosen |
| 27 | extra: profile | 0.300 | 0.500 | 8 | 5 | 0.0564 | 0.566 | 0.0091 | 0.052 | yes |  |
| 28 | extra: profile | 0.300 | 0.500 | 8 | 10 | 0.0580 | 0.570 | 0.0021 | 0.049 | no |  |

Chosen: w_pop = 0.3, alpha = 0.5, max_k = 8, likes_per_interest = 3 (feasible: yes; 28 configs tried).

Niche-aware variant on top of the chosen weights (cohort numbers, ranking mode). A beta is feasible when its mainstream-cohort recall@20 is at least the CI low of the niche-off mainstream recall (0.0480).

| beta | mainstream recall@20 | niche recall@20 | niche tail_recall@20 | coverage (ranking) | feasible |  |
|---|---|---|---|---|---|---|
| off | 0.0666 | 0.0457 | 0.0066 | 0.053 | reference |  |
| 0.25 | 0.0658 | 0.0454 | 0.0066 | 0.053 | yes |  |
| 0.50 | 0.0658 | 0.0453 | 0.0067 | 0.054 | yes |  |
| 0.75 | 0.0658 | 0.0452 | 0.0067 | 0.055 | yes |  |
| 1.00 | 0.0658 | 0.0463 | 0.0069 | 0.055 | yes | chosen |

Chosen beta: 1 (improves the niche-off niche-cohort tail recall).

Tune half only: n = 302 users of 605 sampled, ml-latest-small, 10 session rounds, seed 42. derived from MovieLens (research use only); weights tuned on MovieLens (research licence). popularity = today's TMDB popularity, which favours films still famous now.
<!-- /TUNING:E005 -->

## Niche-aware variant

M5.3b scales `w_pop` per user by `clip(1 - beta * u, min_scale, 1)`, where `u` is a niche score from the popularity of the films the user has seen, shrunk toward a prior while they have few. The beta is tuned on the tune half: the chosen beta has the best niche-cohort `tail_recall_at_k` among the betas whose mainstream-cohort `recall_at_k` is at least the CI low of the niche-off mainstream recall; if none qualifies, that is reported.

Adoption rule (owner): adopt only if the variant keeps every bar and improves niche-cohort long-tail recall without lowering mainstream-cohort recall beyond its CI. Otherwise `deck.niche.enabled: false` stays and a Phase 8 todo goes next to M8.1.

## Bar checks (report half)

<!-- BAR:E005 -->
| check | value [CI] | target | result | CIs overlap? |
|---|---|---|---|---|
| M5.3: discovery ranking recall@20 vs knn-tfidf | 0.067 [0.056, 0.079] | >= 0.042 [0.034, 0.050] | pass | no |
| M5.3: discovery ranking hit_rate@20 vs knn-tfidf | 0.597 [0.541, 0.650] | >= 0.505 [0.449, 0.558] | pass | yes |
| M5.3: discovery ranking coverage | 0.053 | >= 0.05 | pass | n/a (no CI) |
| M5.3: discovery-niche ranking recall@20 vs knn-tfidf | 0.066 [0.055, 0.078] | >= 0.042 [0.034, 0.050] | pass | no |
| M5.3: discovery-niche ranking hit_rate@20 vs knn-tfidf | 0.587 [0.531, 0.640] | >= 0.505 [0.449, 0.558] | pass | yes |
| M5.3: discovery-niche ranking coverage | 0.056 | >= 0.05 | pass | n/a (no CI) |
| Niche variant: niche-cohort tail_recall@20 vs discovery | 0.004 [0.000, 0.010] | > 0.002 [0.000, 0.006] | pass | yes |
| Niche variant: mainstream-cohort recall@20 vs discovery's CI low | 0.091 [0.067, 0.116] | >= 0.067 (CI low of discovery's 0.090 [0.067, 0.114]) | pass | yes |

A check passes on the point estimate. Where the two CIs overlap the record must not claim a clear win.

Report half only: n = 303 users of 605 sampled, ml-latest-small, 10 session rounds, seed 42, derived from MovieLens (research use only); weights tuned on MovieLens (research licence). popularity = today's TMDB popularity, which favours films still famous now.
<!-- /BAR:E005 -->

## Results (report half)

<!-- METRICS:E005 -->
| policy | history_yield | watchlist_yield | tail_watchlist_yield | recall@20 | hit_rate@20 | tail_recall@20 | pop_pct (session) | coverage (session) | coverage (ranking) |
|---|---|---|---|---|---|---|---|---|---|
| popularity | 15.8 [14.1, 17.5] | 2.7 [2.4, 2.9] | 0.0 [0.0, 0.0] | 0.059 [0.050, 0.070] | 0.564 [0.505, 0.617] | 0.000 [0.000, 0.000] | 0.977 [0.976, 0.978] | 0.025 | 0.006 |
| knn-tfidf | 10.9 [9.6, 12.1] | 2.2 [1.9, 2.4] | 0.3 [0.3, 0.4] | 0.042 [0.034, 0.050] | 0.505 [0.449, 0.558] | 0.008 [0.004, 0.013] | 0.803 [0.795, 0.811] | 0.227 | 0.054 |
| history | 17.1 [15.4, 18.8] | 2.9 [2.6, 3.2] | 0.0 [0.0, 0.0] | 0.070 [0.060, 0.081] | 0.607 [0.554, 0.663] | 0.002 [0.000, 0.005] | 0.951 [0.950, 0.953] | 0.091 | 0.042 |
| discovery-lowpop | 10.0 [8.9, 11.1] | 2.1 [1.9, 2.3] | 0.3 [0.2, 0.4] | 0.052 [0.042, 0.063] | 0.518 [0.459, 0.571] | 0.019 [0.010, 0.029] | 0.801 [0.792, 0.810] | 0.267 | 0.086 |
| discovery | 13.6 [12.2, 15.1] | 2.8 [2.5, 3.1] | 0.1 [0.1, 0.2] | 0.067 [0.056, 0.079] | 0.597 [0.541, 0.650] | 0.002 [0.000, 0.005] | 0.914 [0.911, 0.917] | 0.158 | 0.053 |
| discovery-niche | 13.5 [12.2, 15.0] | 2.7 [2.5, 3.0] | 0.1 [0.1, 0.2] | 0.066 [0.055, 0.078] | 0.587 [0.531, 0.640] | 0.004 [0.001, 0.008] | 0.910 [0.907, 0.914] | 0.165 | 0.056 |

| policy | cohort | n_users | watchlist_yield | tail_watchlist_yield | recall@20 | tail_recall@20 | pop_pct (ranking) |
|---|---|---|---|---|---|---|---|
| popularity | mainstream | 98 | 2.5 [2.2, 2.9] | 0.0 [0.0, 0.0] | 0.093 [0.072, 0.115] | 0.000 [0.000, 0.000] | 0.996 [0.995, 0.996] |
| popularity | middle | 107 | 2.6 [2.2, 3.1] | 0.0 [0.0, 0.0] | 0.046 [0.032, 0.063] | 0.000 [0.000, 0.000] | 0.995 [0.994, 0.995] |
| popularity | niche | 98 | 2.9 [2.3, 3.5] | 0.0 [0.0, 0.0] | 0.040 [0.029, 0.052] | 0.000 [0.000, 0.000] | 0.994 [0.994, 0.995] |
| knn-tfidf | mainstream | 98 | 1.7 [1.5, 2.0] | 0.2 [0.1, 0.2] | 0.052 [0.037, 0.069] | 0.005 [0.000, 0.014] | 0.879 [0.871, 0.886] |
| knn-tfidf | middle | 107 | 2.3 [1.9, 2.7] | 0.4 [0.3, 0.5] | 0.037 [0.023, 0.053] | 0.005 [0.001, 0.011] | 0.848 [0.838, 0.857] |
| knn-tfidf | niche | 98 | 2.4 [2.0, 2.9] | 0.5 [0.3, 0.6] | 0.038 [0.027, 0.050] | 0.013 [0.005, 0.024] | 0.801 [0.785, 0.817] |
| history | mainstream | 98 | 2.6 [2.2, 2.9] | 0.0 [0.0, 0.0] | 0.089 [0.067, 0.110] | 0.000 [0.000, 0.000] | 0.960 [0.958, 0.963] |
| history | middle | 107 | 3.0 [2.5, 3.5] | 0.0 [0.0, 0.0] | 0.067 [0.053, 0.086] | 0.004 [0.000, 0.010] | 0.950 [0.946, 0.953] |
| history | niche | 98 | 3.1 [2.6, 3.6] | 0.0 [0.0, 0.0] | 0.054 [0.038, 0.071] | 0.001 [0.000, 0.003] | 0.950 [0.946, 0.953] |
| discovery-lowpop | mainstream | 98 | 1.6 [1.4, 1.9] | 0.1 [0.1, 0.2] | 0.072 [0.048, 0.096] | 0.028 [0.004, 0.070] | 0.890 [0.879, 0.899] |
| discovery-lowpop | middle | 107 | 2.2 [1.8, 2.6] | 0.3 [0.2, 0.5] | 0.048 [0.032, 0.068] | 0.019 [0.008, 0.031] | 0.835 [0.819, 0.849] |
| discovery-lowpop | niche | 98 | 2.4 [1.9, 2.9] | 0.4 [0.3, 0.5] | 0.038 [0.026, 0.050] | 0.011 [0.004, 0.018] | 0.768 [0.744, 0.791] |
| discovery | mainstream | 98 | 2.3 [1.9, 2.6] | 0.0 [0.0, 0.1] | 0.090 [0.067, 0.114] | 0.004 [0.000, 0.011] | 0.945 [0.942, 0.949] |
| discovery | middle | 107 | 2.9 [2.5, 3.4] | 0.2 [0.1, 0.2] | 0.063 [0.046, 0.086] | 0.001 [0.000, 0.003] | 0.933 [0.929, 0.936] |
| discovery | niche | 98 | 3.1 [2.6, 3.8] | 0.1 [0.1, 0.2] | 0.048 [0.036, 0.062] | 0.002 [0.000, 0.006] | 0.925 [0.921, 0.928] |
| discovery-niche | mainstream | 98 | 2.2 [1.9, 2.6] | 0.1 [0.0, 0.1] | 0.091 [0.067, 0.116] | 0.004 [0.000, 0.011] | 0.943 [0.939, 0.948] |
| discovery-niche | middle | 107 | 2.9 [2.4, 3.3] | 0.2 [0.1, 0.2] | 0.061 [0.043, 0.083] | 0.004 [0.000, 0.011] | 0.928 [0.924, 0.932] |
| discovery-niche | niche | 98 | 3.1 [2.6, 3.7] | 0.2 [0.1, 0.3] | 0.047 [0.033, 0.060] | 0.004 [0.000, 0.010] | 0.914 [0.910, 0.919] |

Report half only: n = 303 users of 605 sampled, ml-latest-small, 10 session rounds, seed 42, derived from MovieLens (research use only); weights tuned on MovieLens (research licence). popularity = today's TMDB popularity, which favours films still famous now.
<!-- /METRICS:E005 -->

## Verdict

Pass. On the report half, discovery (`alpha 0.5, w_pop 0.3, max_k 8, likes_per_interest 3`) has recall@20 0.067 [0.056, 0.079] against kNN TF-IDF's 0.042 [0.034, 0.050] (CIs do not overlap), hit rate@20 0.597 against 0.505 (CIs overlap) and ranking coverage 0.053, just above the 5% floor. The coverage margin is thin: a slightly larger `w_pop` would fail it.

Mainstream against niche: the tuned weights lean on popularity (ranking pop_pct 0.91 to 0.95 by cohort), so long-tail recall is near zero for every cohort. `discovery-lowpop` (`w_pop 0`) finds far more of the tail (0.011 to 0.028) at lower overall recall. Recall is the bar, so the bar picks the popular end; the explore source (10% of every deck) is what reaches beyond it.

Niche-aware variant (M5.3b): not adopted, `deck.niche.enabled: false` stays. With beta 1.0 it keeps every M5.3 bar and the mainstream recall, and the niche-cohort tail recall moves from 0.002 [0.000, 0.006] to 0.004 [0.000, 0.010]. That passes the adoption rule on point estimates, but the CIs overlap almost entirely (a handful of hits among 98 users), and the full-deck bars were not measured with it on. It goes to Phase 8 next to M8.1, to retest once there is personal data with real tail films. Turning it on is one line (`deck.niche.enabled: true`) if the owner prefers.
