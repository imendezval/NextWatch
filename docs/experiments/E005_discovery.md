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
pending report run (`python -m apps.eval.deck_eval report`)
<!-- /BAR:E005 -->

## Results (report half)

<!-- METRICS:E005 -->
pending report run (`python -m apps.eval.deck_eval report`)
<!-- /METRICS:E005 -->

## Verdict

TBD (filled after the run)
