# E004: History source ("have you seen it")

**Experiment ID / date:** E004 / 2026-12-02 (M5.2). Tuning and report numbers are filled by `apps/eval/deck_eval.py`; the Verdict is written by hand after the run.

## Question

Does a scoring rule that boosts films similar to what the user has seen (`w_sim`, same collection `w_coll`, shared director or top-3 cast `w_people`, decade affinity `w_era`, on top of the popularity percentile `w_pop`) surface more seen films than plain popularity, without collapsing coverage? The M5.2 bar, history source alone, session mode, report half: history yield >= popularity's and coverage >= 3x popularity's.

## Setup

- Data: MovieLens (`eval.variant`), mapped to the v1.1 catalog. All numbers here are derived from MovieLens (research use only), and the weights are tuned on MovieLens (research licence).
- Users: the seeded sample of `eval.n_users` users, split by `apps.eval.evaluate.split_users` (`eval.split_frac`, seed `eval.seed`) into a tune half and a report half. Cohorts (mainstream / middle / niche) are terciles over the whole sample, so labels do not depend on the split.
- Session mode: cold start, `eval.deck_rounds` rounds of `eval.batch_size` cards; each card gets the simulator's label from the user's ratings. Ranking mode (top `eval.k` from the pre-cutoff history) is run as well; here it supplies the tie-break.
- Policies: `popularity`, `knn-tfidf` (reference numbers) and `history` (`apps/recsys/deck/history.py`). Popularity means today's TMDB popularity, which favours films still famous now.
- Tuning (`python -m apps.eval.deck_eval tune`, tune half only): coordinate ascent over `w_sim`, `w_coll`, `w_people`, `w_era` in that order, `w_pop` fixed at its params value (only the ratios matter), starting from `deck.history`. For each coordinate every value of its grid in `deck_tune.history` is tried with the others held, and the best is kept.
  - Objective: mean session `history_yield`. Feasible only if session coverage >= `deck_tune.history.min_coverage_ratio` x popularity's session coverage on the same users.
  - Ties (objective within 0.01 of the best): higher ranking `tail_recall_at_k`, then the earlier grid value.
  - Extra round (`deck_tune.extra_round`, owner request): after the first pass, each coordinate is tried once more on `{0, v/2, v, 1.5v, 2v, 3v}` around its chosen value `v` (deduplicated, rounded to 3 decimals); a new value is kept only if it strictly improves the objective.
  - Both modes are run for every config.
- Report (`python -m apps.eval.deck_eval report`, report half only): every weight is read from `params.yaml`. Bootstrap CIs (`eval.n_boot`) over users; coverage is a population number and has no CI. A bar check passes on the point estimate; where the two CIs overlap this record does not claim a clear win.
- Leakage: tuning sees tune-half users only and never evaluates a report-half user. Everything per user is pre-cutoff: the session starts cold, ranking sees only the history before the user's cutoff, and only films released by the cutoff are eligible.
- Params, grids and the git commit of each run are in `data/eval/deck_tuning.json` and `data/eval/deck_metrics.json` (not committed).

## Tuning (tune half)

<!-- TUNING:E004 -->
Reference (tune half): popularity session history_yield 15.0 [13.5, 16.6], session coverage 0.025; coverage floor = 3 x 0.025 = 0.075. Objective: session history_yield; ties within 0.01 go to the higher ranking tail_recall@20, then the earlier grid value.

| # | stage | w_sim | w_coll | w_people | w_era | history_yield (session) | coverage (session) | tail_recall@20 (ranking) | recall@20 (ranking) | feasible |  |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | params.yaml | 0.300 | 0.300 | 0.200 | 0.100 | 15.15 | 0.114 | 0.0117 | 0.0759 | yes |  |
| 2 | pass 1 | 0.000 | 0.300 | 0.200 | 0.100 | 14.83 | 0.111 | 0.0071 | 0.0739 | yes |  |
| 3 | pass 1 | 0.150 | 0.300 | 0.200 | 0.100 | 15.04 | 0.112 | 0.0116 | 0.0765 | yes |  |
| 4 | pass 1 | 0.600 | 0.300 | 0.200 | 0.100 | 15.35 | 0.113 | 0.0116 | 0.0714 | yes |  |
| 5 | pass 1 | 1.000 | 0.300 | 0.200 | 0.100 | 15.54 | 0.116 | 0.0131 | 0.0679 | yes |  |
| 6 | pass 1 | 1.000 | 0.000 | 0.200 | 0.100 | 15.59 | 0.115 | 0.0054 | 0.0741 | yes |  |
| 7 | pass 1 | 1.000 | 0.150 | 0.200 | 0.100 | 15.58 | 0.116 | 0.0108 | 0.0706 | yes |  |
| 8 | pass 1 | 1.000 | 0.600 | 0.200 | 0.100 | 15.56 | 0.117 | 0.0131 | 0.0661 | yes |  |
| 9 | pass 1 | 1.000 | 0.000 | 0.000 | 0.100 | 16.33 | 0.085 | 0.0054 | 0.0809 | yes |  |
| 10 | pass 1 | 1.000 | 0.000 | 0.100 | 0.100 | 16.62 | 0.095 | 0.0054 | 0.0764 | yes |  |
| 11 | pass 1 | 1.000 | 0.000 | 0.400 | 0.100 | 14.48 | 0.153 | 0.0054 | 0.0741 | yes |  |
| 12 | pass 1 | 1.000 | 0.000 | 0.100 | 0.000 | 16.61 | 0.090 | 0.0055 | 0.0699 | yes |  |
| 13 | pass 1 | 1.000 | 0.000 | 0.100 | 0.050 | 16.73 | 0.091 | 0.0054 | 0.0742 | yes |  |
| 14 | pass 1 | 1.000 | 0.000 | 0.100 | 0.200 | 15.83 | 0.104 | 0.0053 | 0.0773 | yes |  |
| 15 | extra | 0.000 | 0.000 | 0.100 | 0.050 | 15.73 | 0.072 | 0.0000 | 0.0725 | no |  |
| 16 | extra | 0.500 | 0.000 | 0.100 | 0.050 | 16.57 | 0.081 | 0.0001 | 0.0806 | yes |  |
| 17 | extra | 1.500 | 0.000 | 0.100 | 0.050 | 16.54 | 0.100 | 0.0071 | 0.0696 | yes |  |
| 18 | extra | 2.000 | 0.000 | 0.100 | 0.050 | 16.31 | 0.108 | 0.0074 | 0.0659 | yes |  |
| 19 | extra | 3.000 | 0.000 | 0.100 | 0.050 | 15.62 | 0.123 | 0.0108 | 0.0626 | yes |  |
| 20 | extra | 1.000 | 0.000 | 0.000 | 0.050 | 16.80 | 0.078 | 0.0054 | 0.0791 | yes |  |
| 21 | extra | 1.000 | 0.000 | 0.050 | 0.050 | 17.10 | 0.083 | 0.0054 | 0.0761 | yes | chosen |
| 22 | extra | 1.000 | 0.000 | 0.150 | 0.050 | 16.22 | 0.102 | 0.0054 | 0.0715 | yes |  |
| 23 | extra | 1.000 | 0.000 | 0.200 | 0.050 | 15.71 | 0.112 | 0.0054 | 0.0715 | yes |  |
| 24 | extra | 1.000 | 0.000 | 0.300 | 0.050 | 15.08 | 0.133 | 0.0054 | 0.0715 | yes |  |
| 25 | extra | 1.000 | 0.000 | 0.050 | 0.000 | 16.95 | 0.081 | 0.0055 | 0.0727 | yes |  |
| 26 | extra | 1.000 | 0.000 | 0.050 | 0.025 | 17.06 | 0.082 | 0.0054 | 0.0743 | yes |  |
| 27 | extra | 1.000 | 0.000 | 0.050 | 0.075 | 16.98 | 0.086 | 0.0054 | 0.0768 | yes |  |
| 28 | extra | 1.000 | 0.000 | 0.050 | 0.100 | 16.82 | 0.088 | 0.0054 | 0.0774 | yes |  |
| 29 | extra | 1.000 | 0.000 | 0.050 | 0.150 | 16.26 | 0.092 | 0.0053 | 0.0783 | yes |  |

Chosen: w_sim = 1, w_coll = 0, w_people = 0.05, w_era = 0.05 (feasible: yes; 29 configs tried).

Tune half only: n = 302 users of 605 sampled, ml-latest-small, 10 session rounds, seed 42. derived from MovieLens (research use only); weights tuned on MovieLens (research licence). popularity = today's TMDB popularity, which favours films still famous now.
<!-- /TUNING:E004 -->

## Dislikes (added 2026-12-03, after the owner's review)

The tuned rule took similarity boosts from every seen film, dislikes included, so a user who disliked horror was offered more horror (E006 example deck (b)). Two settings now handle dislikes, set by hand rather than tuned, because MovieLens rewards "more like your dislikes" (a disliked film is still a seen film) while the app should not:

- `boost_from_dislikes: false`: disliked films no longer feed any boost.
- `w_neg: 0.5`: a penalty of `w_neg * max cos` to the most recent dislike and `not_for_me` films.

Cost on the tune half (history source alone, session mode, 302 users; popularity's history yield is 15.0):

| boost_from_dislikes | w_neg | history_yield (session) | coverage (session) |
|---|---|---|---|
| true | 0 (as tuned) | 17.10 [15.46, 18.89] | 0.083 |
| false | 0 | 16.99 [15.35, 18.74] | 0.085 |
| false | 0.25 | 16.78 [15.18, 18.52] | 0.087 |
| **false** | **0.5 (chosen)** | **16.47 [14.83, 18.22]** | **0.090** |
| false | 1.0 | 15.20 [13.65, 16.80] | 0.103 |

0.5 is the largest value tried that keeps the yield clearly above popularity's, and it removes all four horror films from example deck (b). The report numbers below use it.

## Bar checks (report half)

<!-- BAR:E004 -->
| check | value [CI] | target | result | CIs overlap? |
|---|---|---|---|---|
| M5.2: history session history_yield vs popularity | 17.1 [15.4, 18.8] | >= 15.8 [14.1, 17.5] | pass | yes |
| M5.2: history session coverage | 0.091 | >= 3 x popularity's 0.025 | pass | n/a (no CI) |

A check passes on the point estimate. Where the two CIs overlap the record must not claim a clear win.

Report half only: n = 303 users of 605 sampled, ml-latest-small, 10 session rounds, seed 42, derived from MovieLens (research use only); weights tuned on MovieLens (research licence). popularity = today's TMDB popularity, which favours films still famous now.
<!-- /BAR:E004 -->

## Results (report half)

<!-- METRICS:E004 -->
| policy | history_yield | watchlist_yield | tail_watchlist_yield | recall@20 | hit_rate@20 | tail_recall@20 | pop_pct (session) | coverage (session) | coverage (ranking) |
|---|---|---|---|---|---|---|---|---|---|
| popularity | 15.8 [14.1, 17.5] | 2.7 [2.4, 2.9] | 0.0 [0.0, 0.0] | 0.059 [0.050, 0.070] | 0.564 [0.505, 0.617] | 0.000 [0.000, 0.000] | 0.977 [0.976, 0.978] | 0.025 | 0.006 |
| knn-tfidf | 10.9 [9.6, 12.1] | 2.2 [1.9, 2.4] | 0.3 [0.3, 0.4] | 0.042 [0.034, 0.050] | 0.505 [0.449, 0.558] | 0.008 [0.004, 0.013] | 0.803 [0.795, 0.811] | 0.227 | 0.054 |
| history | 17.1 [15.4, 18.8] | 2.9 [2.6, 3.2] | 0.0 [0.0, 0.0] | 0.070 [0.060, 0.081] | 0.607 [0.554, 0.663] | 0.002 [0.000, 0.005] | 0.951 [0.950, 0.953] | 0.091 | 0.042 |

Per-source breakdown (session; averaged over the users that saw the source):

| policy | source | share of cards | history_yield | watchlist_yield |
|---|---|---|---|---|
| popularity | popularity | 1.00 [1.00, 1.00] | 15.8 [14.1, 17.5] | 2.7 [2.4, 2.9] |
| knn-tfidf | knn-tfidf | 0.88 [0.88, 0.89] | 9.4 [8.3, 10.7] | 2.0 [1.8, 2.3] |
| knn-tfidf | knn-tfidf:cold | 0.14 [0.12, 0.15] | 25.5 [23.5, 27.9] | 3.7 [3.1, 4.2] |
| history | history | 1.00 [1.00, 1.00] | 17.1 [15.4, 18.8] | 2.9 [2.6, 3.2] |

Report half only: n = 303 users of 605 sampled, ml-latest-small, 10 session rounds, seed 42, derived from MovieLens (research use only); weights tuned on MovieLens (research licence). popularity = today's TMDB popularity, which favours films still famous now.
<!-- /METRICS:E004 -->

## Verdict

Pass. On the report half the tuned history rule (`w_sim 1.0, w_coll 0, w_people 0.05, w_era 0.05`, `w_pop 1.0`), with the dislike settings above (`boost_from_dislikes: false`, `w_neg 0.5`), reaches session history yield 17.1 [15.4, 18.8] against popularity's 15.8 [14.1, 17.5], with 3.6 times its coverage (0.091 vs 0.025). Before the dislike fix it was 17.9 [16.1, 19.7]. The two yield CIs overlap, so this is "at least as good as popularity, with much wider coverage", not a clear win on yield.

What the tuning says: similarity to seen films is the boost that matters; once it is in, the same-collection boost only hurts (it is 0), and shared people and era help only at a small weight (0.05 each; larger values lower the yield). The rule stays popularity-led (session pop_pct 0.95), as expected for "have you seen it". A trained P(seen) model from the owner's own swipes stays in Phase 8 (M8.2).
