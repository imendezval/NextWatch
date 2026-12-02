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
pending tuning run (`python -m apps.eval.deck_eval tune`)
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
