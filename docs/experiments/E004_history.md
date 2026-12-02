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
pending tuning run (`python -m apps.eval.deck_eval tune`)
<!-- /TUNING:E004 -->

## Bar checks (report half)

<!-- BAR:E004 -->
pending report run (`python -m apps.eval.deck_eval report`)
<!-- /BAR:E004 -->

## Results (report half)

<!-- METRICS:E004 -->
pending report run (`python -m apps.eval.deck_eval report`)
<!-- /METRICS:E004 -->

## Verdict

TBD (filled after the run)
