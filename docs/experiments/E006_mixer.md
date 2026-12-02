# E006: The deck mixer (history, discovery and explore together)

**Experiment ID / date:** E006 / 2026-12-02 (M5.4). The numbers, the verdict block and the example decks are filled by `apps/eval/deck_eval.py`; the Verdict text is written by hand after the run.

## Question

1. Which mix of the three sources is better: the fixed 70 / 20 / 10 ratio (`deck-fixed`) or the adaptive history share (`deck-v1`, `deck.mix.adaptive`)?
2. Does the full deck meet the Phase 5 bar (M5.4), session mode, report half: session history yield >= 0.9 x popularity's, session watchlist yield > knn-tfidf's, session coverage >= 0.05?

## Setup

- Data: MovieLens (`eval.variant`), mapped to the v1.1 catalog. All numbers here are derived from MovieLens (research use only), and the source weights are tuned on MovieLens (research licence).
- Users: the seeded sample of `eval.n_users` users, split by `apps.eval.evaluate.split_users` (`eval.split_frac`, seed `eval.seed`) into a tune half and a report half. This record uses the report half only; nothing is tuned for it. Cohorts (mainstream / middle / niche) are terciles over the whole sample.
- Session mode: cold start, `eval.deck_rounds` = 10 rounds of `eval.batch_size` cards; each card gets the simulator's label from the user's ratings. Ranking mode (the deck's first batch given the pre-cutoff history) is run as well; every policy gets the same input.
- Policies: `popularity`, `knn-tfidf`, `history` (E004), `discovery` (E005, niche weighting off), `explore` (the explore source alone), `deck-fixed` and `deck-v1` (`apps/recsys/deck/mixer.py`, built by `build_deck_policy`; the harness has no mixer logic of its own).
- Mix (`deck.mix` in `params.yaml`): start shares history / discovery / explore = 70 / 20 / 10. The adaptive rule: once the user has `window` = 50 feedback entries, the history share follows the seen-yield of the last 50 entries, from `min_history` to `max_history` (reaching the maximum at `yield_ref`); explore stays at 10% and discovery gets the rest. `deck-fixed` keeps 70% history throughout. MMR re-ranking inside each source with `mmr_lambda`, at most `max_per_collection` = 2 films of a TMDB collection per batch, each source ranks `pool_factor` x its quota candidates. Every value is read from `params.yaml`.
- Popularity is today's TMDB popularity, which favours films still famous now. A popularity-heavy deck is therefore flattered by the evaluation, and the history yield of every policy depends on it.
- `not_for_me` cannot be tested here: MovieLens has no such signal and the simulator never produces it.
- Report (`python -m apps.eval.deck_eval report`): bootstrap CIs (`eval.n_boot`) over users; coverage is a population number and has no CI. A bar check passes on the point estimate; where two CIs overlap this record does not claim a clear win.
- Leakage: the weights of every source were tuned on tune-half users (E004, E005) and this run never touches them; the mix settings are fixed in `params.yaml` before the run and not tuned. Everything per user is pre-cutoff: the session starts cold, ranking sees only the history before the user's cutoff, and only films released by the cutoff are eligible. The example decks use synthetic users built from the catalog alone.
- Params and the git commit of the run are in `data/eval/deck_metrics.json` (not committed).

## Bar checks (report half)

<!-- BAR:E006 -->
pending report run (`python -m apps.eval.deck_eval report`)
<!-- /BAR:E006 -->

## Fixed or adaptive

<!-- VERDICT:E006 -->
pending report run (`python -m apps.eval.deck_eval report`)
<!-- /VERDICT:E006 -->

## Results (report half)

Side by side with the baselines and the single sources, then the per-source breakdown of the two decks, then the cohort view (mainstream against niche users).

<!-- METRICS:E006 -->
pending report run (`python -m apps.eval.deck_eval report`)
<!-- /METRICS:E006 -->

## Example decks

<!-- EXAMPLES:E006 -->
pending report run (`python -m apps.eval.deck_eval report`)
<!-- /EXAMPLES:E006 -->

## What only dogfooding can check

- How `not_for_me` feels: whether a weaker, wider negative anchor hides the right films, and whether people use it instead of skip.
- Whether the mix feels right: whether 70 / 20 / 10 (or the adaptive share) shows enough seen films to be fun, and enough new ones to be useful, with real swiping.
- Whether 30 English-only onboarding films are enough to start: the simulator begins from an empty history, so it cannot say how good the first batches are for someone who has only rated those 30.

## Verdict

TBD (filled after the run)
