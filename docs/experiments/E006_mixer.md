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
| check | value [CI] | target | result | CIs overlap? |
|---|---|---|---|---|
| M5.4: deck-v1 session history_yield vs 0.9 x popularity | 15.5 [13.9, 17.1] | >= 14.2 [12.7, 15.7] | pass | yes |
| M5.4: deck-v1 session watchlist_yield vs knn-tfidf | 2.8 [2.5, 3.0] | > 2.2 [1.9, 2.4] | pass | no |
| M5.4: deck-v1 session coverage | 0.272 | >= 0.05 | pass | n/a (no CI) |
| M5.4: deck-fixed session history_yield vs 0.9 x popularity | 16.0 [14.3, 17.5] | >= 14.2 [12.7, 15.7] | pass | yes |
| M5.4: deck-fixed session watchlist_yield vs knn-tfidf | 2.8 [2.6, 3.1] | > 2.2 [1.9, 2.4] | pass | no |
| M5.4: deck-fixed session coverage | 0.259 | >= 0.05 | pass | n/a (no CI) |

A check passes on the point estimate. Where the two CIs overlap the record must not claim a clear win. The 0.9 x check compares against popularity's mean and CI bounds, each scaled by 0.9.

Report half only: n = 303 users of 605 sampled, ml-latest-small, 10 session rounds, seed 42, derived from MovieLens (research use only); weights tuned on MovieLens (research licence). popularity = today's TMDB popularity, which favours films still famous now.
<!-- /BAR:E006 -->

## Fixed or adaptive

<!-- VERDICT:E006 -->
Chosen `deck.mix.adaptive: true` (params.yaml currently has `deck.mix.adaptive: true`).

Both pass 3 of 3 checks; session watchlist_yield 2.78 (deck-v1) vs 2.82 (deck-fixed); CIs overlap; kept adaptive.

| variant | M5.4 checks passed | session watchlist_yield |
|---|---|---|
| deck-v1 | 3 of 3 | 2.8 [2.5, 3.0] |
| deck-fixed | 3 of 3 | 2.8 [2.6, 3.1] |

Rule: more M5.4 checks passed wins; on equal passes the higher session watchlist_yield wins unless the CIs overlap, then adaptive is kept.

Report half only: n = 303 users of 605 sampled, ml-latest-small, 10 session rounds, seed 42, derived from MovieLens (research use only); weights tuned on MovieLens (research licence). popularity = today's TMDB popularity, which favours films still famous now.
<!-- /VERDICT:E006 -->

## Results (report half)

Side by side with the baselines and the single sources, then the per-source breakdown of the two decks, then the cohort view (mainstream against niche users).

<!-- METRICS:E006 -->
| policy | history_yield | watchlist_yield | tail_watchlist_yield | recall@20 | hit_rate@20 | tail_recall@20 | pop_pct (session) | coverage (session) | coverage (ranking) |
|---|---|---|---|---|---|---|---|---|---|
| popularity | 15.8 [14.1, 17.5] | 2.7 [2.4, 2.9] | 0.0 [0.0, 0.0] | 0.059 [0.050, 0.070] | 0.564 [0.505, 0.617] | 0.000 [0.000, 0.000] | 0.977 [0.976, 0.978] | 0.025 | 0.006 |
| knn-tfidf | 10.9 [9.6, 12.1] | 2.2 [1.9, 2.4] | 0.3 [0.3, 0.4] | 0.042 [0.034, 0.050] | 0.505 [0.449, 0.558] | 0.008 [0.004, 0.013] | 0.803 [0.795, 0.811] | 0.227 | 0.054 |
| history | 17.1 [15.4, 18.8] | 2.9 [2.6, 3.2] | 0.0 [0.0, 0.0] | 0.070 [0.060, 0.081] | 0.607 [0.554, 0.663] | 0.002 [0.000, 0.005] | 0.951 [0.950, 0.953] | 0.091 | 0.042 |
| discovery | 13.9 [12.4, 15.4] | 2.8 [2.6, 3.1] | 0.1 [0.1, 0.2] | 0.065 [0.054, 0.076] | 0.578 [0.521, 0.634] | 0.003 [0.000, 0.006] | 0.914 [0.911, 0.917] | 0.155 | 0.052 |
| explore | 1.3 [1.0, 1.6] | 0.3 [0.2, 0.4] | 0.1 [0.1, 0.2] | 0.002 [0.000, 0.004] | 0.036 [0.017, 0.056] | 0.001 [0.000, 0.002] | 0.556 [0.553, 0.558] | 0.409 | 0.179 |
| deck-fixed | 16.0 [14.3, 17.5] | 2.8 [2.6, 3.1] | 0.0 [0.0, 0.1] | 0.065 [0.056, 0.075] | 0.597 [0.548, 0.653] | 0.003 [0.001, 0.007] | 0.907 [0.905, 0.908] | 0.259 | 0.072 |
| deck-v1 | 15.5 [13.9, 17.1] | 2.8 [2.5, 3.0] | 0.1 [0.0, 0.1] | 0.066 [0.056, 0.076] | 0.611 [0.561, 0.663] | 0.002 [0.000, 0.005] | 0.898 [0.896, 0.900] | 0.272 | 0.071 |

Per-source breakdown (session; averaged over the users that saw the source):

| policy | source | share of cards | history_yield | watchlist_yield |
|---|---|---|---|---|
| deck-v1 | discovery | 0.38 [0.37, 0.39] | 12.1 [10.6, 13.7] | 2.8 [2.5, 3.2] |
| deck-v1 | explore | 0.10 [0.10, 0.10] | 0.8 [0.6, 1.1] | 0.2 [0.1, 0.4] |
| deck-v1 | history | 0.52 [0.51, 0.53] | 20.1 [18.3, 22.0] | 3.3 [3.1, 3.6] |
| deck-fixed | discovery | 0.20 [0.20, 0.20] | 12.9 [11.5, 14.4] | 3.1 [2.7, 3.5] |
| deck-fixed | explore | 0.10 [0.10, 0.10] | 1.1 [0.7, 1.4] | 0.2 [0.1, 0.3] |
| deck-fixed | history | 0.70 [0.70, 0.70] | 18.9 [17.0, 20.8] | 3.1 [2.8, 3.4] |

| policy | cohort | n_users | watchlist_yield | tail_watchlist_yield | recall@20 | tail_recall@20 | pop_pct (ranking) |
|---|---|---|---|---|---|---|---|
| popularity | mainstream | 98 | 2.5 [2.2, 2.9] | 0.0 [0.0, 0.0] | 0.093 [0.072, 0.115] | 0.000 [0.000, 0.000] | 0.996 [0.995, 0.996] |
| popularity | middle | 107 | 2.6 [2.2, 3.1] | 0.0 [0.0, 0.0] | 0.046 [0.032, 0.063] | 0.000 [0.000, 0.000] | 0.995 [0.994, 0.995] |
| popularity | niche | 98 | 2.9 [2.3, 3.5] | 0.0 [0.0, 0.0] | 0.040 [0.029, 0.052] | 0.000 [0.000, 0.000] | 0.994 [0.994, 0.995] |
| knn-tfidf | mainstream | 98 | 1.7 [1.5, 2.0] | 0.2 [0.1, 0.2] | 0.052 [0.037, 0.069] | 0.005 [0.000, 0.014] | 0.879 [0.871, 0.886] |
| knn-tfidf | middle | 107 | 2.3 [1.9, 2.7] | 0.4 [0.3, 0.5] | 0.037 [0.023, 0.053] | 0.005 [0.001, 0.011] | 0.848 [0.838, 0.857] |
| knn-tfidf | niche | 98 | 2.4 [2.0, 2.9] | 0.5 [0.3, 0.6] | 0.038 [0.027, 0.050] | 0.013 [0.005, 0.024] | 0.801 [0.785, 0.817] |
| discovery | mainstream | 98 | 2.3 [2.0, 2.6] | 0.1 [0.0, 0.1] | 0.088 [0.065, 0.109] | 0.004 [0.000, 0.011] | 0.943 [0.939, 0.947] |
| discovery | middle | 107 | 2.9 [2.5, 3.4] | 0.1 [0.1, 0.2] | 0.057 [0.041, 0.077] | 0.004 [0.000, 0.011] | 0.933 [0.930, 0.936] |
| discovery | niche | 98 | 3.2 [2.6, 3.8] | 0.2 [0.1, 0.2] | 0.052 [0.037, 0.067] | 0.001 [0.000, 0.003] | 0.926 [0.922, 0.930] |
| deck-fixed | mainstream | 98 | 2.5 [2.1, 2.8] | 0.0 [0.0, 0.0] | 0.084 [0.063, 0.106] | 0.004 [0.000, 0.011] | 0.919 [0.915, 0.922] |
| deck-fixed | middle | 107 | 2.9 [2.5, 3.4] | 0.0 [0.0, 0.1] | 0.061 [0.046, 0.078] | 0.003 [0.000, 0.009] | 0.907 [0.903, 0.911] |
| deck-fixed | niche | 98 | 3.0 [2.6, 3.5] | 0.1 [0.0, 0.1] | 0.052 [0.038, 0.067] | 0.003 [0.000, 0.006] | 0.905 [0.901, 0.909] |
| deck-v1 | mainstream | 98 | 2.4 [2.1, 2.8] | 0.0 [0.0, 0.1] | 0.084 [0.062, 0.105] | 0.000 [0.000, 0.000] | 0.919 [0.915, 0.923] |
| deck-v1 | middle | 107 | 2.9 [2.5, 3.3] | 0.1 [0.0, 0.1] | 0.062 [0.047, 0.079] | 0.003 [0.000, 0.009] | 0.907 [0.904, 0.911] |
| deck-v1 | niche | 98 | 3.0 [2.5, 3.5] | 0.1 [0.0, 0.1] | 0.052 [0.038, 0.067] | 0.003 [0.000, 0.006] | 0.906 [0.902, 0.910] |

Report half only: n = 303 users of 605 sampled, ml-latest-small, 10 session rounds, seed 42, derived from MovieLens (research use only); weights tuned on MovieLens (research licence). popularity = today's TMDB popularity, which favours films still famous now.
<!-- /METRICS:E006 -->

## Example decks

<!-- EXAMPLES:E006 -->
Film data comes from TMDB. Three synthetic users, built only from the catalog (no MovieLens data): each deck is the first deck-v1 batch of 20 for that history, with the params.yaml settings.

**(a) A sci-fi / action fan who liked the 20 most popular Science Fiction films** (20 likes, 0 dislikes)

| position | title | year | source |
|---|---|---|---|
| 1 | Spider-Man: No Way Home | 2021 | history |
| 2 | Eternals | 2021 | discovery |
| 3 | Dune | 2021 | history |
| 4 | Avengers: Infinity War | 2018 | history |
| 5 | White Palace | 1990 | explore |
| 6 | Godzilla Minus One | 2023 | history |
| 7 | The Hunger Games: Mockingjay - Part 2 | 2015 | history |
| 8 | Guardians of the Galaxy Vol. 3 | 2023 | discovery |
| 9 | Avengers: Age of Ultron | 2015 | history |
| 10 | Iron Man 2 | 2010 | history |
| 11 | Spider-Man: Far From Home | 2019 | history |
| 12 | Thunderbolts* | 2025 | discovery |
| 13 | Captain America: Civil War | 2016 | history |
| 14 | Iron Man 3 | 2013 | history |
| 15 | Some Came Running | 1958 | explore |
| 16 | Captain America: The Winter Soldier | 2014 | history |
| 17 | The Dark Knight Rises | 2012 | history |
| 18 | The Mandalorian and Grogu | 2026 | discovery |
| 19 | Weapons | 2025 | history |
| 20 | The Martian | 2015 | history |

**(b) A romance / comedy fan who liked 20 popular Romance or Comedy films and disliked 5 horror films** (20 likes, 5 dislikes)

| position | title | year | source |
|---|---|---|---|
| 1 | Toy Story 4 | 2019 | history |
| 2 | The Love Hypothesis | 2026 | discovery |
| 3 | Moana 2 | 2024 | history |
| 4 | Home Alone 3 | 1997 | history |
| 5 | Taylor Swift: Reputation Stadium Tour | 2018 | explore |
| 6 | Toy Story | 1995 | history |
| 7 | Deadpool 2 | 2018 | history |
| 8 | Encanto | 2021 | discovery |
| 9 | Minions | 2015 | history |
| 10 | Deadpool | 2016 | history |
| 11 | Minions: The Rise of Gru | 2022 | history |
| 12 | Onward | 2020 | discovery |
| 13 | Memories of Murder | 2003 | history |
| 14 | Snowpiercer | 2013 | history |
| 15 | Mrs. Miniver | 1942 | explore |
| 16 | Forrest Gump | 1994 | history |
| 17 | The Last Sunrise | 2026 | history |
| 18 | One Night Only | 2026 | discovery |
| 19 | Home Alone 4 | 2002 | history |
| 20 | Sense and Sensibility | 1995 | history |

**(c) A cinephile who liked 20 Drama or History films with a popularity percentile between 0.3 and 0.7, non-English films first** (20 likes, 0 dislikes)

| position | title | year | source |
|---|---|---|---|
| 1 | Pokémon the Movie: White - Victini and Zekrom | 2011 | history |
| 2 | You+Me - Against the World | 2026 | discovery |
| 3 | Infernal Affairs | 2002 | history |
| 4 | The Human Condition II: Road to Eternity | 1959 | history |
| 5 | Hatari! | 1962 | explore |
| 6 | A Frozen Flower | 2008 | history |
| 7 | RRR | 2022 | history |
| 8 | Snowpiercer | 2013 | discovery |
| 9 | Pokémon the Movie: Kyurem vs. the Sword of Justice | 2012 | history |
| 10 | Pokémon the Movie: I Choose You! | 2017 | history |
| 11 | Shin Godzilla | 2016 | history |
| 12 | Tae Guk Gi: The Brotherhood of War | 2004 | discovery |
| 13 | Surviving Hurricane Otis | 2026 | history |
| 14 | Hope | 2013 | history |
| 15 | A Pigeon Sat on a Branch Reflecting on Existence | 2014 | explore |
| 16 | Ramayana: Rise of a Legend | 2026 | history |
| 17 | A Silent Voice: The Movie | 2016 | history |
| 18 | A Taxi Driver | 2017 | discovery |
| 19 | The Admiral: Roaring Currents | 2014 | history |
| 20 | Kalki 2898-AD | 2024 | history |
<!-- /EXAMPLES:E006 -->

## What only dogfooding can check

- How `not_for_me` feels: whether a weaker, wider negative anchor hides the right films, and whether people use it instead of skip.
- Whether the mix feels right: whether 70 / 20 / 10 (or the adaptive share) shows enough seen films to be fun, and enough new ones to be useful, with real swiping.
- Whether 30 English-only onboarding films are enough to start: the simulator begins from an empty history, so it cannot say how good the first batches are for someone who has only rated those 30.

## Verdict

Pass, and adaptive stays the default (`deck.mix.adaptive: true`). Both variants pass all three M5.4 checks on the report half: deck-v1 history yield 15.5 [13.9, 17.1] against 0.9 × popularity's 14.2, watchlist yield 2.8 [2.5, 3.0] against kNN TF-IDF's 2.2 [1.9, 2.4] (CIs do not overlap) and session coverage 0.272 against the 5% floor. The fixed 70/20/10 mix scores the same within noise (watchlist yield 2.82 for fixed vs 2.78 for adaptive, CIs overlap), so by the rule the roadmap's adaptive design is kept.

How the adaptive share behaved: on MovieLens users it settled at about 52% history / 38% discovery / 10% explore, because these simulated users have seen only some of what the history source shows. Per card, history finds the most seen films (about 20 per 100 cards against 12 for discovery), and history and discovery cards end on the watchlist at similar rates (2.8 to 3.3 per 100). Explore cards are almost never seen (1 per 100) or watchlisted (0.1 to 0.2 per 100), which is the price of covering new genre and decade cells, and it is why coverage jumps from 0.09 (history alone) to 0.27.

Things the example decks show that the metrics don't: the first run offered four horror films to user (b), who disliked horror, because the history source took boosts from disliked films (they are seen films). After the owner's review (2026-12-03) dislikes no longer boost and push similar films down (E004, "Dislikes"); deck (b) above now has no horror, and the deck still passes every check (history yield 16.1 before the fix, 15.5 after). The cinephile deck still pulls in Pokémon films through Japanese-language similarity; that is for dogfooding to judge.
