# Decision log

Decisions from `docs/ROADMAP.md` §1, plus later decisions. Each entry has a status (CONFIRMED or PROPOSED) and a source. Update this file in the same PR whenever a decision changes.

## CONFIRMED

### D1 Movies only
Status: CONFIRMED (27 Nov 2026)
No TV anywhere: no ingestion, schema, UI or metrics.
Source: Owner, 27 Nov 2026 (roadmap §1)

### D2 Non-commercial first, paid later
Status: CONFIRMED (undated in roadmap)
Use the free TMDB API with attribution now. Keep everything licence-ready for a later commercial TMDB agreement.
Source: Owner (roadmap §1)

### D3 Popularity is a low-weight signal
Status: CONFIRMED (undated in roadmap)
Popularity is one of many signals, in its own small feature block with a tunable weight. It is never a target. History-mode weighting is open question Q3.
Source: Owner (roadmap §1)

### D4 TMDB ratings are a weak signal
Status: CONFIRMED (undated in roadmap)
`vote_average` is stored, given low weight, never used as a target, and not shown on cards.
Source: Owner (roadmap §1)

### D5 Two goals, one deck
Status: CONFIRMED (undated in roadmap)
(a) Rebuild the user's viewing history, (b) recommend unseen films. The goals have separate objectives but share one deck.
Source: Owner and master plan (roadmap §1)

### D6 Minimalist app
Status: CONFIRMED (27 Nov 2026)
One deck screen, one lists screen, one settings screen. Four gestures plus two buttons.
Source: Owner, 27 Nov 2026 (roadmap §1)

### D7 Gestures
Status: SUPERSEDED by D11 (29 Nov 2026)
Right = seen and liked. Left = seen and didn't like. Up = watchlist. Down = skip. Plus a "less like this" button and an undo button. The buttons were added in the roadmap, see Q2 and roadmap §10.
Source: Owner (roadmap §1, §2.1)

### D8 Item clustering stays a research track
Status: CONFIRMED (undated in roadmap)
Clustering ships only where it measurably helps (diversity, cold start, explanations) over plain nearest neighbours.
Source: Master plan D005 (roadmap §1)

### D9 Milestones have gates, not dates
Status: CONFIRMED (undated in roadmap)
Source: This plan (roadmap §1)

### D10 TMDB auth: v4 read token as Bearer header
Status: CONFIRMED (28 Nov 2026)
The v4 read access token (`TMDB_READ_ACCESS_TOKEN`) is sent as an `Authorization: Bearer` header. It is optional. When unset, no auth header is sent, which is only useful in environments where a proxy injects the header. The `api_key` query parameter is not used.
Source: Owner decision recorded with M0.1, 28 Nov 2026 (implemented in M0.2, roadmap §5)

### D11 Gestures: the 2×2 contract
Status: CONFIRMED (29 Nov 2026)
Right = seen and liked. Left = seen and didn't like. Up = haven't seen, want to see (watchlist). Down = haven't seen, not for me (`not_for_me`, a weaker negative than dislike). Skip and Undo are buttons. There is no separate "less like this" button. Supersedes D7 and answers Q2.
Amended by D27 (9 Dec 2026): adds Meh and Superstar.
Source: Owner, 29 Nov 2026 (Cornpop prototype; built in Phase 4, PR #3)

### D27 Meh and Superstar ratings (amends D11)
Status: CONFIRMED (9 Dec 2026)
Swipes are unchanged (D11). Meh ("Seen · Meh") is a button that marks a film seen with a neutral rating: it maps to `seen_neutral`, a mild pull toward similar films and never a push down. Superstar is a tap on the card's ☆ (top right) that counts as a right swipe (seen and liked) plus a star flag (`user_item_state.superstar`). Skip moves to the bottom right, and Skip and Undo stay buttons. The taste-profile weights are `deck.profile.w_superstar: 2.0` and `w_meh: 0.1`, the owner's priors, kept by E007.
Source: Owner, 9 Dec 2026 (mockup in project thread); built in M5.5

## PROPOSED

Open questions from `docs/ROADMAP.md` §10. Each stays PROPOSED until the owner answers. The default applies until then.

- **Q1** Left = "seen, didn't like". People used to Tinder may swipe left on films they never saw. Keep it as is, with labels and undo to catch it? Default until answered: Keep it as is (now D11), with labels and undo to catch it, and review in M4.4.
- **Q3** Popularity strongly predicts having seen a film, but only weakly predicts liking it. Allow a higher popularity weight inside the history source's scoring rule, while keeping it low for discovery? Default until answered: Allowed in the history source only, tuned in the harness. Discovery stays low.
- **Q4** Catalog target size and eligibility: languages, earliest year, minimum runtime? Default until answered: 15k films, all languages (stratified), from 1920, at least 40 minutes.
- **Q5** Do you have a Letterboxd or IMDb export for personal ground truth (M2.4)? Default until answered: Skip M2.4 if not.
- **Q6** Which private bucket for the DVC remote and backups (R2, B2 or S3)? Default until answered: Cloudflare R2 (free tier).
- **Q7** Auth for the beta: invite code plus password, or a hosted sign-in? Default until answered: Invite code plus password.

Decisions made on the owner's behalf during Phase 4 (PR #3). Each stays PROPOSED until the owner confirms or changes it.

### D12 Heart commits to the watchlist
Status: PROPOSED (29 Nov 2026)
The heart on a deck card commits `watchlist` and the card flies up, like ↑. It is not a toggle as in the prototype.
Source: Run B, made on the owner's behalf (PR #3)

### D13 Skip is a quieter button; skipped films resurface
Status: PROPOSED (29 Nov 2026)
Skip is a separate, quieter button (key S). A skipped film may resurface after 30 days, at most twice. These settings are env vars in `apps/api/settings.py` (`NEXTWATCH_SKIP_RESURFACE_DAYS`, `NEXTWATCH_SKIP_MAX_RESURFACES`), not `params.yaml`.
Source: Run B, made on the owner's behalf (PR #3)

### D14 Onboarding: 30-film taste baseline
Status: PROPOSED (29 Nov 2026)
10 genre groups × 3 eras (≤1979, 1980–99, 2000+), best-known film per cell by vote_count, one per collection. Skipping an onboarding film counts toward the 30, and it can resurface in the normal deck after 30 days. "I'm done, show me my picks" (shown from 15) ends onboarding for good, via `users.onboarded_at`. Known gap: all 30 are English-language.
Source: Owner likes the prototype's 30-film baseline (29 Nov 2026); selection rule by Run B (PR #3)

### D15 Impressions are logged when served
Status: PROPOSED (29 Nov 2026)
An impression is logged when `/deck` or `/onboarding` serves a card (including prefetched cards), not when it is rendered. A card put back by undo reuses its impression.
Source: Run B, made on the owner's behalf (PR #3)

### D16 Event semantics: watchlist removal and re-rating
Status: PROPOSED (29 Nov 2026)
`watchlist_remove` resolves the film: it never returns to the deck, and its preference stays unchanged. `supersedes_event_id` is accepted only on undo and on the four re-rating actions.
Source: Run B, made on the owner's behalf (PR #3)

### D17 Phase 4 UI scope
Status: PROPOSED (29 Nov 2026)
The Tonight tab is the deck straight away. The prototype's filter form (genres, age rating, services), scores, streaming, "Because you liked", tags, reset and history are dropped. Settings has the user's name and counts, How swiping works, a privacy note, Sign out, and the TMDB attribution. The "Cornpop" name is kept in the UI, set by one `APP_NAME` constant in `app.js`.
Source: Run B, made on the owner's behalf (PR #3)

### D18 pytest-playwright from PyPI
Status: PROPOSED (29 Nov 2026)
pytest-playwright comes from PyPI because the conda-forge playwright 1.65.2 driver can't launch Chromium. pixi needs `conda-pypi-map = false` because it can't fetch its mapping file through the cloud proxy, so PyPI pytest 9.2 shadows conda pytest 9.0.3 (still inside the pin).
Source: Run B (PR #3)

Decisions approved in the Run C plan or made during Phase 5 (PR #8). Each stays PROPOSED until the owner confirms it.

### D19 History source is a scoring rule
Status: PROPOSED (2 Dec 2026)
Popularity plus boosts near seen films. No trained P(seen) model or Brier plot in Phase 5; a model may come in Phase 8. Disliked films don't feed the boosts and push similar films down (`w_neg`), set by hand after the owner's review on 3 Dec 2026, at a small cost in MovieLens history yield (E004).
Source: Owner, Run C plan (2 Dec 2026)

### D20 Deck text block is TF-IDF
Status: PROPOSED (2 Dec 2026)
MiniLM embeddings didn't beat TF-IDF on MovieLens (E003), so the deck uses TF-IDF. The embedding code stays.
Source: Run C, Phase 5 (PR #8)

### D21 No clusters in the deck
Status: PROPOSED (2 Dec 2026)
Cluster-diversified kNN didn't help (E002). The deck uses MMR and a collection cap instead. Consistent with D8.
Source: Run C, Phase 5 (PR #8)

### D22 "Because you liked" moves to Phase 8
Status: PROPOSED (2 Dec 2026)
The one-line reason moves from Phase 5 to Phase 8 as M8.6.
Source: Owner, Run C plan (2 Dec 2026)

### D23 Deck evaluation protocol
Status: PROPOSED (2 Dec 2026)
Seeded 50/50 tune/report user split. Tune on the tune half only and report on the other. 10 rounds in session mode. Long-tail metrics (films outside the catalog's top 20% by popularity (`eval.tail_pct: 0.8`; at the median only 6% of MovieLens ratings are tail, so the metric was ~0 for every method)) and user cohorts (terciles of the popularity of each user's pre-cutoff likes). Bootstrap CIs. MovieLens-tuned numbers are marked (research licence).
Source: Run C, Phase 5 (PR #8)

### D24 not_for_me in the deck
Status: PROPOSED (2 Dec 2026)
`not_for_me` is a weaker, wider negative anchor than dislike (lower weight, lower cosine radius). MovieLens can't produce it, so it is covered by unit tests only.
Source: Run C, Phase 5 (PR #8)

### D25 The app serves deck-v1 with the adaptive mix
Status: PROPOSED (2 Dec 2026)
`/deck` serves the Phase 5 deck (`deck-v1`) by default, with the adaptive history share (`deck.mix.adaptive: true`, start 70/20/10). Fixed and adaptive tied within noise on the report half (E006), so the roadmap design is kept. The Phase 4 random deck stays available with `NEXTWATCH_DECK_POLICY=random-v0`, and the app falls back to it, with a warning, if the feature vectors are missing or don't match the catalog.
Source: Run C, Phase 5 (PR #8)

### D26 Niche-aware popularity weight stays off
Status: PROPOSED (2 Dec 2026)
M5.3b is built (`deck.niche`) but off. On the report half it kept every bar, but the niche-cohort tail-recall gain (0.002 to 0.004) was within noise (E005). Retest on personal data in Phase 8, next to M8.1. E007 rerun (9 Dec 2026): the niche tail-recall gain fell to 0.001 vs 0.001, which supports keeping it off.
Source: Run C, Phase 5 (PR #8)
