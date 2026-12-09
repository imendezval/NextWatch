# NextWatch Roadmap v2

**Status:** Proposed. It replaces the pasted phased roadmap from 27 Nov 2026.
**Owner:** Iñigo. **Repo:** `imendezval/NextWatch`, branch `dev`.
**Companion doc:** `movie_tinder_project_master.md` is the product and research spec. This file is the build plan.
**Audience:** the owner, and Claude Code sessions that build from it. Each milestone is meant to be one pull request with checks that can be verified.

---

## 0. How to use this plan (for Claude Code)

- Branch from `dev`. Build **one milestone per pull request**, titled `M<phase>.<n>: <name>`, for example `M0.2: Secure TMDB client`.
- A milestone is done only when every **Done when** check passes. Tick it in §11 and link the PR.
- Before opening a PR, run `pixi run lint`, `pixi run typecheck` and `pixi run test`. CI must be green.
- Every data step becomes a `dvc.yaml` stage with declared `deps`, `outs`, `params` and, where it applies, `metrics`. Don't hard-code tunables. They go in `params.yaml`.
- **Never commit** `data/`, `.env`, TMDB dumps, MovieLens files or any user data. Test fixtures are synthetic or hand-trimmed to the few fields a test needs, under `tests/fixtures/`.
- **User data never goes into DVC or git.** It lives only in the app database and its private backups.
- When a decision in §1 changes, update `docs/DECISIONS.md` in the same PR.
- **Ask the owner before you:** change gesture semantics, add a paid service, deploy anything public, delete data, or run a full catalog ingest for the first time.
- Keep the existing stack: pixi with Python 3.11, ruff, mypy, pytest, pandas, Pandera, DuckDB, DVC. Add a dependency only when a milestone needs it.

---

## 1. Locked decisions

| ID | Decision | Source |
|---|---|---|
| D1 | **Movies only.** No TV anywhere: no ingestion, schema, UI or metrics. | Owner, 27 Nov 2026 |
| D2 | **Non-commercial first, paid later.** Use the free TMDB API with attribution now. Keep everything licence-ready for a later commercial TMDB agreement. | Owner |
| D3 | **Popularity is a low-weight signal**, one of many, in its own small feature block with a tunable weight. It is never a target. See open question Q3 for history mode. | Owner |
| D4 | **TMDB ratings (`vote_average`) are a weak signal.** Store them, give them low weight, never use them as a target, and don't show them on cards. | Owner |
| D5 | **Two goals:** (a) rebuild the user's viewing history, (b) recommend unseen films. They have separate objectives but share **one deck**. | Owner and master plan |
| D6 | **Minimalist app.** One deck screen, one lists screen, one settings screen. Four gestures plus two buttons. | Owner, 27 Nov 2026 |
| D7 | **Gestures:** right = seen it and liked it, left = seen it and didn't like it, up = watchlist, down = skip. Plus a "less like this" button and an undo button. | Owner. The buttons were added in this plan, see §10 |
| D8 | **Item clustering stays a research track.** It ships only where it measurably helps (diversity, cold start, explanations) over plain nearest neighbours. | Master plan D005 |
| D9 | **Milestones have gates, not dates.** | This plan |

---

## 2. Interaction design (the core contract)

### 2.1 Gesture semantics

Store the **meaning** of each action, never only the gesture.

| Input | Stored action | History meaning | Preference meaning | Strength |
|---|---|---|---|---|
| Swipe right or → key | `like` | **Seen** | Liked | Strong positive |
| Swipe left or ← key | `dislike` | **Seen** | Disliked | Strong negative, for this film |
| Swipe up or ↑ key, or heart button | `watchlist` | **Not seen** (as of now) | Wants to watch | Positive intent, not enjoyment |
| Swipe down or ↓ key | `not_for_me` | **Not seen** | Not for me (wider, weaker negative than dislike) | Weak negative, for the region around the film |
| "Seen · Meh" button | `seen_neutral` (preference `meh`) | **Seen** | Neutral | Mild pull toward similar films, never a push down |
| ☆ Superstar (top right of card) | `like` + `superstar` flag | **Seen** | Liked, starred (weighs 2× a like in the profile) | Strong positive |
| Skip button (bottom right) | `skip` | **Unknown** (not seen, not sure, or not now) | None | ≈ 0. **Never** treat it as a dislike |
| Undo button or Backspace | `undo` | Reverts the previous action | Reverts it | n/a |
| Lists screen: "Watched it?" on a watchlist item (Loved it / Liked it / Meh / Didn't like) | `like` (+ superstar for Loved it) / `seen_neutral` / `dislike` | **Seen** | Liked / Meh / disliked | Strong. Closes the discovery loop |
| Lists screen: remove from watchlist | `watchlist_remove` | Unchanged | Weak negative intent | Weak |

Rules:
- Right and left **imply seen**. That makes every history card a taste label too, which is the main cold-start advantage of this design.
- Down means "not for me" for a film the user hasn't seen, which is a weaker negative than dislike. Meh and Superstar let people rate a film they have seen without a swipe (D27).
- Swipe labels are always visible on screen (for example "Seen 👍", "Seen 👎", "Want", "Skip"), and there are buttons for every action.
- Undo works across a reload and targets one specific event.
- A skipped film can come back after `skip_resurface_days` (default 30), at most `skip_max_resurfaces` times (default 2). A film that was liked, disliked or watchlisted never comes back to the deck.

### 2.2 Card content (minimal)

Poster, title, year, runtime, up to three genres, director, and a two-line overview that expands on tap. No TMDB score. There's an optional one-line reason ("Because you liked *X*") from Phase 8 (M8.6), and it must name a real contributing film. The TMDB attribution lives in the footer and the About page.

### 2.3 Screens

1. **Deck.** Cards, swipe gestures, arrow keys, visible buttons, an undo button, and a "less like this" button.
2. **Lists.** Tabs for Liked, Disliked and Watchlist. Watchlist items get "Watched it 👍/👎" and "Remove". The lists are searchable.
3. **Settings / About.** Export my data, delete my account, TMDB attribution, privacy note.

Platform: a mobile-first web page (it becomes a PWA in Phase 7), served by the API. Plain HTML, CSS and JavaScript with pointer events for swiping. No build step and no native app.

### 2.4 One deck, three candidate sources

Each deck batch (default 20 cards) mixes:
- **History cards**, with high P(seen): these rebuild the viewing history and collect taste labels.
- **Discovery cards**, with high predicted interest among films not known to be seen.
- **Exploration cards** (default 10%), from under-explored regions of the catalog, so the model keeps learning.

The ratio adapts. Early on it leans towards history (default 70/20/10). As the recent seen-yield falls (fewer right or left swipes per 100 cards), it moves towards discovery. The mixing parameters live in `params.yaml`.

---

## 3. Target repository layout

It extends what `dev` already has. Nothing gets moved for the sake of it.

```
NextWatch/
├─ apps/
│  ├─ ingest/        # exists: TMDB client, raw writer, normalize, curate (+ catalog selection, change sync)
│  ├─ features/      # feature blocks → item vectors
│  ├─ cluster/       # clustering experiments (research track)
│  ├─ recsys/        # user profiles, candidate sources, scoring, deck mixer (Policy interface)
│  ├─ eval/          # MovieLens + personal ground truth, simulator, metrics, baselines
│  └─ api/           # FastAPI app, DB models, Alembic migrations, static/ (the one-page UI)
├─ data/             # DVC-managed (raw/, interim/, curated/, features/, models/, eval/); never in git
├─ tests/            # unit, integration, API, UI smoke; fixtures/ (synthetic)
├─ docs/
│  ├─ ROADMAP.md     # this file
│  ├─ DECISIONS.md   # decision log (CONFIRMED / PROPOSED / SUPERSEDED, dated)
│  ├─ experiments/   # one record per experiment (template in §9.3)
│  └─ reports/       # catalog reports, beta findings
├─ docker/           # Phase 7 only
├─ .github/workflows/ci.yml
├─ .pre-commit-config.yaml
├─ CLAUDE.md         # short build conventions for Claude Code (from §0)
├─ dvc.yaml
├─ params.yaml
└─ pixi.toml
```

---

## 4. Phase overview

| Phase | Name | Outcome | Depends on |
|---|---|---|---|
| 0 | Harden the foundation | Safe, tested, reproducible ingest of what exists | none |
| 1 | Real catalog | 10k to 20k films, not just the popular ones, fully normalized | 0 |
| 2 | Evaluation harness | One command scores any deck policy on both goals | 1 |
| 3 | Content features and baselines | Item vectors, a kNN recommender, clustering verdict | 1, 2 |
| 4 | Minimal swipe app (local) | You swipe and every event is stored correctly | 1 (can run in parallel with 2 and 3) |
| 5 | Deck policy | Personalized deck mixing history, discovery and exploration. **Personal MVP** | 3, 4 |
| 6 | Refresh automation | Catalog and artifacts refresh weekly without you | 1 (finish after 5) |
| 7 | Deploy and friends beta | Small, private, GDPR-aware deployment for 5 to 20 people. **Beta MVP** | 5 |
| 8 | Learn from feedback | Models improve from real swipes | 7 and enough data |
| 9 | Commercial readiness and scale | Licences, legal, payments, scale on evidence | 8 and owner decision |

---

## 5. Phases and milestones

### Phase 0: Harden the foundation

**Goal:** make the existing ingest safe, idempotent, tested and reproducible before scaling it.
**Not in scope:** Docker, cloud compute, schedulers.

**M0.1 Docs and conventions**
- Copy this file to `docs/ROADMAP.md`. Create `docs/DECISIONS.md` from §1, and `CLAUDE.md` from §0 (kept short).
- Rewrite `README.md`: what the project is, setup (`pixi install`, `cp .env.example .env`), main tasks, and the TMDB attribution notice.
- Remove the unused AWS variables from `.env.example`, or document them once M0.6 picks a remote.
- **Done when:** the files exist, and following the README on a clean clone reaches a working `pixi run ingest-small`, given a token.

**M0.2 Secure TMDB client**
- Switch from the `api_key` query parameter to the v4 read access token in an `Authorization: Bearer` header (`TMDB_READ_ACCESS_TOKEN`).
- Handle 429 by honouring `Retry-After`. Retry 5xx with backoff, and fail fast on other 4xx.
- Make sure no token appears in URLs, logs or exception messages.
- Keep the rate configurable (default 10 requests per second, which stays under TMDB's limit).
- **Done when:** a unit test with mocked `requests` asserts the header is sent and there's no `api_key` parameter, another test asserts a 429 with `Retry-After` is retried, and `grep -r api_key apps/` finds nothing.

**M0.3 Idempotent, resumable ingest**
- Add a fetch manifest at `data/raw/tmdb/_manifest.jsonl` with one record per request: `movie_id`, `endpoint`, `fetched_at`, `status`, `error`.
- Skip films already fetched unless `--refresh` is passed. Failed IDs go to a failure list that `--retry-failed` reprocesses.
- **Done when:** a test with a mocked client shows a second run makes **0** detail calls, an interrupted run resumes where it stopped, and failures are listed.

**M0.4 Curate deduplication bug fix**
- `build_curated.py` currently reads every `ingest_date=*`, so a second ingest on another day creates duplicate `movie_id`s and breaks `movies_schema` (`unique=True`). Keep the **latest** raw file per `movie_id`.
- Turn TMDB's `0` budget and revenue (which mean "unknown") into null.
- **Done when:** a test with fixtures holding the same film on two dates produces one row with the newer data, and `budget == 0` becomes null.

**M0.5 Tests, CI and pre-commit**
- Add `tests/` with synthetic fixtures covering the client, writer, normalize, curate and schemas.
- Add `.github/workflows/ci.yml` running `pixi run lint`, `pixi run typecheck` and `pixi run test` on every push and PR. Add `.pre-commit-config.yaml` with ruff check and format.
- Add a CI check that fails if anything under `data/` (other than `.dvc` and `.gitignore` files) is committed.
- **Done when:** CI is green on the PR, and the `test` and `typecheck` tasks no longer point at a missing folder.

**M0.6 DVC pipeline and a reachable private remote**
- Write `dvc.yaml` stages `ingest` and `curate`, with `params.yaml` holding pages, rate, language and so on.
- `data/curated.dvc` currently records **0 files**. Remove it, since curated data becomes a pipeline output.
- Replace the local remote with a **private** S3-compatible bucket (Cloudflare R2, Backblaze B2 or AWS S3; `dvc-s3` is already installed). Credentials stay in `.dvc/config.local` or environment variables, never in git. *Owner action: create the bucket and keys.*
- **Done when:** on a second machine or in CI, `dvc pull` followed by `dvc repro` reports everything up to date, and the curated outputs have more than 0 files.

**Phase 0 gate:** CI is green. Ingest is idempotent. Curated data is reproducible from the remote. No secrets appear in code or logs.

---

### Phase 1: Real catalog

**Goal:** a catalog of 10k to 20k films that represents decades, languages and genres, not just "the most popular 10k". `/discover` sorted by popularity stops at 500 pages, about 10k films.
**Not in scope:** TV, streaming providers, images beyond `poster_path`.

**M1.1 Candidate IDs from the daily export**
- Download TMDB's daily movie ID export (`movie_ids_MM_DD_YYYY.json.gz`). Drop `adult=true` and `video=true`, and keep IDs above a **low** popularity floor (`catalog.pop_floor`), only to remove junk.
- Write it as a DVC stage `catalog_ids` producing `data/interim/candidate_ids.parquet`.
- **Done when:** the stage runs, logs counts before and after each filter, and the floor sits in `params.yaml`.

**M1.2 Detail fetch at scale**
- Fetch details with `append_to_response=credits,keywords,release_dates`, using the M0.3 resume logic. *Ask the owner before the first full run.*
- **Done when:** at least 98% of candidates are fetched, failures are listed in the manifest, and the run time and request count are logged.

**M1.3 Eligibility and stratification**
- Eligibility filters (all in `params.yaml`): `status == Released`, `runtime ≥ 40`, overview present, release date present, poster present, and `vote_count ≥ catalog.min_votes`. The vote count filter is for data quality, not a quality judgement.
- Stratify: cap films per (decade × original-language group) bucket so recent English-language films don't dominate, until the target size is reached.
- Output `data/curated/catalog.parquet`, the list of eligible `movie_id`s with a `catalog_version`.
- **Done when:** `docs/reports/catalog_v1.md` shows the distribution by decade, language and genre, the share of films from the top-10k-by-popularity, and the final size, which falls within the target.

**M1.4 Full normalization**
- Add tables: `collections` and `movie_collection` (from `belongs_to_collection`, which is key for franchise expansion), `movie_countries`, `movie_companies`, `movie_languages`, and `movie_certifications` (from `release_dates`).
- Pandera schemas for every table, plus referential checks: every `movie_id` in a link table exists in `movies`.
- Extend `scripts/duckdb_sanity.py` to cover the new tables.
- **Done when:** validation passes on the full catalog, and the fixture-based tests cover every normalizer.

**M1.5 Licence-readiness**
- Add provenance columns on curated tables: `source = 'tmdb'`, `fetched_at`, `endpoint`.
- Add a README section saying TMDB data stays in private storage, is never redistributed, and carries attribution. Embeddings and derived features are tracked as derived from TMDB data, for the later commercial review.
- **Done when:** the provenance columns exist and the CI data guard from M0.5 is active.

**Phase 1 gate:** the catalog report is reviewed by the owner, all tables validate, and the full pipeline reproduces with `dvc repro`.

---

### Phase 2: Evaluation harness

**Goal:** before building models, be able to score any deck policy on **both** goals with one command. Without this, only proxy numbers like silhouette scores exist, and they don't say whether recommendations are good.

**M2.1 MovieLens loader** (research use only, see Phase 9)
- Download `ml-latest-small` for development and `ml-32m` for full runs, chosen in `params.yaml`. Map films through `links.csv` → `tmdbId` to the catalog.
- **Done when:** a DVC stage produces mapped interactions, and a report gives the share of MovieLens films and ratings covered by the catalog.

**M2.2 Policy interface and gesture simulator**
- Define `Policy.next_cards(user_state, n) -> list[Card]` in `apps/recsys/`. Every later recommender implements it.
- Simulated user, using a per-user **time split** at a cutoff:
  - A film rated before the cutoff with rating ≥ `like_threshold` (default 4.0) gives `like`. A rating ≤ `dislike_threshold` (default 2.5) gives `dislike`. Ratings in between count as seen with no preference label.
  - A film rated **after** the cutoff counts as unseen at the cutoff but will be watched, so it gives `watchlist`.
  - Any other film gives `skip`.
- **Done when:** results are deterministic for a given seed, and unit tests cover every mapping rule.

**M2.3 Metrics and baselines**
- Metrics:
  - **History yield:** seen cards (right or left) per 100 cards.
  - **Taste-label yield:** like or dislike per 100 cards.
  - **Discovery:** Recall@K and NDCG@K on post-cutoff films.
  - **Catalog coverage.**
  - **Intra-list diversity.**
  - **Mean popularity percentile of shown cards**, as a bias monitor.
  - All metrics per user, with confidence intervals across users.
- Baselines: random eligible, popularity-only, genre overlap.
- **Done when:** `dvc exp run` writes `data/eval/metrics.json`, and `docs/experiments/E000_baselines.md` holds the baseline table.

**M2.4 Personal ground truth**
- Import your own Letterboxd or IMDb CSV export and match it to TMDB IDs (by title plus year, then by TMDB search for the rest). Store it privately. It's user data, so it never goes into git or DVC.
- **Done when:** at least 90% of rows match, unmatched rows are listed, and the harness can run on "you" as one user.

**Known caveat:** MovieLens users skew towards popular, older and US-centric films. Read results as relative comparisons between policies, not absolute truth.

**Phase 2 gate:** baseline numbers exist for both goals, and a new policy can be scored with one command.

---

### Phase 3: Content features, kNN baseline, clustering

**Goal:** item vectors and a first recommender that beats the baselines, and a clear verdict on clustering.

**M3.1 Feature blocks**
- Blocks, each L2-normalized, with weights in `params.yaml` (`features.weights.*`):
  - `text`: TF-IDF on overview, tagline and keywords.
  - `genre`: multi-hot.
  - `people`: TF-IDF tokens for director, writers, top-5 cast and composer.
  - `era`: decade one-hot plus a smoothed year.
  - `runtime`: bins.
  - `origin`: original language and countries.
  - `collection`: one-hot.
  - `pop`: log popularity, log vote count, vote average. This is the **separate low-weight block** (D3, D4).
- Missing data is explicit: for example, a missing overview gives a zero text block plus a flag.
- Output `data/features/item_vectors.npz` and a feature manifest (version, block dimensions, params hash).
- **Done when:** a DVC stage runs, and the tests cover shapes, normalization and missing-data handling.

**M3.2 kNN baseline policy**
- Brute-force cosine similarity with NumPy. 20k × a few hundred dimensions takes milliseconds, so no FAISS is needed.
- A positive-centroid profile serves as the simplest policy.
- **Done when:** the policy is scored in the harness against the baselines, and `docs/experiments/E001_knn.md` holds the results plus a manual "similar films" check for 20 well-known titles.

**M3.3 Sentence embeddings (upgrade test)**
- Compare TF-IDF against `all-MiniLM-L6-v2`, or a multilingual model, for the `text` block.
- **Done when:** the experiment record is written and the winner becomes the default.

**M3.4 Clustering experiments** (research track)
- Reduce with TruncatedSVD or PCA, then run K-means for K ∈ {16, 32, 64, 128} × 5 seeds, plus HDBSCAN on the reduced vectors.
- Measure silhouette, stability (adjusted Rand index across seeds), the size distribution, and a "cluster card" per cluster (top genres, keywords and titles). Draw a UMAP plot for viewing only.
- Use `dvc exp` for params and metrics. W&B is optional, if you want the dashboards.
- **Done when:** `docs/experiments/E002_clustering.md` is written with a chosen configuration, or a documented "no clear structure".

**M3.5 Clustering utility test**
- Compare a cluster-diversified deck against plain kNN in the harness: coverage and diversity at equal Recall@K, and cold-start history yield.
- **Done when:** the decision (adopt for diversity, cold start or explanations, or reject) is recorded in `docs/DECISIONS.md`.

**Phase 3 gate:** a content policy beats the genre baseline on discovery, or the reason it doesn't is documented, and the clustering decision is made.

---

### Phase 4: Minimal swipe app (local, single user)

**Goal:** you can swipe through the real catalog, and every action is stored with correct semantics. You become user #1. This can start as soon as Phase 1 is done.

**M4.1 Database schema and migrations**
- Use SQLAlchemy and Alembic, with SQLite locally (Postgres in Phase 7 needs only a config change).
- Tables:
  - `users`
  - `impressions` (`impression_id`, `user_id`, `movie_id`, `shown_at`, `position`, `source` ∈ {history, discovery, explore}, `score`, `policy_version`)
  - `events` (`event_id` (client-generated UUID, unique), `impression_id`, `user_id`, `movie_id`, `action`, `client_ts`, `server_ts`, `supersedes_event_id`)
  - `user_item_state` (`user_id`, `movie_id`, `seen` ∈ {yes, no, unknown}, `preference` ∈ {like, dislike, less, none}, `on_watchlist`, `skip_count`, `last_shown_at`, `updated_at`)
  - `user_profiles` (`user_id`, `profile_version`, vectors, `updated_at`)
- `user_item_state` is derived from `events` by one pure function, so it can always be rebuilt.
- **Done when:** `alembic upgrade head` works from empty, and the tests cover every action in §2.1 → state transition, including undo and watched-from-watchlist.

**M4.2 API**
- `GET /deck?n=20` returns cards plus `impression_id`s. Until Phase 5 it uses the Phase 3 policy, or random eligible films.
- `POST /events` takes a batch and is idempotent on `event_id`. `undo` is an event with `supersedes_event_id`.
- `GET /lists?kind=liked|disliked|watchlist&q=` returns the lists.
- `POST /watchlist/{movie_id}/watched` takes `{liked: bool}`, and `DELETE /watchlist/{movie_id}` removes the film.
- `GET /health` reports status.
- Catalog and features load read-only from the curated and feature artifacts.
- **Done when:** TestClient tests cover every endpoint, a duplicate `event_id` is ignored, undo restores the previous state, and a resolved film never comes back in `/deck`.

**M4.3 One-page swipe UI**
- Lives in `apps/api/static/`. Plain HTML, CSS and JavaScript, using pointer events for swipes, arrow keys, and visible buttons for all actions, including undo and "less like this".
- Card content as in §2.2. Prefetch the next 10 cards and their posters.
- Optimistic UI with a retry queue in `localStorage`, plus a visible "unsynced" indicator.
- Lists screen and Settings / About screen with the TMDB attribution.
- Accessibility: labelled buttons, reduce-motion support, keyboard use.
- **Done when:** a Playwright smoke test swipes 5 cards with keys, reloads, confirms the state persists, and confirms undo works. It passes at phone width (390px) and desktop width.

**M4.4 Dogfooding**
- You swipe at least 500 cards over a week or more.
- **Done when:** `docs/reports/dogfood_1.md` covers the undo rate, suspected left-on-unseen mistakes, confusing moments and gesture tweaks. The owner confirms or adjusts D7.

**Phase 4 gate:** 500+ of your own events are stored, state is rebuilt correctly from events, and the owner is happy with the gestures.

---

### Phase 5: Deck policy (personal MVP)

**Goal:** a personalized deck that rebuilds history and recommends, scored in the harness and used by you daily.

Evaluation protocol: weights are tuned on a seeded half of the MovieLens users and reported on the other half, 10 rounds in session mode, with long-tail metrics and mainstream / middle / niche user cohorts. Everything tuned on MovieLens is marked as such (research licence).

**M5.1 Multi-interest user profile**
- Positive interests: cluster the user's liked-film vectors into `k = min(profile.max_k, n_likes // profile.likes_per_interest)` centroids.
- Negative anchors: vectors of disliked films (a narrow radius) and `not_for_me` films (a wider radius, lower weight).
- Skips are ignored. Seen films with no preference label add to the history profile only.
- Recompute on each event batch in milliseconds. No retraining per swipe.
- **Done when:** a test shows that liking sci-fi plus romcoms produces two interests, not one average. The profile is versioned.

**M5.2 History source ("have you seen it")**
- A scoring rule, not a trained model (owner decision, 2026-12-02: on MovieLens, popularity alone finds the most seen films, so a model has little to add before there is personal data): `s = w_pop · pop_pct + w_sim · max cos(seen, film) + w_coll · same_collection_as_seen + w_people · shares_director_or_top3_cast_with_seen + w_era · decade_affinity − w_neg · max cos(disliked or not_for_me, film)`, weights in `params.yaml` (`deck.history`), tuned on the MovieLens tune half. Disliked films don't feed the boosts, and `w_neg` is set by hand (E004), so a user who dislikes horror is not offered more horror.
- With every boost at 0 it returns exactly the popularity order. Cold start is the popularity order. At most 2 films per collection per batch.
- A trained P(seen) model can come in Phase 8 from your own swipes (M8.2).
- **Done when:** history source alone, session mode, report half: history yield ≥ popularity's and coverage ≥ 3× popularity's (`docs/experiments/E004_history.md`).

**M5.3 Discovery source**
- `score = max_k cos(p_k, z_i) − α · max_j cos(n_j, z_i) + w_pop · pop_pct_i`, with `w_pop` small (D3) and everything in `params.yaml`.
- Hard filters: seen, on the watchlist, and inside a `not_for_me` radius, where the inside counts as a strong penalty, not a ban. `not_for_me` is a weaker, wider negative than dislike.
- **M5.3b niche-aware popularity weight (prototype):** each user gets a niche score from the popularity of what they've seen, shrunk to a prior while they have few labels; `w_pop(user) = w_pop_base · (1 − β · u)`. Adopted only if it keeps every Phase 5 bar and lifts long-tail recall for niche users without hurting mainstream users; otherwise it stays off (`deck.niche.enabled: false`) as a Phase 8 todo next to M8.1.
- **Done when:** discovery alone, ranking mode, report half: recall@20 and hit rate@20 ≥ the kNN TF-IDF policy's, coverage ≥ 5% (`docs/experiments/E005_discovery.md`). `w_pop` is chosen from a small grid as the best recall that keeps coverage ≥ 5%.

**M5.4 Deck mixer**
- Mixes history, discovery and exploration with the adaptive ratio from §2.4, driven by seen-yield over the last 50 cards.
- Applies MMR diversity within a batch, a franchise cap (at most 2 per collection per batch), and the skip resurfacing rules from §2.1.
- Logs `source`, `score` and `policy_version` on every impression.
- **Done when:** the harness compares fixed and adaptive ratios and picks the default, and an integration test shows no resolved film is repeated and the caps hold. On the report half the full deck reaches history yield ≥ 90% of popularity's, watchlist yield > kNN TF-IDF's and coverage ≥ 5% (`docs/experiments/E006_mixer.md`).

**M5.5 Meh and Superstar ratings** (D27, amends D11)
- **Goal:** two richer ratings from the owner's design. **Meh** ("Seen · Meh") is a neutral watched rating: seen, preference `meh`, mapped to `seen_neutral` in the recommender. **Superstar** (☆ at the card's top right) is a tap that counts as a like plus a star flag.
- **Build:** events and state, with Alembic migration 0002 (non-destructive) adding `user_item_state.superstar`. The taste profile (p2) weighs a superstar `deck.profile.w_superstar` (2.0) likes and a Meh film joins the positives at `deck.profile.w_meh` (0.1). The history source counts both as seen films only. Skip moves to the bottom right, and the four swipes are unchanged. The watchlist "watched it?" prompt offers Loved it / Liked it / Meh / Didn't like. Lists get a Meh tab, a ★ badge, and a "★ only" filter in Liked. Keys: M = Meh, F = Superstar. Onboarding gets both buttons.
- **Evaluation:** E007 on the tune half, with MovieLens 5 stars standing in for Superstar and 3 to 3.5 stars for Meh. Grid `w_superstar` {1, 1.5, 2, 3} × `w_meh` {0, 0.1, 0.25}; the owner prior (2.0, 0.1) stays unless a config beats it beyond noise (`docs/experiments/E007_ratings.md`).
- **Done when:** events, migration and state are tested; the UI controls (star, Meh pill, Skip bottom right, Meh list, ★ filter) are covered by the UI smoke test; E007 runs on the tune half with the prior kept unless beaten beyond noise; the Phase 5 bars still pass on the report half; D27 is recorded.

**Personal MVP definition of done:** you use the app daily, the deck adapts within a session, history yield and discovery metrics beat the Phase 2 baselines, and every step is reproducible from `dvc repro` plus a database.

---

### Phase 6: Refresh automation

**Goal:** the catalog and artifacts stay current without manual runs. A cron job or a scheduled GitHub Action is enough. Consider Prefect only if several dependent jobs become painful.

**M6.1 Change sync**
- Use `/movie/changes` since the last sync (up to 14 days per query) to refetch changed films. Use discover with a primary release date window to find new releases. Run the new films through the M1.3 eligibility filters.
- Films that disappear from TMDB are tombstoned (`active = false`), never deleted, so user history stays intact.
- **Done when:** a test shows a second sync is a no-op, and a tombstoned film leaves the deck but stays in the user's lists.

**M6.2 Weekly scheduled job**
- Runs sync → `dvc repro` (features, index, models) → `dvc push`. The app picks up the new artifact version on restart or reload.
- Runs as a scheduled GitHub Action with repository secrets, or as cron on the Phase 7 server.
- **Done when:** one scheduled run succeeds end to end, and the artifact version is visible in `/health`.

---

### Phase 7: Deploy and friends beta (beta MVP)

**Goal:** a small, private, invite-only deployment for 5 to 20 people that is secure and respects GDPR. The owner is in the EU, so GDPR applies.

**M7.1 Auth and user isolation**
- Invite-only accounts. Use the simplest secure option: invite code plus a password hashed with argon2, or a hosted sign-in. Pick one at the start of this milestone. Sessions use secure, HTTP-only cookies.
- **Done when:** tests prove user A can never read or write user B's events, lists or profile.

**M7.2 Postgres and Docker**
- This is the **first appearance of Docker**. Use a Dockerfile based on the official pixi image, and `docker-compose.yml` with `api`, `postgres` and `caddy` (automatic HTTPS). Configuration comes from the environment.
- Daily `pg_dump` to the private bucket, kept for 30 days.
- **Done when:** `docker compose up` runs the full app locally, and a restore from backup into an empty database works (tested).

**M7.3 Deployment**
- A single small VM in an EU region. Secrets in environment files on the server, never in the image.
- **Done when:** the app is reachable over HTTPS, `/health` is green, and the deploy steps are in `docs/DEPLOY.md`. *Owner approval is needed before the first deploy.*

**M7.4 Privacy and attribution**
- A privacy note covering what is stored, why, retention, and who to contact.
- `GET /me/export` returns JSON of all of the user's data. `DELETE /me` cascades to events, state and profile.
- No third-party analytics. TMDB logo plus the notice "This product uses the TMDB API but is not endorsed or certified by TMDB."
- **Done when:** tests cover export completeness and deletion cascade, and the notice is visible.

**M7.5 Observability lite**
- Structured JSON logs, request latency logged, and an admin-only stats page built from SQL views. It shows:
  - History yield per 100 cards.
  - Like rate per source.
  - Watchlist → watched conversion.
  - Undo rate.
  - Empty-deck count.
  - p95 latency for `/deck`.
  - Error rate.
- No Prometheus or Grafana.
- **Done when:** the stats page shows real beta numbers.

**M7.6 Friends beta**
- 5 to 20 invited users for 2 to 4 weeks, with a short feedback form.
- **North star:** films discovered in the app, added to the watchlist, and later marked "watched 👍".
- **Guardrails:** repeated irrelevant cards, undo rate, and complaints. Never optimize raw swipe count.
- **Done when:** `docs/reports/beta_1.md` holds the metrics, the feedback, and a prioritized fix list.

**Beta MVP definition of done:** invited users can sign in, swipe, keep private lists, export and delete their data, and get a deck that adapts to them. The TMDB terms for non-commercial use are respected.

---

### Phase 8: Learn from feedback

**Goal:** use real swipes to improve. Each milestone ships **only if** it beats the current policy on held-out data from your own users (time split) without worsening the guardrails. The data thresholds are starting hypotheses.

- **M8.1 Exploration via bandit.** Thompson sampling over the source mix per user, replacing the fixed 10%. Log selection probabilities.
  - Todo from M5.3b: retest the niche-aware popularity weight (`deck.niche`, built but off) on personal data. On MovieLens it kept every bar but its tail-recall gain was within noise (E005).
- **M8.2 Retrain on your own data.** Train a P(seen) model and retrain the discovery weights on app events, and drop the MovieLens pre-training if your own data is enough.
- **M8.3 Item-item co-occurrence.** Collaborative filtering from likes and watchlists, once there are about 50 active users and 5k labelled events. Blend it with content scores.
- **M8.4 Implicit ALS / BPR experiments.** Use them only with enough data. Seen ≠ liked and skip ≠ negative, so the signal mapping follows §2.1.
- **M8.5 Learned reranker.** LightGBM on logged impressions, once there are about 20k labelled impressions.
- **M8.6 Honest explanations.** A one-line reason naming the liked film that contributed most to the card's score, shown only when the contribution is above a threshold. **Done when:** a unit test confirms the named film really is the top contributor. (Moved from Phase 5, 2026-12-02.)

---

### Phase 9: Commercial readiness and scale (owner decision required)

- **M9.1** Get a TMDB commercial agreement covering caching, storage, artwork, and features and embeddings derived from TMDB data.
- **M9.2** Remove MovieLens from anything shipped. Its licence is non-commercial research only, so retrain any model pre-trained on it with your own data, or get permission from GroupLens.
- **M9.3** Legal and GDPR review, terms of service, and a data processing record.
- **M9.4** Optional streaming-provider filters from TMDB watch providers, which need JustWatch attribution and their own terms.
- **M9.5** Payments.
- **M9.6** Scale, **only on measured need**: a larger catalog, `pgvector` or FAISS once brute force gets slow, load tests (k6) on `/deck`, horizontal scaling. Kubernetes only if one VM plus Compose truly can't cope.

---

## 6. Tool decisions

| Tool | Verdict | When and why |
|---|---|---|
| pixi | ✅ Keep | Already gives reproducible environments through `pixi.lock`. Docker isn't needed for that |
| DVC | ✅ Core | Pipeline stages from Phase 0. `dvc exp` for params and metrics. Private remote from M0.6 |
| Pandera | ✅ Keep | Already in place. Great Expectations isn't needed |
| DuckDB | ✅ Analytics only | Ad-hoc queries and reports. **Not** the app database (single writer) |
| SQLite → Postgres | ✅ Phase 4 → 7 | App events and state, through SQLAlchemy and Alembic |
| FastAPI | ✅ Phase 4 | API plus serving the one-page UI |
| Plain HTML/JS | ✅ Phase 4 | Minimal UI, no build step. A PWA in Phase 7 |
| S3-compatible bucket | ✅ Phase 0 | For **access** (CI, other machines, backups), not size: about 1 GB raw at 20k films. Private only |
| GitHub Actions | ✅ Phase 0 | CI, plus the weekly refresh in Phase 6 |
| Docker / Compose | ⏳ Phase 7 | When deploying |
| W&B | ⚪ Optional | Phase 3 dashboards, if you want them for learning. `dvc exp` covers the basics |
| sentence-transformers | ⚪ M3.3 | Only if it beats TF-IDF in the harness |
| FAISS / Annoy | ⏳ Phase 9 | Brute force is fast enough below about 100k films |
| Redis | 🚫 Cut | A user profile is a database row of a few KB |
| Prefect / Airflow | 🚫 Cut for now | Cron or a scheduled action is enough |
| Prometheus / Grafana | 🚫 Cut | Logs plus a SQL stats page (M7.5) |
| Kubernetes, Feast, Kafka | 🚫 Cut | Not justified at this scale |
| EC2 t3.large | 🚫 Replace | A small EU VM is enough for the beta |

---

## 7. Minimal architecture

```
TMDB API ──(weekly sync, M6)──► raw JSON (DVC) ─► curated Parquet (DVC) ─► features / models (DVC)
                                                                              │ loaded read-only
Phone / browser ◄──HTTPS──► Caddy ─► FastAPI (deck, events, lists, export) ◄──┘
                                         │
                                         ▼
                                    Postgres (users, impressions, events, state, profiles)
                                         │ daily pg_dump
                                         ▼
                                    private bucket (also the DVC remote)
```

---

## 8. Testing strategy

- **Unit:** client (mocked HTTP), normalizers, state derivation, profile building, scoring, mixer rules, metrics.
- **Data:** Pandera schemas and referential checks on every curated table, run inside DVC stages.
- **Golden:** a tiny frozen fixture catalog. Feature vectors and top-K neighbours must not change without an intended params or code change.
- **API:** TestClient, covering idempotency, undo, user isolation (Phase 7), export and delete.
- **UI smoke:** Playwright, covering swipe, reload, persistence and undo, at phone and desktop widths.
- **Evaluation:** every policy change runs the harness, and its experiment record is committed.
- **Load:** k6 on `/deck` before the beta, targeting p95 < 300 ms for 20 cards on the beta VM.

---

## 9. Metrics and experiment records

### 9.1 Offline (harness)
History yield per 100 cards, taste-label yield, Recall@K and NDCG@K on future films, coverage, intra-list diversity, mean popularity percentile. All are reported per user with confidence intervals.

### 9.2 Online (app)
- North star: watched 👍 films that the app surfaced.
- Supporting: history yield, like rate per source, watchlist → watched conversion, return rate after 7 and 30 days.
- Guardrails: undo rate, less-like-this rate, empty decks, latency.

### 9.3 Experiment record template (`docs/experiments/E###_name.md`)
```
Experiment ID / date:
Hypothesis:
Data: catalog_version, MovieLens variant, git commit, params hash
Policy / model config:
Split and seed:
Baselines compared:
Results (+ confidence intervals), per-cohort notes:
Failure examples:
Decision: adopt / revise / reject
Next step:
```

---

## 10. Open questions for the owner

| # | Question | Default used until answered |
|---|---|---|
| Q1 | Left = "seen, didn't like". People used to Tinder may swipe left on films they never saw. Keep it as is, with labels, undo and "less like this" to catch it? | Keep D7 as is, and review in M4.4 |
| Q2 | Should "less like this" be a visible button on every card, or appear only after a long press? | Visible small button |
| Q3 | Popularity strongly predicts *having seen* a film, but only weakly predicts *liking* it. Allow a higher popularity weight inside the history source's scoring rule, while keeping it low for discovery? | Allowed in the history source only, tuned in the harness. Discovery stays low |
| Q4 | Catalog target size and eligibility: languages, earliest year, minimum runtime? | 15k films, all languages (stratified), from 1920, at least 40 minutes |
| Q5 | Do you have a Letterboxd or IMDb export for personal ground truth (M2.4)? | Skip M2.4 if not |
| Q6 | Which private bucket for the DVC remote and backups (R2, B2 or S3)? | Cloudflare R2 (free tier) |
| Q7 | Auth for the beta: invite code plus password, or a hosted sign-in? | Invite code plus password |

---

## 11. Milestone tracker

| Milestone | Status | PR |
|---|---|---|
| M0.1 Docs and conventions | ☑ | [#1](https://github.com/imendezval/NextWatch/pull/1) |
| M0.2 Secure TMDB client | ☑ | [#1](https://github.com/imendezval/NextWatch/pull/1) |
| M0.3 Idempotent, resumable ingest | ☑ | [#1](https://github.com/imendezval/NextWatch/pull/1) |
| M0.4 Curate deduplication fix | ☑ | [#1](https://github.com/imendezval/NextWatch/pull/1) |
| M0.5 Tests, CI, pre-commit | ☑ | [#1](https://github.com/imendezval/NextWatch/pull/1) |
| M0.6 DVC pipeline and private remote | ◐ partial: stages + params done; private remote pending (owner) | [#1](https://github.com/imendezval/NextWatch/pull/1) |
| M1.1 Candidate IDs from export | ☑ | [#1](https://github.com/imendezval/NextWatch/pull/1) |
| M1.2 Detail fetch at scale | ☑ | [#1](https://github.com/imendezval/NextWatch/pull/1) |
| M1.3 Eligibility and stratification | ☑ | [#1](https://github.com/imendezval/NextWatch/pull/1) |
| M1.4 Full normalization | ☑ | [#1](https://github.com/imendezval/NextWatch/pull/1) |
| M1.5 Licence-readiness | ☑ | [#1](https://github.com/imendezval/NextWatch/pull/1) |
| M1.6 Catalog v1.1 (popular-film guarantee) | ☑ | [#2](https://github.com/imendezval/NextWatch/pull/2) |
| M2.1 MovieLens loader | ◐ code + DVC stage ready; real run pending MovieLens upload | |
| M2.2 Policy interface and simulator | ☑ | |
| M2.3 Metrics and baselines | ◐ code done; E000 numbers pending M2.R | |
| M2.4 Personal ground truth | ☐ skipped (no export yet, Q5) | |
| M3.1 Feature blocks | ☑ | |
| M3.2 kNN baseline | ◐ policy + similar-films check done; harness pending M2.R | |
| M3.3 Sentence embeddings test | ◐ embeddings + side-by-side done; winner pending M2.R (TF-IDF default) | |
| M3.4 Clustering experiments | ☑ (no clear structure) | |
| M3.5 Clustering utility test | ◐ code + item-only check done; verdict pending M2.R | |
| M4.1 Database schema and migrations | ☑ | [#4](https://github.com/imendezval/NextWatch/pull/4) |
| M4.2 API | ☑ | [#4](https://github.com/imendezval/NextWatch/pull/4) |
| M4.3 One-page swipe UI | ☑ | [#4](https://github.com/imendezval/NextWatch/pull/4) |
| M4.4 Dogfooding | ☐ | |
| M5.1 Multi-interest profile | ☑ | [#8](https://github.com/imendezval/NextWatch/pull/8) |
| M5.2 History source (scoring rule) | ☑ (E004) | [#8](https://github.com/imendezval/NextWatch/pull/8) |
| M5.3 Discovery source | ☑ (E005; niche variant M5.3b not adopted, Phase 8 todo) | [#8](https://github.com/imendezval/NextWatch/pull/8) |
| M5.4 Deck mixer | ☑ (E006; adaptive kept) | [#8](https://github.com/imendezval/NextWatch/pull/8) |
| M5.5 Meh and Superstar ratings | ☑ (E007; prior kept) | [#9](https://github.com/imendezval/NextWatch/pull/9) |
| M6.1 Change sync | ☐ | |
| M6.2 Weekly scheduled job | ☐ | |
| M7.1 Auth and isolation | ☐ | |
| M7.2 Postgres and Docker | ☐ | |
| M7.3 Deployment | ☐ | |
| M7.4 Privacy and attribution | ☐ | |
| M7.5 Observability lite | ☐ | |
| M7.6 Friends beta | ☐ | |
| M8.1–M8.6 Learn from feedback, explanations | ☐ | |
| M9.1–M9.6 Commercial and scale | ☐ | |

---

## 12. Changes from the pasted roadmap

**Added:** the gesture contract and event log (§2, M4.1); history reconstruction as its own source (M5.2); the evaluation harness with MovieLens and personal ground truth (Phase 2); a minimal app phase (Phase 4); multi-interest profiles (M5.1); licence-readiness (M1.5, M9.1–M9.2); privacy and GDPR (M7.4); concrete bug fixes for the current `dev` (M0.2–M0.4, M0.6); milestones with checks you can verify; build conventions for Claude Code (§0).

**Changed:** TV removed. The catalog is chosen from the daily ID export with stratification instead of popularity-sorted discover. Popularity and votes moved to a separate low-weight block. Remakes are no longer deduplicated. TMDB's `0` budget and revenue become null. One deck replaces separate modes. Docker moved to deploy time. A private bucket comes early, for access rather than size. Week numbers replaced by gates. Prefect replaced by cron or a scheduled action. Observability replaced by logs plus a stats page.

**Removed for now:** Redis, FAISS/Annoy, Prometheus/Grafana, Airflow, Kubernetes, Feast, Kafka, an EC2 t3.large, and "rebuild if drift > threshold".

**Kept:** raw JSON plus Parquet plus DuckDB plus Pandera, DVC pipelines with `params.yaml`, TF-IDF → embeddings and K-means/HDBSCAN as baselines, the "don't add it until it hurts" rule, golden tests, and bandits, collaborative filtering and a reranker as later steps.
