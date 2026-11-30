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
Status: CONFIRMED (undated in roadmap)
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

## PROPOSED

Open questions from `docs/ROADMAP.md` §10. Each stays PROPOSED until the owner answers. The default applies until then.

- **Q1** Left = "seen, didn't like". People used to Tinder may swipe left on films they never saw. Keep it as is, with labels, undo and "less like this" to catch it? Default until answered: Keep D7 as is, and review in M4.4.
- **Q2** Should "less like this" be a visible button on every card, or appear only after a long press? Default until answered: Visible small button.
- **Q3** Popularity strongly predicts having seen a film, but only weakly predicts liking it. Allow a higher popularity weight inside the history P(seen) model, while keeping it low for discovery? Default until answered: Allowed in P(seen) only, tuned in the harness. Discovery stays low.
- **Q4** Catalog target size and eligibility: languages, earliest year, minimum runtime? Default until answered: 15k films, all languages (stratified), from 1920, at least 40 minutes.
- **Q5** Do you have a Letterboxd or IMDb export for personal ground truth (M2.4)? Default until answered: Skip M2.4 if not.
- **Q6** Which private bucket for the DVC remote and backups (R2, B2 or S3)? Default until answered: Cloudflare R2 (free tier).
- **Q7** Auth for the beta: invite code plus password, or a hosted sign-in? Default until answered: Invite code plus password.
