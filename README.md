# NextWatch

## What it is

NextWatch is a minimalist, swipe-based movie recommender. It covers movies only.

Four gestures:

- **Right**: seen it and liked it.
- **Left**: seen it and didn't like it.
- **Up**: haven't seen it, want to see it (adds it to the watchlist).
- **Down**: haven't seen it, not for me.

Plus buttons: **Meh** (seen it, so-so), **Superstar** (☆ on the card: a like plus a star), **Skip** (bottom right; not sure, the film may come back later) and **Undo**.

**Status:** Phase 0 (data foundation). See [docs/ROADMAP.md](docs/ROADMAP.md) for the build plan and [docs/DECISIONS.md](docs/DECISIONS.md) for the decision log.

## Setup

1. Install [pixi](https://pixi.sh).
2. Install the environment:

   ```bash
   pixi install
   ```

3. Create your local config:

   ```bash
   cp .env.example .env
   ```

4. Set `TMDB_READ_ACCESS_TOKEN` in `.env` to your TMDB "API Read Access Token". You can find it at https://www.themoviedb.org/settings/api.

If `TMDB_READ_ACCESS_TOKEN` is empty, the client sends no auth header. This only works behind a proxy that injects the header.

## Try it

The Phase 4 swipe app runs locally for one person. Data stays in a local SQLite file (`data/app/nextwatch.db`, gitignored).

1. Restore the curated catalog. It is not in git, so copy the curated Parquet files into `data/curated/` from the project data snapshot, or run `dvc pull` once the DVC remote is set up:

   ```bash
   mkdir -p data/curated && cp /path/to/snapshot/data/curated/*.parquet data/curated/
   ```

2. Run `pixi install`, then `pixi run app`, and open http://127.0.0.1:8000 . The app creates and migrates the database on startup.
   To open it on your phone, run `pixi run app-phone` instead. It binds only to your laptop's Tailscale IP and refuses to start if Tailscale is not running, so the app is never exposed on your local network or the internet.
3. Settings come from environment variables. Defaults are in `apps/api/settings.py`: `NEXTWATCH_DB_URL`, `NEXTWATCH_CURATED_DIR`, `NEXTWATCH_SKIP_RESURFACE_DAYS` (30), `NEXTWATCH_SKIP_MAX_RESURFACES` (2), `NEXTWATCH_DECK_POLICY`, `NEXTWATCH_FEATURES_PATH` and `NEXTWATCH_PARAMS_PATH` (see Deck policy below).
4. Gestures:

   | Gesture | Action |
   |---|---|
   | → | Liked, seen it |
   | ← | Didn't like, seen it |
   | ↑ or heart | Want to see, haven't seen it |
   | ↓ | Not for me, haven't seen it |
   | Meh button or `M` | Seen it, so-so (a mild pull toward similar films) |
   | ☆ on the card or `F` | Superstar: liked it and starred it |
   | Skip button (bottom right) or `S` | Not sure; may come back after 30 days, at most twice |
   | Undo or Backspace | Undo the last swipe |

5. Tests: `pixi run test` (unit and API) and `pixi run test-ui` (Playwright smoke test). On your own machine, run `pixi run playwright install chromium` once first, or set `PLAYWRIGHT_CHROMIUM_EXECUTABLE` to a Chromium binary.

This product uses the TMDB API but is not endorsed or certified by TMDB.

### Deck policy

The app serves `deck-v1`: a mix of history, discovery and exploration cards (see `docs/experiments/E006_mixer.md`). It needs `data/features/item_vectors.npz` and `data/features/manifest.json`, restored from the project data folder the same way as `data/curated/`. Their `movie_ids` must match the curated catalog, and the tunables are read from `params.yaml` (`features.weights` and the `deck:` block). Override the locations with `NEXTWATCH_FEATURES_PATH` and `NEXTWATCH_PARAMS_PATH`.

If those files are missing or do not match the catalog, the app logs a warning and serves the Phase 4 random deck instead. To choose it on purpose, run `NEXTWATCH_DECK_POLICY=random-v0 pixi run app`. `GET /health` reports the active policy as `deck_policy`.

`pixi run app` binds to 127.0.0.1 only, never 0.0.0.0.

## Main tasks

| Command | What it does |
|---|---|
| `pixi run ingest-small` | Fetch one discover page plus details into `data/raw` |
| `pixi run ingest` | Full ingest into `data/raw` |
| `pixi run build-curated` | Convert raw JSON to Parquet in `data/curated`, validated with Pandera |
| `pixi run validate-curated` | Validate the curated tables |
| `pixi run check-duckdb-sanity` | Run DuckDB sanity checks on the curated data |
| `pixi run lint` | Run ruff |
| `pixi run typecheck` | Run mypy |
| `pixi run test` | Run pytest |
| `pixi run dvc repro` | Run the DVC pipeline |

## Repo layout

```
NextWatch/
├─ apps/
│  └─ ingest/     # TMDB client, raw writer, normalize, curate
├─ scripts/       # command-line helpers, such as DuckDB sanity checks
├─ tests/         # unit tests and synthetic fixtures (tests/fixtures/)
├─ docs/          # roadmap, decision log, experiments and reports
└─ data/          # DVC-managed (raw, interim, curated); never in git
```

## Data

Data lives in DVC and never in git. `dvc.yaml` defines the pipeline stages (`ingest`, `curate`) and `params.yaml` holds their tunables; run `pixi run dvc repro` to rebuild.

The current DVC remote is local. A private S3-compatible bucket is planned (see roadmap milestone M0.6). Credentials stay in `.dvc/config.local` or environment variables.

## TMDB data, licence and provenance

- TMDB data is used under TMDB's API terms for a non-commercial project.
- Raw and curated TMDB data live only in private storage (local disk or the private DVC remote). They are never committed to git or redistributed; the CI data guard enforces the git side.
- Every curated table carries `source`, `fetched_at` and `endpoint` provenance columns.
- Embeddings, features and models built later are derived from TMDB data and must be tracked as such (record the source tables and `catalog_version`) for the commercial licence review planned before any paid launch.
- Attribution is given in the next section.

## TMDB attribution

This product uses the TMDB API but is not endorsed or certified by TMDB.

[https://www.themoviedb.org](https://www.themoviedb.org)
