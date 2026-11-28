# NextWatch

## What it is

NextWatch is a minimalist, swipe-based movie recommender. It covers movies only.

Four gestures:

- **Right**: seen it and liked it.
- **Left**: seen it and didn't like it.
- **Up**: add to watchlist.
- **Down**: skip.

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
