# CLAUDE.md

NextWatch is a movie-only swipe recommender. The full build plan is in `docs/ROADMAP.md`, and decisions are in `docs/DECISIONS.md`.

## Git and PRs
- Branch from `dev`.
- One milestone per PR, titled `M<phase>.<n>: <name>`, for example `M0.2: Secure TMDB client`.
- Before opening a PR, run `pixi run lint`, `pixi run typecheck` and `pixi run test`. CI must be green.
- A milestone is done only when every "Done when" check in the roadmap passes. Tick it in §11 and link the PR.

## Data
- Every data step is a `dvc.yaml` stage with declared deps, outs, params and metrics where relevant.
- Tunables go in `params.yaml`. Don't hard-code them.
- Never commit `data/`, `.env`, TMDB dumps, MovieLens files or any user data.
- User data never goes into DVC or git. It lives only in the app database and its private backups.
- Test fixtures are synthetic or hand-trimmed, under `tests/fixtures/<milestone>/`.

## Decisions
- When a decision in `docs/DECISIONS.md` changes, update that file in the same PR.

## Ask the owner before you
- Change gesture semantics.
- Add a paid service.
- Deploy anything publicly.
- Delete data.
- Run a full catalog ingest for the first time.

## Stack
- pixi with Python 3.11, ruff, mypy, pytest, pandas, Pandera, DuckDB, DVC.
- Add a dependency only when a milestone needs it.
