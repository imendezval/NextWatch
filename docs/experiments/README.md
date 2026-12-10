# Experiment records

Each `E00x_*.md` file is one experiment record, written to the template in `docs/ROADMAP.md` §9.3 (hypothesis, data, policy config, split and seed, baselines, results with confidence intervals, failure examples, decision, next step).

| record | question | policies in its table |
|---|---|---|
| `E000_baselines.md` | How is every policy scored (the harness), and where do the baselines stand? | all six |
| `E001_knn.md` | Does content kNN beat random, popularity and genre? | random, popularity, genre, knn-tfidf |
| `E002_clustering.md` | Does capping cards per cluster help, and is there cluster structure? | knn-tfidf, knn-diverse |
| `E003_text.md` | Do sentence embeddings beat TF-IDF for the text block? | knn-tfidf, knn-embeddings |
| `E004_history.md` | Does the history scoring rule surface more seen films than popularity, with at least 3x the coverage? | popularity, knn-tfidf, history |
| `E005_discovery.md` | Does multi-interest discovery match kNN TF-IDF on recall and hit rate with coverage of at least 5%, and does the niche-aware weight help niche users? | popularity, knn-tfidf, history, discovery-lowpop, discovery, discovery-niche |
| `E006_mixer.md` | Is the fixed or the adaptive mix better, and does the full deck meet the M5.4 bar (history yield >= 0.9 x popularity's, watchlist yield above knn-tfidf's, coverage >= 5%)? | popularity, knn-tfidf, history, discovery, explore, deck-fixed, deck-v1 |
| `E007_ratings.md` | Do other Superstar and Meh profile weights beat the owner priors (w_superstar 2.0, w_meh 0.1) beyond noise? | discovery (tuning only) |

The tables in these records sit between `<!-- METRICS:E00x -->` and `<!-- /METRICS:E00x -->` markers. They say `pending M2.R` until the real run below replaces them. Do not edit the numbers by hand: they are written by `apps/eval/evaluate.py`, and text outside the markers is left alone.

## Getting real numbers (M2.R)

MovieLens is licensed for research use only. Its files are never committed (`data/external/` is git-ignored), and every output derived from it says "derived from MovieLens (research use only)".

1. Download `ml-latest-small.zip` from <https://grouplens.org/datasets/movielens/> (research use only, never commit it).
2. Put it at `data/external/movielens/ml-latest-small.zip`. In a cloud session, upload it to the project folder `data/movielens/` first, then:

   ```
   mkdir -p data/external/movielens
   cp /mnt/project-files/data/movielens/ml-latest-small.zip data/external/movielens/
   ```

3. Make sure `data/curated/` and `data/features/` exist (catalog, movies, genres, `item_vectors.npz`, `manifest.json`, `text_embeddings.npz`, `clusters.parquet`). On a fresh checkout, restore them from the project folder or rebuild them with DVC.
4. Run:

   ```
   pixi run eval-real
   ```

   This is `dvc repro --single-item movielens && dvc repro --single-item evaluate`. `--single-item` runs only those two stages and does not rebuild upstream data.
5. It writes:
   - `data/eval/interactions.parquet`: MovieLens ratings mapped to catalog TMDB ids (not committed).
   - `data/eval/movielens_coverage.json` and `docs/reports/movielens_coverage.md`: how much of MovieLens the catalog covers.
   - `data/eval/metrics.json`: per-policy session and ranking metrics with confidence intervals, plus `meta` (variant, catalog and feature versions, params hash, git commit, sample size, drop counts, all `eval.*` parameters, run time).
   - The METRICS blocks of E000, E001, E002 and E003, edited in place. Review the diff, then add per-cohort notes and the decision to each record by hand.

If the zip is missing, the `movielens` stage stops with "MovieLens zip not found" (DVC may name the missing dependency first).

To use another variant such as `ml-32m`, set `eval.movielens_zip` and `eval.variant` in `params.yaml`. `eval.n_users` (default 2,000) caps how many users are evaluated, so the evaluation time stays the same; reading the 32M-row ratings file is slower and is not measured here.

All knobs are in the `eval` section of `params.yaml`: `n_users`, `seed`, `cutoff_quantile`, `min_ratings`, `like_threshold`, `dislike_threshold`, `batch_size`, `n_rounds`, `k`, `n_boot`, `policies`.

## Run time

Measured on the real 20,000-film catalog with a synthetic MovieLens-format file (timing only; those numbers are not results): about 0.13 s per user for all six policies in both modes, so 2,000 users take about 4.5 minutes. `ml-latest-small` has fewer than 700 users, so the whole run takes a couple of minutes. The harness is single-process.

## Test

`tests/test_evaluate.py` runs the whole path (`apps.eval.movielens` then `apps.eval.evaluate`) on a synthetic MovieLens-format zip over the M3.1 fixture catalog, with the four records copied into a temp folder. The real run only swaps the input zip.
