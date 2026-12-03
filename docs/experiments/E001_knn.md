# E001: Positive-centroid kNN on content vectors

**Experiment ID / date:** E001 / 2026-11-29 (M3.2). Harness numbers pending M2.R; the similar-films check below is complete.

## Hypothesis

A positive-centroid kNN policy over the f1 content vectors (cosine to the weighted mean of liked and watchlisted films) beats the random, popularity and genre baselines on discovery metrics (history_yield, label_yield, watchlist_yield, recall@20, ndcg@20) without collapsing diversity (ild) or coverage. Cold start is deliberately identical to the popularity baseline, so any gap comes from the profile once positive feedback exists.

## Data

- Catalog: v1.1 (20,000 films).
- Features: `feature_version` f1, params hash `ed41329a24acf1a6a6b3531a00b0aff84f64c1a4fa1f89f1532ce986be8ceb98` (from `data/features/manifest.json`), 48,654 sparse columns.
- MovieLens variant: pending M2.R (MovieLens unavailable when this was written).
- Git commit: base `12d9edf` (M3.1: Content feature blocks) plus the uncommitted M3.2 work (`apps/recsys/knn.py`, `apps/eval/similar.py`).

## Policy / model config

- Policy `knn-tfidf` (`apps/recsys/knn.py`): profile = sum of w(action) * normalized item row over positive feedback, L2-normalized; score = one sparse mat-vec of the normalized item matrix with the profile, restricted to `state.candidates()`. Order: score desc, popularity desc, movie_id asc.
- `KnnWeights`: like = 1.0, watchlist = 0.5. Dislike, not_for_me, skip and seen_neutral are ignored (positive centroid only).
- Block weights (`params.yaml` `features.weights`): text 1.0, genre 0.6, people 0.8, era 0.3, runtime 0.1, origin 0.3, collection 0.4, pop 0.1. Each block is scaled by sqrt(weight), so the dot product is the weighted sum of block cosines.
- Cold start: with no positive feedback in the index the policy delegates to `PopularityPolicy` and reports `source = "knn-tfidf:cold"`. The order is the popularity baseline's, so cold-start comparisons are fair and explicit.
- Cost: brute-force, no index. One `next_cards` call with 50 likes on the real 20k catalog takes about 6 ms (median; max 8.6 ms over 20 calls).

## Split and seed

Per-user time split from the simulator (`apps/eval/simulator.py`): cutoff at `eval.cutoff_quantile` = 0.8 of each user's ratings. Ratings before the cutoff give like (>= 4.0), dislike (<= 2.5) or seen_neutral; ratings at or after it are watchlist (relevant for ranking). Items eligible at the cutoff only. Seeds: pending M2.R (the harness run fixes them; random is the only seed-dependent policy).

## Baselines compared

- `random`: seeded choice without replacement from the candidates.
- `popularity`: TMDB popularity descending.
- `genre`: genre-overlap profile with like/watchlist/dislike/not_for_me weights.
- All see the same candidates.

## Results (+ confidence intervals), per-cohort notes

<!-- METRICS:E001 -->
| policy | history_yield | label_yield | watchlist_yield | recall@20 | ndcg@20 | ild | pop_pct | coverage |
|---|---|---|---|---|---|---|---|---|
| random | 1.0 [0.8, 1.1] | 0.7 [0.6, 0.8] | 0.2 [0.2, 0.3] | 0.002 [0.001, 0.003] | 0.002 [0.001, 0.003] | 0.893 [0.893, 0.894] | 0.413 [0.410, 0.417] | 0.742 |
| popularity | 18.9 [17.5, 20.2] | 14.4 [13.4, 15.4] | 3.0 [2.8, 3.3] | 0.060 [0.053, 0.067] | 0.069 [0.062, 0.076] | 0.822 [0.821, 0.822] | 0.987 [0.987, 0.988] | 0.013 |
| genre | 8.5 [7.9, 9.2] | 6.4 [6.0, 6.9] | 1.4 [1.3, 1.5] | 0.015 [0.011, 0.019] | 0.021 [0.016, 0.025] | 0.743 [0.741, 0.746] | 0.749 [0.741, 0.758] | 0.272 |
| knn-tfidf | 14.4 [13.3, 15.5] | 10.6 [9.9, 11.4] | 2.6 [2.4, 2.8] | 0.040 [0.035, 0.046] | 0.050 [0.045, 0.056] | 0.707 [0.705, 0.710] | 0.856 [0.852, 0.861] | 0.150 |

n = 605 users, ml-latest-small, seed 42, derived from MovieLens (research use only). Ranking-mode ild/pop_pct and hit rate are in data/eval/metrics.json.
<!-- /METRICS:E001 -->

Confidence intervals and per-cohort notes (by history size, by decade): pending M2.R.

## Similar films check

Top 5 cosine neighbours (similarity in the cell) of 20 well-known titles, using the f1 TF-IDF vectors with the params.yaml block weights. Generated with `python -m apps.eval.similar --k 5` (no `--embeddings`). Title/year matching is on `movies.title` and the TMDB release year; where the year differs the row says so.

| Title | TF-IDF features |
|---|---|
| The Godfather (1972) | The Godfather Part II (1974) 0.74; The Godfather Part III (1990) 0.57; The Conversation (1974) 0.40; Papillon (1973) 0.40; The Cotton Club (1984) 0.39 |
| Toy Story (1995) | Toy Story 2 (1999) 0.65; Toy Story 3 (2010) 0.61; Toy Story 5 (2026) 0.56; Toy Story 4 (2019) 0.54; A Bug's Life (1998) 0.46 |
| Spirited Away (2001) | Princess Mononoke (1997) 0.48; Ponyo (2008) 0.47; Howl's Moving Castle (2004) 0.47; Porco Rosso (1992) 0.46; Castle in the Sky (1986) 0.45 |
| The Dark Knight (2008) | The Dark Knight Rises (2012) 0.70; Batman Begins (2005) 0.62; The Taking of Pelham 1 2 3 (2009) 0.38; Inception (2010) 0.38; RocknRolla (2008) 0.37 |
| Amélie (2001) | A Very Long Engagement (2004) 0.41; I Do (2006) 0.37; Frenchmen (2003) 0.36; The Spanish Apartment (2002) 0.36; 2 Days in Paris (2007) 0.36 |
| Pulp Fiction (1994) | Jackie Brown (1997) 0.49; Reservoir Dogs (1992) 0.48; Samurai Cop (1991) 0.41; Go (1999) 0.41; Four Rooms (1995) 0.41 |
| Parasite (2019) | Memories of Murder (2003) 0.41; Okja (2017) 0.40; Tunnel (2016) 0.40; Snowpiercer (2013) 0.40; Miracle in Cell No. 7 (2013) 0.39 |
| Titanic (1997) | Sense and Sensibility (1995) 0.43; What's Eating Gilbert Grape (1993) 0.41; Little Women (1994) 0.41; The Bridges of Madison County (1995) 0.41; Romeo + Juliet (1996) 0.41 |
| The Matrix (1999) | The Matrix Reloaded (2003) 0.73; The Matrix Revolutions (2003) 0.69; The Matrix Resurrections (2021) 0.54; Jupiter Ascending (2015) 0.39; Judge Dredd (1995) 0.38 |
| Seven Samurai (1954) | The Hidden Fortress (1958) 0.53; Ikiru (1952) 0.50; Rashomon (1950) 0.49; I Live in Fear (1955) 0.49; Throne of Blood (1957) 0.46 |
| Casablanca (1942) [TMDB year 1943] | Notorious (1946) 0.49; Now, Voyager (1942) 0.47; Mr. Skeffington (1944) 0.47; Waterloo Bridge (1940) 0.42; Letter from an Unknown Woman (1948) 0.41 |
| The Shining (1980) | Butcher, Baker, Nightmare Maker (1981) 0.35; Hellraiser (1987) 0.35; The Stepfather (1987) 0.34; Doctor Sleep (2019) 0.34; The Hand (1981) 0.34 |
| Before Sunrise (1995) | Before Sunset (2004) 0.60; Before Midnight (2013) 0.54; The Room (2003) 0.40; Mrs. Winterbourne (1996) 0.39; A Walk in the Clouds (1995) 0.39 |
| Mad Max: Fury Road (2015) | Furiosa: A Mad Max Saga (2024) 0.53; Mad Max Beyond Thunderdome (1985) 0.47; Mad Max (1979) 0.44; Alita: Battle Angel (2019) 0.43; John Carter (2012) 0.40 |
| The Notebook (2004) | The Room (2003) 0.46; A Walk to Remember (2002) 0.45; My Sister's Keeper (2009) 0.44; Brokeback Mountain (2005) 0.44; The Reader (2008) 0.44 |
| Superbad (2007) | Drillbit Taylor (2008) 0.47; Pineapple Express (2008) 0.46; 18 Year Old Virgin (2009) 0.45; Accepted (2006) 0.43; The 40 Year-Old Virgin (2005) 0.43 |
| City of God (2002) | City of Men (2007) 0.46; Last Stop 174 (2008) 0.42; My Name Ain't Johnny (2008) 0.40; Elite Squad (2007) 0.40; Lord of War (2005) 0.40 |
| Pan's Labyrinth (2006) | The Devil's Backbone (2001) 0.42; Innocent Voices (2005) 0.34; The Fall (2008) 0.33; The Virgin of Lust (2002) 0.32; Stop-Loss (2008) 0.32 |
| Get Out (2017) | Us (2019) 0.47; Nope (2022) 0.42; It Follows (2015) 0.40; Stonehearst Asylum (2014) 0.40; The Invitation (2016) 0.40 |
| Frozen (2013) | Frozen II (2019) 0.71; Wish (2023) 0.45; Tangled (2010) 0.43; Epic (2013) 0.42; Brave (2012) 0.40 |

### Notes

Good (neighbours a human would accept):
- Franchise and sequel pairs: Toy Story, The Dark Knight (Rises, Begins), The Matrix trilogy, Frozen (II), Before Sunrise (Sunset, Midnight), The Godfather (Part II, III), Get Out (Us, Nope), Mad Max: Fury Road (Furiosa, Beyond Thunderdome, Mad Max).
- Director, studio or style neighbours: Spirited Away returns Ghibli films (Princess Mononoke, Ponyo, Howl's Moving Castle); Seven Samurai returns Kurosawa (Hidden Fortress, Ikiru, Rashomon, Throne of Blood); Pulp Fiction returns Jackie Brown and Reservoir Dogs; Casablanca returns 1940s romances (Notorious, Now Voyager).
- Parasite returns Korean films (Memories of Murder, Okja, Snowpiercer), likely helped by the people and origin blocks.

Mixed or weak:
- The Shining: every neighbour is an 80s horror film (Hellraiser, The Stepfather, The Hand), the genre fits but none is a film a viewer would call similar. Only Doctor Sleep is a real relation. Plain genre plus era matching, with no signal about quality or tone.
- Titanic: five period romances or dramas from 1993 to 1996 (Sense and Sensibility, Little Women, Romeo + Juliet). Plausible but far from "disaster epic"; era and genre blocks plausibly outweigh the sparse text overlap.
- Pan's Labyrinth: The Devil's Backbone is right, then the list drifts (Innocent Voices, The Virgin of Lust, Stop-Loss), which looks like people/origin-block coincidence rather than content (not verified).
- The Dark Knight tail: The Taking of Pelham 1 2 3, RocknRolla are 2008-2009 crime thrillers, an era-plus-genre match.

Failures:
- Hub film: The Room (2003) is a neighbour of both The Notebook and Before Sunrise. Probably generic romance-drama vocabulary, so it recurs as a near neighbour; treat it as a hub to watch once the harness reports coverage.
- Junk near the top: Samurai Cop (1991) for Pulp Fiction, The Virgin of Lust for Pan's Labyrinth. Low-quality films with thin overviews get lifted, probably by shared crime-thriller or era terms; the pop block has weight 0.1 and does not filter them.
- The Notebook: A Walk to Remember is the one good neighbour; Brokeback Mountain, The Reader and My Sister's Keeper are romantic dramas but not the same register. Similarity scores for non-franchise films are only 0.35 to 0.50, so ranking among them is nearly noise. Neighbour quality is much better inside franchises (scores 0.5 to 0.75) than across them.
- Amélie: A Very Long Engagement (same director and star) is right; the rest (Frenchmen, 2 Days in Paris) match on language and country (origin and people blocks) more than on tone.

Open question for the harness: whether the people block (weight 0.8) over-matches by shared minor cast. Not measurable from this check alone; the embedding comparison (`--embeddings`) and the block-weight ablation are the follow-ups.

## Failure examples

See the failures above. Per-user failure examples from the harness: pending M2.R.

## Decision: adopt / revise / reject

Pending M2.R.

## Next step

1. When M2.R makes MovieLens available, run the harness for random, popularity, genre and knn-tfidf, then replace the block between the `METRICS:E001` markers and fill in confidence intervals, seeds and the MovieLens variant.
2. Re-run the similar-films check with `--embeddings` once `data/features/text_embeddings.npz` exists (compare the TF-IDF and embedding text blocks).
3. Decide adopt / revise / reject from the harness numbers.
