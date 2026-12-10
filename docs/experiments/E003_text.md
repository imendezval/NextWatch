# E003: Sentence embeddings vs TF-IDF for the text block

**Experiment ID / date:** E003 / 2026-11-29 (M3.3). Harness numbers pending M2.R; the similar-films comparison below is complete.

## Hypothesis

Replacing the TF-IDF text block (20,000 columns, keyword-literal) with 384-d `all-MiniLM-L6-v2` sentence embeddings of the same text gives better neighbours: more thematic, less dependent on exact shared words. If so, the `knn-embeddings` policy beats `knn-tfidf` on the discovery metrics (history_yield, label_yield, watchlist_yield, recall@20, ndcg@20) without losing ild or coverage. Everything except the text block is held fixed.

## Data

- Catalog: v1.1 (20,000 films).
- Features: `feature_version` f1, params hash `ed41329a24acf1a6a6b3531a00b0aff84f64c1a4fa1f89f1532ce986be8ceb98` (from `data/features/manifest.json`). The text block carries weight 1.0 in both variants.
- Embeddings (`data/features/text_embeddings.json`): model `sentence-transformers/all-MiniLM-L6-v2`, dim 384, 20,000 items, 0 with missing text, catalog_version v1.1, 211 s on 4 torch threads. Text recipe: `tagline + ' ' + overview + (' Keywords: ' + ', '.join(keyword_name sorted by keyword_id) if any keywords)`, stripped, one row per catalog film sorted by movie_id. This is the same set of fields the TF-IDF block is built from.
- MovieLens variant: pending M2.R (MovieLens unavailable when this was written).
- Git commit: base `59e6a12`, plus this uncommitted record. No code changed.

## Policy / model config

- `knn-tfidf`: the E001 policy on the f1 vectors as stored.
- `knn-embeddings`: the same policy and the same vectors, with the text block swapped via `apps.features.io.replace_block(iv, "text", E)`. E is L2-normalized per row and scaled by sqrt(1.0), so it behaves like any other block. Genre, people, era, runtime, origin, collection and pop blocks and all weights are identical.
- Not tried: a multilingual model (e.g. `paraphrase-multilingual-MiniLM-L12-v2`). MiniLM is English-only; the overviews are TMDB en-US text, so most films are fine, but films whose overview or tagline falls back to another language would be embedded poorly. Not measured.

## Split and seed

As E001: per-user time split from the simulator, `eval.cutoff_quantile` = 0.8. Seeds pending M2.R. The item-only numbers below need no seed (exact, all 20,000 films, no sampling).

## Baselines compared

`knn-tfidf` is the incumbent and the baseline for `knn-embeddings`. The E001 baselines (random, popularity, genre) are reported in E001.

## Results (+ confidence intervals), per-cohort notes

<!-- METRICS:E003 -->
| policy | history_yield | label_yield | watchlist_yield | recall@20 | ndcg@20 | ild | pop_pct | coverage |
|---|---|---|---|---|---|---|---|---|
| knn-tfidf | 14.4 [13.3, 15.5] | 10.6 [9.9, 11.4] | 2.6 [2.4, 2.8] | 0.040 [0.035, 0.046] | 0.050 [0.045, 0.056] | 0.707 [0.705, 0.710] | 0.856 [0.852, 0.861] | 0.150 |
| knn-embeddings | 14.0 [13.0, 15.1] | 10.4 [9.8, 11.2] | 2.6 [2.4, 2.8] | 0.035 [0.030, 0.041] | 0.046 [0.040, 0.052] | 0.715 [0.712, 0.717] | 0.853 [0.848, 0.857] | 0.149 |

n = 605 users, ml-latest-small, seed 42, derived from MovieLens (research use only). Ranking-mode ild/pop_pct and hit rate are in data/eval/metrics.json.
<!-- /METRICS:E003 -->

Confidence intervals and per-cohort notes (by history size, by decade): pending M2.R. No harness metric has been computed or estimated here.

### Item-only descriptive numbers

These use no user data, only the item vectors.

- Top-10 neighbour overlap between the full-vector TF-IDF and full-vector embedding variants, mean over all 20,000 films: **6.08 / 10** (median 6; one film in 20,000 has zero overlap). The other blocks keep the two variants close, so a full-vector switch changes about 4 of 10 neighbours.
- Top-10 overlap with the text blocks alone (TF-IDF text vs embeddings, no other blocks), mean over all 20,000 films: **1.45 / 10** (median 1). The two text representations disagree almost completely on their own.
- Top-20 overlap, text blocks alone, for the 20 check titles: mean **4.0 / 20**.

| Title | Text-only top-20 overlap (TF-IDF vs embeddings) |
|---|---|
| The Godfather | 5 / 20 |
| Toy Story | 6 / 20 |
| Spirited Away | 3 / 20 |
| The Dark Knight | 12 / 20 |
| Amélie | 1 / 20 |
| Pulp Fiction | 2 / 20 |
| Parasite | 0 / 20 |
| Titanic | 7 / 20 |
| The Matrix | 7 / 20 |
| Seven Samurai | 9 / 20 |
| Casablanca | 2 / 20 |
| The Shining | 1 / 20 |
| Before Sunrise | 1 / 20 |
| Mad Max: Fury Road | 5 / 20 |
| The Notebook | 3 / 20 |
| Superbad | 5 / 20 |
| City of God | 3 / 20 |
| Pan's Labyrinth | 0 / 20 |
| Get Out | 1 / 20 |
| Frozen | 7 / 20 |

Similarity values are not comparable across the two variants: embedding cosines are compressed upward (roughly 0.5 to 0.7 for text-only neighbours) while TF-IDF text cosines are 0.1 to 0.3. Only the rankings can be compared.

## Similar films, side by side

Top 5 cosine neighbours (similarity in the cell) of 20 well-known titles. The full-vector table is from `python -m apps.eval.similar --k 5 --embeddings data/features/text_embeddings.npz`. Title matching as in E001; Casablanca is TMDB year 1943.

### Full vectors (all blocks; text block TF-IDF vs embeddings)

| Title | TF-IDF features | Embedding text block |
|---|---|---|
| The Godfather (1972) | The Godfather Part II (1974) 0.74; The Godfather Part III (1990) 0.57; The Conversation (1974) 0.40; Papillon (1973) 0.40; The Cotton Club (1984) 0.39 | The Godfather Part II (1974) 0.84; The Godfather Part III (1990) 0.68; Mean Streets (1973) 0.49; Dog Day Afternoon (1975) 0.48; Papillon (1973) 0.48 |
| Toy Story (1995) | Toy Story 2 (1999) 0.65; Toy Story 3 (2010) 0.61; Toy Story 5 (2026) 0.56; Toy Story 4 (2019) 0.54; A Bug's Life (1998) 0.46 | Toy Story 2 (1999) 0.72; Toy Story 3 (2010) 0.65; Toy Story 4 (2019) 0.63; Toy Story 5 (2026) 0.61; A Bug's Life (1998) 0.51 |
| Spirited Away (2001) | Princess Mononoke (1997) 0.48; Ponyo (2008) 0.47; Howl's Moving Castle (2004) 0.47; Porco Rosso (1992) 0.46; Castle in the Sky (1986) 0.45 | Howl's Moving Castle (2004) 0.63; Princess Mononoke (1997) 0.60; Ponyo (2008) 0.59; Kiki's Delivery Service (1989) 0.57; Castle in the Sky (1986) 0.57 |
| The Dark Knight (2008) | The Dark Knight Rises (2012) 0.70; Batman Begins (2005) 0.62; The Taking of Pelham 1 2 3 (2009) 0.38; Inception (2010) 0.38; RocknRolla (2008) 0.37 | The Dark Knight Rises (2012) 0.78; Batman Begins (2005) 0.71; RocknRolla (2008) 0.46; Wanted (2008) 0.46; Inception (2010) 0.46 |
| Amélie (2001) | A Very Long Engagement (2004) 0.41; I Do (2006) 0.37; Frenchmen (2003) 0.36; The Spanish Apartment (2002) 0.36; 2 Days in Paris (2007) 0.36 | A Very Long Engagement (2004) 0.53; The Spanish Apartment (2002) 0.51; 2 Days in Paris (2007) 0.50; Priceless (2006) 0.50; Paris Je T'aime (2006) 0.48 |
| Pulp Fiction (1994) | Jackie Brown (1997) 0.49; Reservoir Dogs (1992) 0.48; Samurai Cop (1991) 0.41; Go (1999) 0.41; Four Rooms (1995) 0.41 | Reservoir Dogs (1992) 0.63; Jackie Brown (1997) 0.58; Go (1999) 0.53; True Romance (1993) 0.53; 2 Days in the Valley (1996) 0.52 |
| Parasite (2019) | Memories of Murder (2003) 0.41; Okja (2017) 0.40; Tunnel (2016) 0.40; Snowpiercer (2013) 0.40; Miracle in Cell No. 7 (2013) 0.39 | Memories of Murder (2003) 0.55; Okja (2017) 0.49; Snowpiercer (2013) 0.49; Miracle in Cell No. 7 (2013) 0.49; Tunnel (2016) 0.49 |
| Titanic (1997) | Sense and Sensibility (1995) 0.43; What's Eating Gilbert Grape (1993) 0.41; Little Women (1994) 0.41; The Bridges of Madison County (1995) 0.41; Romeo + Juliet (1996) 0.41 | Message in a Bottle (1999) 0.50; Mrs. Winterbourne (1996) 0.50; The Man in the Moon (1991) 0.50; Little Women (1994) 0.50; The Bridges of Madison County (1995) 0.49 |
| The Matrix (1999) | The Matrix Reloaded (2003) 0.73; The Matrix Revolutions (2003) 0.69; The Matrix Resurrections (2021) 0.54; Jupiter Ascending (2015) 0.39; Judge Dredd (1995) 0.38 | The Matrix Reloaded (2003) 0.84; The Matrix Revolutions (2003) 0.79; The Matrix Resurrections (2021) 0.66; The Animatrix (2003) 0.50; Judge Dredd (1995) 0.50 |
| Seven Samurai (1954) | The Hidden Fortress (1958) 0.53; Ikiru (1952) 0.50; Rashomon (1950) 0.49; I Live in Fear (1955) 0.49; Throne of Blood (1957) 0.46 | The Hidden Fortress (1958) 0.69; Rashomon (1950) 0.62; Ikiru (1952) 0.61; I Live in Fear (1955) 0.58; The Lower Depths (1957) 0.57 |
| Casablanca (1942) [TMDB year 1943] | Notorious (1946) 0.49; Now, Voyager (1942) 0.47; Mr. Skeffington (1944) 0.47; Waterloo Bridge (1940) 0.42; Letter from an Unknown Woman (1948) 0.41 | Notorious (1946) 0.59; Now, Voyager (1942) 0.57; Mr. Skeffington (1944) 0.57; Waterloo Bridge (1940) 0.52; Letter from an Unknown Woman (1948) 0.52 |
| The Shining (1980) | Butcher, Baker, Nightmare Maker (1981) 0.35; Hellraiser (1987) 0.35; The Stepfather (1987) 0.34; Doctor Sleep (2019) 0.34; The Hand (1981) 0.34 | Hellraiser (1987) 0.49; Doctor Sleep (2019) 0.48; Alone in the Dark (1982) 0.47; A Nightmare on Elm Street: The Dream Child (1989) 0.47; Nightmare at Shadow Woods (1987) 0.47 |
| Before Sunrise (1995) | Before Sunset (2004) 0.60; Before Midnight (2013) 0.54; The Room (2003) 0.40; Mrs. Winterbourne (1996) 0.39; A Walk in the Clouds (1995) 0.39 | Before Sunset (2004) 0.68; Before Midnight (2013) 0.64; The End of the Affair (1999) 0.49; The Bridges of Madison County (1995) 0.49; Sleepless in Seattle (1993) 0.48 |
| Mad Max: Fury Road (2015) | Furiosa: A Mad Max Saga (2024) 0.53; Mad Max Beyond Thunderdome (1985) 0.47; Mad Max (1979) 0.44; Alita: Battle Angel (2019) 0.43; John Carter (2012) 0.40 | Furiosa: A Mad Max Saga (2024) 0.64; Mad Max (1979) 0.60; Mad Max Beyond Thunderdome (1985) 0.59; Rogue One: A Star Wars Story (2016) 0.53; X-Men: Days of Future Past (2014) 0.51 |
| The Notebook (2004) | The Room (2003) 0.46; A Walk to Remember (2002) 0.45; My Sister's Keeper (2009) 0.44; Brokeback Mountain (2005) 0.44; The Reader (2008) 0.44 | The Longest Ride (2015) 0.56; Message in a Bottle (1999) 0.56; Brokeback Mountain (2005) 0.56; Atonement (2007) 0.55; P.S. I Love You (2007) 0.55 |
| Superbad (2007) | Drillbit Taylor (2008) 0.47; Pineapple Express (2008) 0.46; 18 Year Old Virgin (2009) 0.45; Accepted (2006) 0.43; The 40 Year-Old Virgin (2005) 0.43 | 18 Year Old Virgin (2009) 0.57; Drillbit Taylor (2008) 0.56; Role Models (2008) 0.54; Old School (2003) 0.53; Pineapple Express (2008) 0.53 |
| City of God (2002) | City of Men (2007) 0.46; Last Stop 174 (2008) 0.42; My Name Ain't Johnny (2008) 0.40; Elite Squad (2007) 0.40; Lord of War (2005) 0.40 | City of Men (2007) 0.57; Last Stop 174 (2008) 0.52; Elite Squad (2007) 0.51; Lord of War (2005) 0.51; Blow (2001) 0.49 |
| Pan's Labyrinth (2006) | The Devil's Backbone (2001) 0.42; Innocent Voices (2005) 0.34; The Fall (2008) 0.33; The Virgin of Lust (2002) 0.32; Stop-Loss (2008) 0.32 | The Devil's Backbone (2001) 0.52; Innocent Voices (2005) 0.44; The Virgin of Lust (2002) 0.42; The Illusionist (2006) 0.42; Precious: Based on the Novel 'Push' by Sapphire (2009) 0.41 |
| Get Out (2017) | Us (2019) 0.47; Nope (2022) 0.42; It Follows (2015) 0.40; Stonehearst Asylum (2014) 0.40; The Invitation (2016) 0.40 | Us (2019) 0.59; Succubus (2024) 0.54; Nope (2022) 0.53; It Follows (2015) 0.52; A Nightmare on Elm Street (2010) 0.50 |
| Frozen (2013) | Frozen II (2019) 0.71; Wish (2023) 0.45; Tangled (2010) 0.43; Epic (2013) 0.42; Brave (2012) 0.40 | Frozen II (2019) 0.84; Wish (2023) 0.56; Mirror Mirror (2012) 0.54; Tangled (2010) 0.54; Epic (2013) 0.50 |

### Text block only (no genre, people, era or other blocks)

Same 20 titles, top 5 by cosine on the text block alone. Computed with a scratch script (not committed) from `iv.blocks["text"]` of the f1 vectors vs the embedding matrix E.

| Title | TF-IDF text only | Embedding text only |
|---|---|---|
| The Godfather (1972) | The Godfather Part II (1974) 0.34; The Godfather Part III (1990) 0.19; 7 Women and a Murder (2021) 0.16; The Irishman (2019) 0.14; Furioza (2021) 0.13 | The Godfather Part II (1974) 0.68; The Godfather Part III (1990) 0.60; The Italian Connection (1972) 0.58; The Traitor (2019) 0.54; The Best of Youth (2003) 0.54 |
| Toy Story (1995) | Toy Story 3 (2010) 0.38; Toy Story 2 (1999) 0.34; Toy Story 5 (2026) 0.27; Buzz Lightyear of Star Command: The Adventure Begins (2000) 0.23; Toy Story 4 (2019) 0.23 | Toy Story 4 (2019) 0.58; Toy Story 2 (1999) 0.56; Toy Story 3 (2010) 0.52; Buddy (2026) 0.46; The Old Guard 2 (2025) 0.46 |
| Spirited Away (2001) | Hotarubi no Mori e (2011) 0.18; Mary and The Witch's Flower (2017) 0.16; A Letter to Momo (2012) 0.15; Inuyasha the Movie 4: Fire on the Mystic Island (2004) 0.13; Pom Poko (1994) 0.13 | Crayon Shinchan the Movie: The Storm Called: The Adult Empire Strikes Back (2001) 0.59; Howl's Moving Castle (2004) 0.57; Earwig and the Witch (2021) 0.56; Wolfwalkers (2020) 0.56; Spellbound (2024) 0.56 |
| The Dark Knight (2008) | The Dark Knight Rises (2012) 0.29; Batman: The Long Halloween, Part One (2021) 0.24; Batman (1989) 0.24; Batman: The Long Halloween, Part Two (2021) 0.23; Batman Begins (2005) 0.22 | Batman (1989) 0.67; Batman: Mystery of the Batwoman (2003) 0.59; Batman: Year One (2011) 0.59; The Dark Knight Rises (2012) 0.58; Batman Beyond: The Movie (1999) 0.58 |
| Amélie (2001) | Crush (2022) 0.14; Voicemails for Isabelle (2026) 0.13; Café Society (2016) 0.12; I Still Believe (2020) 0.10; How to Train Your Dragon (2010) 0.10 | A Tale of Springtime (1990) 0.65; Love at the Top (1974) 0.64; Last Tango in Paris (1972) 0.63; Paris Je T'aime (2006) 0.63; Third Person (2014) 0.63 |
| Pulp Fiction (1994) | The Manual of Love (2005) 0.16; Go (1999) 0.13; The Outside Man (1972) 0.13; Ferry (2021) 0.12; Seven Psychopaths (2012) 0.11 | Get Rich or Die Tryin' (2005) 0.68; Brawl in Cell Block 99 (2017) 0.64; Pushover (1954) 0.63; Absolution (2024) 0.63; Tiger on the Beat (1988) 0.62 |
| Parasite (2019) | No Other Choice (2025) 0.19; To All the Boys: Always and Forever (2021) 0.14; Bad Apples (2026) 0.13; Swallow (2020) 0.11; Magic Touch (1983) 0.11 | The Attorney (2013) 0.53; GO (2001) 0.52; Tekkonkinkreet (2006) 0.51; Only Yesterday (1991) 0.51; Ken Park (2003) 0.51 |
| Titanic (1997) | A Night to Remember (1958) 0.21; Titanic II (2010) 0.20; Titanic (1943) 0.20; Dark Eyes (1987) 0.20; Titanic (1953) 0.16 | A Night to Remember (1958) 0.57; Titanic II (2010) 0.52; The Legend of the Titanic (1999) 0.49; Attack of the 50 Foot Woman (1958) 0.49; Titanic (1953) 0.47 |
| The Matrix (1999) | The Matrix Reloaded (2003) 0.33; The Matrix Revolutions (2003) 0.31; The Matrix Resurrections (2021) 0.25; The Chronicles of Narnia: The Lion, the Witch and the Wardrobe (2005) 0.18; The Animatrix (2003) 0.15 | The Matrix Reloaded (2003) 0.76; The Matrix Resurrections (2021) 0.69; The Matrix Revolutions (2003) 0.68; The Animatrix (2003) 0.58; Metropolis (1927) 0.58 |
| Seven Samurai (1954) | Samurai Wolf (1966) 0.23; The Twilight Samurai (2002) 0.17; Orochi (1925) 0.17; Paws of Fury: The Legend of Hank (2022) 0.17; Samurai Rebellion (1967) 0.17 | Samurai Fiction (1998) 0.69; Blade of the 47 Ronin (2022) 0.68; Goyokin (1969) 0.68; The Hidden Blade (2004) 0.67; Three Outlaw Samurai (1964) 0.66 |
| Casablanca (1942) | Anthropoid (2016) 0.15; Allied (2016) 0.13; The Man Who Knew Too Much (1956) 0.13; The Wind and the Lion (1975) 0.13; A Girl in Black (1956) 0.13 | The Sheltering Sky (1990) 0.60; Cold War (2018) 0.58; To Be or Not to Be (1942) 0.55; Entre Nous (1983) 0.55; Wild Reeds (1994) 0.55 |
| The Shining (1980) | Doctor Sleep (2019) 0.15; The Final Destination (2009) 0.11; Winter Sleep (2014) 0.11; No Exit (2022) 0.10; Dead Mountaineer's Hotel (1979) 0.10 | Silent Hill (2006) 0.67; Doctor Sleep (2019) 0.66; Skinamarink (2023) 0.62; Autumn Almanac (1984) 0.61; House (1985) 0.60 |
| Before Sunrise (1995) | Before Sunset (2004) 0.18; Fracchia The Human Beast (1981) 0.18; Mother's Day (1994) 0.16; La Ronde (1950) 0.14; Bambi (1942) 0.13 | Before We Go (2014) 0.61; Summer Interlude (1951) 0.56; Even If This Love Disappears Tonight (2025) 0.54; Room in Rome (2010) 0.54; Malina (1991) 0.53 |
| Mad Max: Fury Road (2015) | Mad Max Beyond Thunderdome (1985) 0.16; Turbo Kid (2015) 0.14; Into the White (2012) 0.13; A Boy and His Dog (1975) 0.13; The Book of Eli (2010) 0.13 | Turbo Kid (2015) 0.67; Worldbreaker (2025) 0.65; Mad Max (1979) 0.63; Snowpiercer (2013) 0.63; Damnation Alley (1977) 0.62 |
| The Notebook (2004) | Memoir of a Murderer (2017) 0.14; Il Mare (2000) 0.14; Love, Simon (2018) 0.13; Brahmāstra Part One: Shiva (2022) 0.13; The Orphans (1977) 0.13 | The Manual of Love (2005) 0.57; Letter from an Unknown Woman (1948) 0.56; Message in a Bottle (1999) 0.55; The Longest Ride (2015) 0.55; Kabhi Kabhie (1976) 0.53 |
| Superbad (2007) | High School Musical 3: Senior Year (2008) 0.17; Project X (2012) 0.16; The Perfect Score (2004) 0.15; Spontaneous (2020) 0.14; Can't Hardly Wait (1998) 0.14 | House Party (1990) 0.59; Incoming (2024) 0.56; Can't Hardly Wait (1998) 0.55; Slaughter High (1986) 0.55; Project X (2012) 0.54 |
| City of God (2002) | Elite Squad (2007) 0.16; Mama Weed (2020) 0.15; Get Rich or Die Tryin' (2005) 0.14; My Name Ain't Johnny (2008) 0.14; Bus 174 (2002) 0.13 | Beast Race (2026) 0.58; Elite Squad (2007) 0.55; Lucio Flavio (1977) 0.54; Viva Zapata! (1952) 0.53; Sky High (2020) 0.52 |
| Pan's Labyrinth (2006) | The Dinner (2025) 0.15; The Endless Trench (2019) 0.13; Your Highness (2011) 0.11; A Summer to Remember (1960) 0.11; Snow White: A Tale of Terror (1997) 0.10 | Anna and the Wolves (1973) 0.53; The Cave of the Golden Rose (1991) 0.52; Willow (1988) 0.51; Tigers Are Not Afraid (2017) 0.50; Martyrs (2008) 0.49 |
| Get Out (2017) | Carnage (2011) 0.13; What Dreams May Come (1998) 0.12; Guess Who (2005) 0.12; Panarea (1997) 0.11; The Vanished (2020) 0.11 | Year of the Jellyfish (1984) 0.55; Shiva Baby (2021) 0.53; Guess Who's Coming to Dinner (1967) 0.52; Shattered (2022) 0.51; Mom and Dad (2018) 0.50 |
| Frozen (2013) | Frozen II (2019) 0.22; The Snow Queen (2012) 0.21; Barbie Mariposa & the Fairy Princess (2013) 0.16; Rudolph the Red-Nosed Reindeer (1964) 0.15; Snow White and the Seven Dwarfs (1938) 0.15 | Frozen II (2019) 0.69; The Snow Queen (2012) 0.68; The Snow Queen (1957) 0.65; Maleficent (2014) 0.62; Mirror Mirror (2012) 0.61 |

## Qualitative judgement

Single-reader judgement of 20 titles, no blind test, no scores. Treat it as hypothesis-generating; the harness decides.

Where embeddings help:
- Seven Samurai, text only: embeddings return samurai-genre films (Goyokin, The Hidden Blade, Three Outlaw Samurai, Samurai Fiction); TF-IDF returns Samurai Wolf, Orochi and Paws of Fury: The Legend of Hank (an animated cat comedy), picked up on the literal word "samurai". In the full vector, Kurosawa comes through either way (Hidden Fortress, Rashomon, Ikiru in both).
- Amelie, text only: embeddings return Paris-set romances across eras (A Tale of Springtime 1990, Love at the Top 1974, Last Tango in Paris 1972, Paris Je T'aime 2006); TF-IDF returns Crush, Voicemails for Isabelle and How to Train Your Dragon, which are noise. In the full vector the gain is modest (Priceless and Paris Je T'aime replace I Do and Frenchmen).
- The Notebook, full vector: TF-IDF's hub film The Room (2003), flagged as a hub in E001, disappears, replaced by The Longest Ride, Message in a Bottle, Atonement and P.S. I Love You, all romances a viewer would accept. The same happens for Before Sunrise (The Room is replaced by Sleepless in Seattle and The End of the Affair).
- Mad Max: Fury Road, text only: embeddings return Mad Max (1979), Snowpiercer and Damnation Alley, a post-apocalypse theme; TF-IDF finds only a few such hits (A Boy and His Dog, The Book of Eli) among unrelated films (Into the White).
- Franchise cases are unchanged near the top (Godfather, Matrix, Toy Story, Frozen, Dark Knight): both representations find the sequels.

Where embeddings hurt or are unconvincing:
- Get Out, full vector: TF-IDF gives Us, Nope, It Follows, Stonehearst Asylum, The Invitation; embeddings give Us, Succubus (2024), Nope, It Follows, A Nightmare on Elm Street (2010). Succubus and the Elm Street remake are generic horror matches; the social-thriller angle is not kept. The Shining is similar: three of the five embedding neighbours are 80s slashers (Alone in the Dark, A Nightmare on Elm Street: The Dream Child, Nightmare at Shadow Woods) with no obvious relation to the film.
- Superbad, text only: embeddings return House Party and Slaughter High (1986, a horror film), i.e. plot-summary similarity ("teenagers at a party") with no feel for tone; TF-IDF returns High School Musical 3, The Perfect Score and Project X, which are also weak.
- Parasite and Pulp Fiction, text only: embeddings return generic crime or drama plots (The Attorney, GO, Only Yesterday, Ken Park for Parasite; Get Rich or Die Tryin', Brawl in Cell Block 99, Pushover for Pulp Fiction). TF-IDF is no better here. For Parasite, the full-vector lists of both variants contain the same five films, so the people, origin and genre blocks do the work. For Pulp Fiction the full-vector embedding list is arguably better (True Romance and 2 Days in the Valley replace Samurai Cop and Four Rooms).
- Titanic, full vector: embeddings return Message in a Bottle, Mrs. Winterbourne and The Man in the Moon, generic romance-drama, and no disaster films; TF-IDF is equally off. Text-only, both find the sinking-ship films, but embeddings also add Attack of the 50 Foot Woman, which looks like a coincidence of plot summary.
- Possible lost specificity: TF-IDF is better at rare proper names (Titanic II, Batman: The Long Halloween), embeddings at paraphrase. The MiniLM encoder truncates inputs (256 tokens by default), so for films with long overviews the trailing keyword list may be cut; not verified.

Net impression: embeddings look more thematic and less keyword-literal on text alone, they remove the hub film The Room, and they cost some precision on tone (generic horror and romance). In the full vector the other blocks pull both variants together (6 of 10 neighbours shared), and the visible differences are small. Uncertainty is high: 20 famous, hand-picked titles, one reader, and no check on obscure films, where the text block carries the most weight.

## Failure examples

See "Where embeddings hurt" above. Per-user failure examples from the harness: pending M2.R. Not checked: films with very short or non-English overviews, and whether embeddings create new hubs (coverage will show it).

## Decision: adopt / revise / reject

Pending M2.R; TF-IDF stays the default until the harness picks a winner. The roadmap's done-when says the winner becomes the default. The switch (a `features.text_source` setting, `tfidf` or `embeddings`, to be added) is made once the harness numbers exist.

## Next step

1. Run `pixi run eval-real` once MovieLens is uploaded. The evaluate stage scores `knn-tfidf` vs `knn-embeddings`; replace the block between the `METRICS:E003` markers, add confidence intervals and cohort notes, and record the decision here.
2. If embeddings win, make `embeddings` the default text source and record it in `docs/DECISIONS.md`.
3. Optionally try a multilingual model (e.g. `paraphrase-multilingual-MiniLM-L12-v2`) as a third arm, and a text block weight sweep, since embedding cosines are compressed and the best weight may differ from 1.0.
