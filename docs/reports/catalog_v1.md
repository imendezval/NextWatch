# Catalog v1

- catalog_version: `v1`
- generated: 2026-11-28

Candidates came from `/discover/movie` sliced by release year (the TMDB daily export was blocked), keeping films with vote_count >= 20. The vote count filter is for data quality, not a quality judgement; selection never uses `vote_average`.

## Final size

- Final size: **15000** films (within the 10000-20000 target range; target_size 15000).
- Eligible before stratification: 32697.

## Eligibility funnel

| Step | Before | After | Removed |
|---|---|---|---|
| input | 35447 | 35447 | 0 |
| status == Released | 35447 | 35447 | 0 |
| runtime >= 40 | 35447 | 32719 | 2728 |
| overview present | 32719 | 32698 | 21 |
| release date present and valid | 32698 | 32698 | 0 |
| release year >= 1920 | 32698 | 32698 | 0 |
| poster present | 32698 | 32697 | 1 |
| vote_count >= 20 | 32697 | 32697 | 0 |

## Distribution by decade

| Decade | Films | Share |
|---|---|---|
| 1920 | 276 | 1.8% |
| 1930 | 463 | 3.1% |
| 1940 | 553 | 3.7% |
| 1950 | 1030 | 6.9% |
| 1960 | 1493 | 10.0% |
| 1970 | 1873 | 12.5% |
| 1980 | 1996 | 13.3% |
| 1990 | 2020 | 13.5% |
| 2000 | 1924 | 12.8% |
| 2010 | 1846 | 12.3% |
| 2020 | 1526 | 10.2% |

## Distribution by language group

| Language group | Films | Share |
|---|---|---|
| en | 5505 | 36.7% |
| fr | 1839 | 12.3% |
| other | 1591 | 10.6% |
| it | 1530 | 10.2% |
| ja | 1195 | 8.0% |
| es | 1114 | 7.4% |
| de | 687 | 4.6% |
| ru | 479 | 3.2% |
| cn | 387 | 2.6% |
| zh | 350 | 2.3% |
| hi | 323 | 2.2% |

### Top 15 original languages

| original_language | Films | Share |
|---|---|---|
| en | 5505 | 36.7% |
| fr | 1839 | 12.3% |
| it | 1530 | 10.2% |
| ja | 1195 | 8.0% |
| es | 1114 | 7.4% |
| de | 687 | 4.6% |
| ru | 479 | 3.2% |
| cn | 387 | 2.6% |
| zh | 350 | 2.3% |
| hi | 323 | 2.2% |
| ko | 214 | 1.4% |
| sv | 182 | 1.2% |
| tr | 167 | 1.1% |
| pt | 149 | 1.0% |
| pl | 143 | 1.0% |

## Distribution by genre

A film with several genres counts once per genre, so shares sum to more than 100%.

| Genre | Films | Share of catalog |
|---|---|---|
| Drama | 7209 | 48.1% |
| Comedy | 5215 | 34.8% |
| Action | 2968 | 19.8% |
| Thriller | 2672 | 17.8% |
| Romance | 2591 | 17.3% |
| Crime | 2283 | 15.2% |
| Adventure | 2093 | 14.0% |
| Horror | 1827 | 12.2% |
| Fantasy | 1503 | 10.0% |
| Science Fiction | 1421 | 9.5% |
| Mystery | 1127 | 7.5% |
| Family | 1036 | 6.9% |
| Animation | 964 | 6.4% |
| History | 797 | 5.3% |
| War | 673 | 4.5% |
| Music | 398 | 2.7% |
| Western | 388 | 2.6% |
| Documentary | 165 | 1.1% |
| TV Movie | 147 | 1.0% |

## Popularity overlap

- Catalog films in the top-9673 by TMDB popularity: 5101 (34.0% of the catalog).
- Coverage of the top-popular list by the catalog: 52.7%.

## Decade x language group (selected films)

| Decade | en | fr | it | ja | es | de | ru | cn | zh | hi | other |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1920 | 164 | 22 | 2 | 4 | 0 | 46 | 24 | 0 | 0 | 1 | 13 |
| 1930 | 310 | 58 | 9 | 23 | 10 | 20 | 20 | 0 | 3 | 0 | 10 |
| 1940 | 380 | 46 | 34 | 19 | 33 | 10 | 9 | 0 | 1 | 0 | 21 |
| 1950 | 436 | 145 | 133 | 84 | 88 | 35 | 27 | 0 | 0 | 7 | 75 |
| 1960 | 434 | 202 | 227 | 160 | 96 | 86 | 82 | 1 | 11 | 6 | 188 |
| 1970 | 502 | 239 | 273 | 141 | 168 | 121 | 86 | 25 | 81 | 23 | 214 |
| 1980 | 604 | 225 | 237 | 166 | 161 | 78 | 94 | 122 | 43 | 28 | 238 |
| 1990 | 682 | 214 | 173 | 175 | 130 | 86 | 52 | 166 | 55 | 76 | 211 |
| 2000 | 700 | 225 | 141 | 184 | 121 | 90 | 35 | 51 | 53 | 101 | 223 |
| 2010 | 714 | 248 | 168 | 152 | 143 | 68 | 28 | 16 | 53 | 59 | 197 |
| 2020 | 579 | 215 | 133 | 87 | 164 | 47 | 22 | 6 | 50 | 22 | 201 |

## Stratification parameters

| Parameter | Value |
|---|---|
| version | v1 |
| target_size | 15000 |
| min_runtime | 40 |
| min_year | 1920 |
| min_votes | 20 |
| lang_groups_top_n | 10 |
| stratify_alpha | 0.5 |

`stratify_alpha`: 0 gives equal caps per bucket, 1 is proportional to bucket size (no correction). quota = min(n_bucket, s * n_bucket^alpha).
