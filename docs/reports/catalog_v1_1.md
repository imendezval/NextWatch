# Catalog v1.1

- catalog_version: `v1.1`
- generated: 2026-11-29

Candidates came from `/discover/movie` sliced by release year (the TMDB daily export was blocked), keeping films with vote_count >= 20. The vote count filter is for data quality, not a quality judgement; selection never uses `vote_average`.

## Final size

- Final size: **20000** films (within the 10000-20000 target range; target_size 20000).
- Eligible before stratification: 32697.
- Guaranteed popular films (`selection = popular`): **8577**; stratified films (`selection = stratified`): **11423**.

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
| 1920 | 253 | 1.3% |
| 1930 | 438 | 2.2% |
| 1940 | 541 | 2.7% |
| 1950 | 1017 | 5.1% |
| 1960 | 1472 | 7.4% |
| 1970 | 1873 | 9.4% |
| 1980 | 2248 | 11.2% |
| 1990 | 2682 | 13.4% |
| 2000 | 3202 | 16.0% |
| 2010 | 3459 | 17.3% |
| 2020 | 2815 | 14.1% |

## Distribution by language group

| Language group | Films | Share |
|---|---|---|
| en | 10796 | 54.0% |
| fr | 1763 | 8.8% |
| other | 1555 | 7.8% |
| it | 1362 | 6.8% |
| ja | 1235 | 6.2% |
| es | 1058 | 5.3% |
| de | 680 | 3.4% |
| ru | 479 | 2.4% |
| cn | 399 | 2.0% |
| zh | 350 | 1.8% |
| hi | 323 | 1.6% |

### Top 15 original languages

| original_language | Films | Share |
|---|---|---|
| en | 10796 | 54.0% |
| fr | 1763 | 8.8% |
| it | 1362 | 6.8% |
| ja | 1235 | 6.2% |
| es | 1058 | 5.3% |
| de | 680 | 3.4% |
| ru | 479 | 2.4% |
| cn | 399 | 2.0% |
| zh | 350 | 1.8% |
| hi | 323 | 1.6% |
| ko | 239 | 1.2% |
| sv | 168 | 0.8% |
| tr | 149 | 0.7% |
| pt | 145 | 0.7% |
| pl | 140 | 0.7% |

## Distribution by genre

A film with several genres counts once per genre, so shares sum to more than 100%.

| Genre | Films | Share of catalog |
|---|---|---|
| Drama | 9330 | 46.7% |
| Comedy | 7056 | 35.3% |
| Thriller | 4179 | 20.9% |
| Action | 4033 | 20.2% |
| Romance | 3483 | 17.4% |
| Crime | 3124 | 15.6% |
| Adventure | 2777 | 13.9% |
| Horror | 2701 | 13.5% |
| Fantasy | 1992 | 10.0% |
| Science Fiction | 1979 | 9.9% |
| Family | 1678 | 8.4% |
| Mystery | 1602 | 8.0% |
| Animation | 1389 | 6.9% |
| History | 1040 | 5.2% |
| War | 790 | 4.0% |
| Music | 567 | 2.8% |
| Western | 444 | 2.2% |
| TV Movie | 288 | 1.4% |
| Documentary | 275 | 1.4% |

## Popularity overlap

- Catalog films in the top-9673 by TMDB popularity: 8577 (42.9% of the catalog).
- Coverage of the top-popular list by the catalog: 88.7%.
- Top-popular ids that are eligible: 8577 of 9673 (88.7%); in the catalog: 8577.
- Top-popular ids that are not eligible: 1096 (11.3%), by first failed filter:
  - not in curated movies: 1030
  - runtime >= 40: 66

## Decade x language group (selected films)

| Decade | en | fr | it | ja | es | de | ru | cn | zh | hi | other |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1920 | 141 | 22 | 2 | 4 | 0 | 46 | 24 | 0 | 0 | 1 | 13 |
| 1930 | 285 | 58 | 9 | 23 | 10 | 20 | 20 | 0 | 3 | 0 | 10 |
| 1940 | 368 | 46 | 34 | 19 | 33 | 10 | 9 | 0 | 1 | 0 | 21 |
| 1950 | 456 | 127 | 118 | 84 | 88 | 35 | 27 | 0 | 0 | 7 | 75 |
| 1960 | 490 | 189 | 202 | 149 | 96 | 86 | 82 | 1 | 11 | 6 | 160 |
| 1970 | 627 | 215 | 249 | 128 | 142 | 114 | 86 | 25 | 81 | 23 | 183 |
| 1980 | 972 | 200 | 206 | 166 | 136 | 78 | 94 | 122 | 43 | 28 | 203 |
| 1990 | 1390 | 195 | 150 | 192 | 120 | 86 | 52 | 178 | 55 | 76 | 188 |
| 2000 | 1960 | 223 | 123 | 224 | 121 | 90 | 35 | 51 | 53 | 101 | 221 |
| 2010 | 2312 | 255 | 146 | 159 | 137 | 68 | 28 | 16 | 53 | 59 | 226 |
| 2020 | 1795 | 233 | 123 | 87 | 175 | 47 | 22 | 6 | 50 | 22 | 255 |

## Stratification parameters

| Parameter | Value |
|---|---|
| version | v1.1 |
| target_size | 20000 |
| min_runtime | 40 |
| min_year | 1920 |
| min_votes | 20 |
| lang_groups_top_n | 10 |
| stratify_alpha | 0.5 |
| guarantee_popular | True |

`stratify_alpha`: 0 gives equal caps per bucket, 1 is proportional to bucket size (no correction). quota = min(n_bucket, s * n_bucket^alpha).

## Change from v1

Comparison of the previous catalog (v1) with this one (v1.1). Language groups are assigned over the full eligible set in both, so they are comparable. `pp` = percentage points.

| Metric | v1 | v1.1 |
|---|---|---|
| Final size | 15000 | 20000 |
| Top-popular films in catalog | 5101 | 8577 |
| Top-popular list covered | 52.7% | 88.7% |
| Share of catalog in top-popular list | 34.0% | 42.9% |

### Decade share, v1 vs v1.1

| Decade | v1 films | v1 share | v1.1 films | v1.1 share | Change (pp) |
|---|---|---|---|---|---|
| 1920 | 276 | 1.8% | 253 | 1.3% | -0.6 |
| 1930 | 463 | 3.1% | 438 | 2.2% | -0.9 |
| 1940 | 553 | 3.7% | 541 | 2.7% | -1.0 |
| 1950 | 1030 | 6.9% | 1017 | 5.1% | -1.8 |
| 1960 | 1493 | 10.0% | 1472 | 7.4% | -2.6 |
| 1970 | 1873 | 12.5% | 1873 | 9.4% | -3.1 |
| 1980 | 1996 | 13.3% | 2248 | 11.2% | -2.1 |
| 1990 | 2020 | 13.5% | 2682 | 13.4% | -0.1 |
| 2000 | 1924 | 12.8% | 3202 | 16.0% | +3.2 |
| 2010 | 1846 | 12.3% | 3459 | 17.3% | +5.0 |
| 2020 | 1526 | 10.2% | 2815 | 14.1% | +3.9 |

### Language group share, v1 vs v1.1

| Language group | v1 films | v1 share | v1.1 films | v1.1 share | Change (pp) |
|---|---|---|---|---|---|
| cn | 387 | 2.6% | 399 | 2.0% | -0.6 |
| de | 687 | 4.6% | 680 | 3.4% | -1.2 |
| en | 5505 | 36.7% | 10796 | 54.0% | +17.3 |
| es | 1114 | 7.4% | 1058 | 5.3% | -2.1 |
| fr | 1839 | 12.3% | 1763 | 8.8% | -3.4 |
| hi | 323 | 2.2% | 323 | 1.6% | -0.5 |
| it | 1530 | 10.2% | 1362 | 6.8% | -3.4 |
| ja | 1195 | 8.0% | 1235 | 6.2% | -1.8 |
| other | 1591 | 10.6% | 1555 | 7.8% | -2.8 |
| ru | 479 | 3.2% | 479 | 2.4% | -0.8 |
| zh | 350 | 2.3% | 350 | 1.8% | -0.6 |
