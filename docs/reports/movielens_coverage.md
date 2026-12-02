# MovieLens coverage

Derived from MovieLens ml-latest-small (research use only; not redistributable).

| Measure | Value |
| --- | --- |
| MovieLens films | 9,742 |
| Films with a TMDB id (links.csv) | 9,734 (99.9%) |
| Films in the catalog | 7,137 (73.3%) |
| Ratings | 100,836 |
| Ratings on catalog films | 95,740 (94.9%) |
| Interactions after duplicate resolution | 95,739 |
| Users | 610 |
| Users with at least 20 catalog ratings | 605 |
| Catalog films | 20,000 |
| Catalog films with at least one rating | 35.6% |
| TMDB ids hit by more than one MovieLens film | 1 |

Films are mapped through `links.csv` (`tmdbId`) to the catalog. Where several MovieLens films share one TMDB id, each user keeps the latest rating for it.
