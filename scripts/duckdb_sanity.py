from __future__ import annotations

import duckdb

from apps.ingest.schemas import LINK_TABLES


def main() -> None:
    con = duckdb.connect()

    print("\nMovies count:")
    print(
        con.sql(
            """
            SELECT COUNT(*) AS n_movies
            FROM 'data/curated/movies.parquet'
            """
        )
    )

    print("\nTop genres:")
    print(
        con.sql(
            """
            SELECT
                genre_name,
                COUNT(*) AS n_movies
            FROM 'data/curated/movie_genres.parquet'
            GROUP BY genre_name
            ORDER BY n_movies DESC
            """
        )
    )

    print("\nMost common cast members in this sample:")
    print(
        con.sql(
            """
            SELECT
                name,
                COUNT(DISTINCT movie_id) AS n_movies
            FROM 'data/curated/movie_cast.parquet'
            GROUP BY name
            ORDER BY n_movies DESC
            LIMIT 20
            """
        )
    )

    print("\nMovies with many keywords:")
    print(
        con.sql(
            """
            SELECT
                m.movie_id,
                m.title,
                COUNT(k.keyword_id) AS n_keywords
            FROM 'data/curated/movies.parquet' AS m
            LEFT JOIN 'data/curated/movie_keywords.parquet' AS k
                ON m.movie_id = k.movie_id
            GROUP BY m.movie_id, m.title
            ORDER BY n_keywords DESC
            LIMIT 20
            """
        )
    )

    print("\nTop collections by number of movies:")
    print(
        con.sql(
            """
            SELECT
                c.collection_id,
                c.name,
                COUNT(*) AS n_movies
            FROM 'data/curated/collections.parquet' AS c
            JOIN 'data/curated/movie_collection.parquet' AS mc
                ON c.collection_id = mc.collection_id
            GROUP BY c.collection_id, c.name
            ORDER BY n_movies DESC
            LIMIT 20
            """
        )
    )

    print("\nTop production countries:")
    print(
        con.sql(
            """
            SELECT
                iso_3166_1,
                ANY_VALUE(name) AS name,
                COUNT(*) AS n_movies
            FROM 'data/curated/movie_countries.parquet'
            GROUP BY iso_3166_1
            ORDER BY n_movies DESC
            LIMIT 20
            """
        )
    )

    print("\nTop production companies:")
    print(
        con.sql(
            """
            SELECT
                company_id,
                ANY_VALUE(name) AS name,
                COUNT(*) AS n_movies
            FROM 'data/curated/movie_companies.parquet'
            GROUP BY company_id
            ORDER BY n_movies DESC
            LIMIT 20
            """
        )
    )

    print("\nTop spoken languages:")
    print(
        con.sql(
            """
            SELECT
                iso_639_1,
                ANY_VALUE(english_name) AS english_name,
                COUNT(*) AS n_movies
            FROM 'data/curated/movie_languages.parquet'
            GROUP BY iso_639_1
            ORDER BY n_movies DESC
            LIMIT 20
            """
        )
    )

    print("\nUS certification counts:")
    print(
        con.sql(
            """
            SELECT
                certification,
                COUNT(DISTINCT movie_id) AS n_movies
            FROM 'data/curated/movie_certifications.parquet'
            WHERE iso_3166_1 = 'US'
            GROUP BY certification
            ORDER BY n_movies DESC
            """
        )
    )

    print("\nOrphan movie_id counts per link table (should all be 0):")
    for table in LINK_TABLES:
        print(
            con.sql(
                f"""
                SELECT
                    '{table}' AS link_table,
                    COUNT(*) AS n_orphans
                FROM 'data/curated/{table}.parquet' AS t
                WHERE t.movie_id NOT IN (
                    SELECT movie_id FROM 'data/curated/movies.parquet'
                )
                """
            )
        )

    print("\nOrphan collection_id count in movie_collection (should be 0):")
    print(
        con.sql(
            """
            SELECT COUNT(*) AS n_orphans
            FROM 'data/curated/movie_collection.parquet' AS mc
            WHERE mc.collection_id NOT IN (
                SELECT collection_id FROM 'data/curated/collections.parquet'
            )
            """
        )
    )


if __name__ == "__main__":
    main()
