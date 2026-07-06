"""
Data loading and exploratory OLAP queries for the MovieLens dataset.
Run standalone:  python src/data_prep.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from pyspark.sql import SparkSession
from pyspark.sql.types import IntegerType, FloatType

from config import (
    MOVIES_FILE, RATINGS_FILE, LINKS_FILE, TAGS_FILE,
    SPARK_APP_NAME, SPARK_MASTER, SPARK_SHUFFLE_PARTS,
)


def get_spark() -> SparkSession:
    """Create (or fetch) the local SparkSession used across the pipeline."""
    return (
        SparkSession.builder
        .appName(SPARK_APP_NAME)
        .master(SPARK_MASTER)
        .config("spark.sql.shuffle.partitions", SPARK_SHUFFLE_PARTS)
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )


def load_movielens(spark: SparkSession) -> dict:
    """
    Load the four MovieLens CSVs into Spark DataFrames and register them
    as SQL temp views (movies, ratings, links, tags) for ad-hoc OLAP queries.
    """
    movies_df  = spark.read.load(str(MOVIES_FILE),  format="csv", header=True)
    ratings_df = spark.read.load(str(RATINGS_FILE), format="csv", header=True)
    links_df   = spark.read.load(str(LINKS_FILE),   format="csv", header=True)
    tags_df    = spark.read.load(str(TAGS_FILE),    format="csv", header=True)

    ratings_df = (
        ratings_df
        .withColumn("userId",  ratings_df["userId"].cast(IntegerType()))
        .withColumn("movieId", ratings_df["movieId"].cast(IntegerType()))
        .withColumn("rating",  ratings_df["rating"].cast(FloatType()))
    )

    for name, df in [("movies", movies_df), ("ratings", ratings_df),
                      ("links", links_df), ("tags", tags_df)]:
        df.createOrReplaceTempView(name)

    return {"movies": movies_df, "ratings": ratings_df, "links": links_df, "tags": tags_df}


def dataset_summary(spark: SparkSession) -> dict:
    """
    Basic OLAP stats used to sanity-check the dataset before training:
    user/movie counts, sparsity, and unrated-movie coverage.
    """
    n_users  = spark.sql("SELECT COUNT(DISTINCT userId) AS n FROM ratings").first()["n"]
    n_movies = spark.sql("SELECT COUNT(movieId) AS n FROM movies").first()["n"]
    n_rated  = spark.sql(
        "SELECT COUNT(DISTINCT movieId) AS n FROM ratings"
    ).first()["n"]
    n_ratings = spark.sql("SELECT COUNT(*) AS n FROM ratings").first()["n"]

    summary = {
        "n_users":       n_users,
        "n_movies":      n_movies,
        "n_rated_movies": n_rated,
        "n_unrated_movies": n_movies - n_rated,
        "n_ratings":     n_ratings,
        "sparsity_pct":  100 * (1 - n_ratings / (n_users * n_movies)),
    }
    return summary


def genre_breakdown(spark: SparkSession):
    """
    Movie count per genre (a movie can belong to several genres).

    Note: exploding and grouping in a single statement
    (`SELECT explode(...) AS genre, COUNT(*) ... GROUP BY 1`) silently produces
    duplicate groups for the same genre under Spark's query planner — the
    explode must be materialised as its own view before grouping.
    """
    spark.sql(
        "SELECT explode(split(genres, '[|]')) AS genre FROM movies"
    ).createOrReplaceTempView("exploded_genres")
    return spark.sql(
        "SELECT genre, COUNT(*) AS n_movies FROM exploded_genres "
        "GROUP BY genre ORDER BY n_movies DESC"
    ).toPandas()


def main():
    spark = get_spark()
    load_movielens(spark)

    print("=" * 50)
    print("  MovieLens Dataset Summary")
    print("=" * 50)
    for k, v in dataset_summary(spark).items():
        print(f"  {k:20s}: {v}")

    print("\nTop genres:")
    print(genre_breakdown(spark).head(10).to_string(index=False))

    spark.stop()


if __name__ == "__main__":
    main()
