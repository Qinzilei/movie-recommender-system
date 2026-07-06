"""
Model evaluation: RMSE analysis, ratings/genre distributions, and example
recommendations + similar-movie lookups from the trained ALS model.
Run AFTER training:  python src/evaluate.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import json

import pandas as pd
import matplotlib.pyplot as plt
from pyspark.ml.recommendation import ALSModel

from config import MODEL_DIR, OUTPUT_DIR, ALS_DEFAULT_PARAMS, TOP_K_RECOMMEND, TOP_K_SIMILAR
from src.data_prep import get_spark, load_movielens, dataset_summary, genre_breakdown
from src.models import ALSRecommender


def load_trained_recommender() -> ALSRecommender:
    path = MODEL_DIR / "als_movie_recommender"
    if not path.exists():
        raise FileNotFoundError("No trained model found. Run `python src/train.py` first.")
    recommender = ALSRecommender(ALS_DEFAULT_PARAMS)
    recommender.model = ALSModel.load(str(path))
    return recommender


def plot_ratings_distribution(ratings_pd: pd.DataFrame, output_dir):
    counts = ratings_pd["rating"].value_counts().sort_index()
    plt.figure(figsize=(8, 5))
    plt.bar(counts.index.astype(str), counts.values, color="#3F51B5", width=0.6)
    plt.xlabel("Rating")
    plt.ylabel("Count")
    plt.title("Ratings Distribution")
    plt.tight_layout()
    out = output_dir / "ratings_distribution.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def plot_genre_breakdown(genre_pd: pd.DataFrame, output_dir):
    top = genre_pd.head(15)
    plt.figure(figsize=(9, 6))
    plt.barh(top["genre"][::-1], top["n_movies"][::-1], color="#009688")
    plt.xlabel("Number of Movies")
    plt.title("Movie Count by Genre (Top 15)")
    plt.tight_layout()
    out = output_dir / "genre_breakdown.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def plot_rmse_vs_rank(cv_results: pd.DataFrame, output_dir):
    """
    RMSE vs. rank at the best regParam from the CV grid search.

    Note: averaging RMSE across *all* regParam values (including poorly
    regularised ones) swamps the rank trend — low regParam + high rank causes
    severe overfitting and dominates the mean. Slicing to the best regParam
    isolates the effect of rank on its own.
    """
    best_reg_param = cv_results.loc[cv_results["rmse"].idxmin(), "regParam"]
    sliced = cv_results[cv_results["regParam"] == best_reg_param].sort_values("rank")

    plt.figure(figsize=(8, 5))
    plt.plot(sliced["rank"], sliced["rmse"], marker="o", color="#E91E63")
    plt.xlabel("ALS rank (latent factors)")
    plt.ylabel("CV RMSE")
    plt.title(f"Hyperparameter Sensitivity: RMSE vs. Rank (regParam={best_reg_param})")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out = output_dir / "rmse_vs_rank.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def main():
    spark = get_spark()
    tables = load_movielens(spark)
    ratings_pd = tables["ratings"].toPandas()

    recommender = load_trained_recommender()

    print("Generating dataset visualisations...")
    plot_ratings_distribution(ratings_pd, OUTPUT_DIR)
    plot_genre_breakdown(genre_breakdown(spark), OUTPUT_DIR)

    cv_path = OUTPUT_DIR / "cv_results.csv"
    if cv_path.exists():
        plot_rmse_vs_rank(pd.read_csv(cv_path), OUTPUT_DIR)

    metrics_path = OUTPUT_DIR / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            metrics = json.load(f)
        print(f"\nHeld-out test RMSE: {metrics['test_rmse']:.4f}")

    # ── Example: top-K recommendations for a sample user ──────────────────
    sample_user = int(ratings_pd["userId"].value_counts().index[0])  # most active user
    print(f"\nTop {TOP_K_RECOMMEND} recommendations for user {sample_user}:")
    recs = recommender.recommend_for_user(sample_user, tables["movies"], k=TOP_K_RECOMMEND)
    print(recs[["title", "genres", "predicted_rating"]].to_string(index=False))
    recs.to_csv(OUTPUT_DIR / f"recommendations_user_{sample_user}.csv", index=False)

    # ── Example: movies similar to a popular movie ─────────────────────────
    movies_pd = tables["movies"].toPandas()
    movies_pd["movieId"] = movies_pd["movieId"].astype(int)
    sample_movie_id = int(ratings_pd["movieId"].value_counts().index[0])  # most-rated movie
    sample_title = movies_pd.loc[movies_pd["movieId"] == sample_movie_id, "title"].values[0]

    for method in ["cosine", "euclidean"]:
        print(f"\nMovies similar to '{sample_title}' ({method} similarity):")
        similar = recommender.similar_movies(sample_movie_id, k=TOP_K_SIMILAR, method=method)
        similar = similar.merge(movies_pd[["movieId", "title"]], on="movieId")
        print(similar[["title", "score"]].to_string(index=False))
        similar.to_csv(OUTPUT_DIR / f"similar_to_{sample_movie_id}_{method}.csv", index=False)

    print("\nEvaluation complete. All plots and tables saved to outputs/")
    spark.stop()


if __name__ == "__main__":
    main()
