"""
ALS model training with cross-validated hyperparameter search.
Run:  python src/train.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import json

from config import (
    MODEL_DIR, OUTPUT_DIR, TEST_SIZE, RANDOM_STATE,
    ALS_PARAM_GRID, ALS_DEFAULT_PARAMS,
)
from src.data_prep import get_spark, load_movielens
from src.models import ALSRecommender


def main():
    print("=" * 50)
    print("  Movie Recommender — ALS Training Pipeline")
    print("=" * 50)

    spark = get_spark()
    tables = load_movielens(spark)
    ratings_df = tables["ratings"].select("userId", "movieId", "rating")

    training, test = ratings_df.randomSplit([1 - TEST_SIZE, TEST_SIZE], seed=RANDOM_STATE)
    print(f"\nTrain: {training.count():,} ratings | Test: {test.count():,} ratings")

    print("\nCross-validating ALS hyperparameters (rank x regParam grid)...")
    recommender = ALSRecommender(ALS_DEFAULT_PARAMS)
    recommender.cross_validate(training, ALS_PARAM_GRID, n_folds=3)

    print("\nCV results (top 5 by RMSE):")
    print(recommender.cv_results_.head(5).to_string(index=False))

    test_rmse = recommender.evaluate(test)
    print(f"\nHeld-out test RMSE: {test_rmse:.4f}")

    best_params = recommender.cv_results_.iloc[0].to_dict()
    print(f"Best params: rank={int(best_params['rank'])}, "
          f"regParam={best_params['regParam']}, maxIter={int(best_params['maxIter'])}")

    # Save model (Spark ML models are saved as a directory of parquet/metadata)
    model_path = MODEL_DIR / "als_movie_recommender"
    recommender.model.write().overwrite().save(str(model_path))
    print(f"\nModel saved: {model_path}")

    # Save CV results + metrics for the evaluation/report step
    recommender.cv_results_.to_csv(OUTPUT_DIR / "cv_results.csv", index=False)
    metrics = {
        "test_rmse": test_rmse,
        "best_rank": int(best_params["rank"]),
        "best_regParam": best_params["regParam"],
        "best_maxIter": int(best_params["maxIter"]),
        "n_train_ratings": training.count(),
        "n_test_ratings": test.count(),
    }
    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved: {OUTPUT_DIR / 'metrics.json'}")
    print("\nRun `python src/evaluate.py` to generate plots and recommendation examples.")

    spark.stop()


if __name__ == "__main__":
    main()
