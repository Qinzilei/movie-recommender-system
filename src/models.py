"""
ALS collaborative filtering model and item-similarity helpers.

The core algorithm is Alternating Least Squares (ALS) matrix factorization:
the sparse user-movie rating matrix is decomposed into a user-factor matrix
and an item-factor matrix of `rank` latent dimensions each. Predicted ratings
are the dot product of the corresponding user and item factor vectors.

Two similarity metrics are provided for "movies similar to X" queries built
directly on the learned item factors:
  - Euclidean distance — sensitive to factor magnitude (popularity/strength)
  - Cosine similarity   — direction only, ignores magnitude
"""

import numpy as np
import pandas as pd
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.recommendation import ALS
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder


class ALSRecommender:
    """
    Thin wrapper around pyspark.ml.recommendation.ALS that adds cross-validated
    hyperparameter search and top-K recommendation / similarity utilities.

    Parameters
    ----------
    default_params : dict
        Constructor kwargs forwarded to pyspark's ALS (userCol, itemCol, ratingCol, ...).
    """

    def __init__(self, default_params: dict):
        self.default_params = default_params
        self.model = None
        self.cv_results_ = None

    def cross_validate(self, training_df, param_grid: dict, n_folds: int = 3):
        """
        Grid search over ALS hyperparameters with k-fold cross-validation,
        selecting the model that minimises RMSE.

        Parameters
        ----------
        training_df : pyspark.sql.DataFrame
            Training set with userCol/itemCol/ratingCol columns.
        param_grid : dict
            e.g. {"rank": [10, 15, 20], "regParam": [0.1, 0.01], "maxIter": [10]}.
        n_folds : int
            Number of CV folds.

        Returns
        -------
        self
        """
        als = ALS(coldStartStrategy=self.default_params.get("coldStartStrategy", "drop"),
                  userCol=self.default_params["userCol"],
                  itemCol=self.default_params["itemCol"],
                  ratingCol=self.default_params["ratingCol"],
                  nonnegative=self.default_params.get("nonnegative", False),
                  seed=self.default_params.get("seed", 42))

        builder = ParamGridBuilder()
        for k, values in param_grid.items():
            builder = builder.addGrid(getattr(als, k), values)
        grid = builder.build()

        evaluator = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction")

        cv = CrossValidator(estimator=als, estimatorParamMaps=grid, evaluator=evaluator,
                            numFolds=n_folds, seed=self.default_params.get("seed", 42))
        cv_model = cv.fit(training_df)

        self.model = cv_model.bestModel
        self.cv_results_ = self._collect_cv_results(grid, cv_model.avgMetrics)
        return self

    def fit(self, training_df):
        """Fit ALS once with `default_params` (no hyperparameter search)."""
        als = ALS(**self.default_params)
        self.model = als.fit(training_df)
        return self

    @staticmethod
    def _collect_cv_results(grid, avg_metrics) -> pd.DataFrame:
        rows = []
        for params, rmse in zip(grid, avg_metrics):
            row = {p.name: v for p, v in params.items()}
            row["rmse"] = rmse
            rows.append(row)
        return pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)

    def evaluate(self, test_df) -> float:
        """Return RMSE of the fitted model on a held-out test set."""
        evaluator = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction")
        predictions = self.model.transform(test_df)
        return evaluator.evaluate(predictions)

    def recommend_for_user(self, user_id: int, movies_df, k: int = 15) -> pd.DataFrame:
        """
        Top-K movie recommendations for a single user, joined with movie titles.

        Parameters
        ----------
        user_id : int
        movies_df : pyspark.sql.DataFrame
            The `movies` table (movieId, title, genres) for the title join.
        k : int
        """
        all_recs = self.model.recommendForAllUsers(k)
        user_recs = all_recs.where(all_recs.userId == user_id).toPandas()
        if user_recs.shape[0] == 0:
            raise ValueError(f"No user with id {user_id} found in the training data.")

        recs = pd.DataFrame(user_recs["recommendations"][0])
        recs.columns = ["movieId", "predicted_rating"]
        movies_pd = movies_df.select("movieId", "title", "genres").toPandas()
        movies_pd["movieId"] = movies_pd["movieId"].astype(int)
        return recs.merge(movies_pd, on="movieId").sort_values("predicted_rating", ascending=False)

    def _item_factors_pandas(self) -> pd.DataFrame:
        factors = self.model.itemFactors.toPandas()
        feature_cols = [f"f{i}" for i in range(len(factors["features"].iloc[0]))]
        expanded = pd.DataFrame(factors["features"].tolist(), columns=feature_cols)
        expanded.insert(0, "movieId", factors["id"])
        return expanded

    def similar_movies(self, movie_id: int, k: int = 10, method: str = "cosine") -> pd.DataFrame:
        """
        Find the K movies most similar to `movie_id` using the learned ALS
        item-factor vectors.

        Parameters
        ----------
        movie_id : int
        k : int
        method : {"cosine", "euclidean"}
            "cosine"    — direction-only similarity (default, recommended)
            "euclidean" — distance in factor space (sensitive to magnitude)
        """
        factors = self._item_factors_pandas()
        feature_cols = [c for c in factors.columns if c != "movieId"]

        target = factors[factors["movieId"] == movie_id]
        if target.empty:
            raise ValueError(f"No movie with id {movie_id} found in the item factors.")
        target_vec = target[feature_cols].values[0]

        others = factors[factors["movieId"] != movie_id].copy()
        other_vecs = others[feature_cols].values

        if method == "euclidean":
            dist = np.linalg.norm(other_vecs - target_vec, axis=1)
            others["score"] = dist
            others = others.sort_values("score", ascending=True)
        elif method == "cosine":
            denom = (np.linalg.norm(other_vecs, axis=1) * np.linalg.norm(target_vec))
            cos_sim = (other_vecs @ target_vec) / np.where(denom == 0, 1e-9, denom)
            others["score"] = cos_sim
            others = others.sort_values("score", ascending=False)
        else:
            raise ValueError("method must be 'cosine' or 'euclidean'")

        return others[["movieId", "score"]].head(k).reset_index(drop=True)
