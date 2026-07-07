# Movie Recommender System

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![PySpark](https://img.shields.io/badge/PySpark-3.5-orange?logo=apachespark)
![License](https://img.shields.io/badge/License-MIT-lightgrey)
![Algorithm](https://img.shields.io/badge/Algorithm-ALS%20Matrix%20Factorization-purple)

An end-to-end movie recommendation pipeline built on the **MovieLens ml-latest-small dataset (100,836 ratings, 610 users, 9,742 movies, 98.3% sparse)**, using **Alternating Least Squares (ALS)** collaborative filtering in Spark ML. Covers cross-validated hyperparameter search, held-out RMSE evaluation, top-K recommendation generation, and item-similarity lookups (cosine + Euclidean) directly from the learned latent factors.

---

## Example: Recommendations for a User

Given the movies **user 59** rated 5 stars (top row), the trained ALS model recommends the unseen movies it predicts they'll rate highest (bottom row) — the model picks up on a taste for dark, serious classic cinema and surfaces arthouse titles like *8½*, *Midnight Cowboy*, and *Jules and Jim*.

![Recommendation Showcase](outputs/recommendation_showcase.png)

> Regenerate for any user with `TMDB_API_KEY=... python scripts/generate_showcase.py --user <id>`. Recommendations are computed directly from the saved ALS factor matrices (`user_vector · item_vector`); posters come from [TMDB](https://www.themoviedb.org/).

---

## Data Source

| Dataset | Source | Size | License |
|---------|--------|------|---------|
| **MovieLens ml-latest-small** | [GroupLens Research](https://grouplens.org/datasets/movielens/latest/) · F. Maxwell Harper and Joseph A. Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS 2015 | 100,836 ratings · 610 users · 9,742 movies (~1 MB zipped) | Free for research/education, see [GroupLens terms](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html) |

The dataset is small enough to commit directly — `data/raw/{movies,ratings,links,tags}.csv` ship with this repo. Run `python scripts/download_data.py` to re-fetch it if needed.

---

## Architecture

```
Raw Ratings (100,836 rows · userId, movieId, rating, timestamp)
        │
        ▼
┌─────────────────────────────────────────────────────┐
│           Spark SQL / OLAP Exploration                │
│  • User/movie counts, rating sparsity (98.3%)         │
│  • Genre breakdown, unrated-movie coverage            │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│         ALS Matrix Factorization (Spark ML)           │
│   Ratings matrix R (users × movies) ≈ U · Vᵀ          │
│   U: user latent factors   V: movie latent factors    │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│      Cross-Validated Hyperparameter Search            │
│   Grid: rank ∈ {10,15,20,25} × regParam ∈ {.1,.01,.001}│
│   3-fold CV, minimise RMSE                            │
└──────────────────────┬──────────────────────────────┘
                       │
           ┌───────────┴────────────┐
           ▼                        ▼
┌───────────────────────┐  ┌───────────────────────────┐
│ Top-K Recommendations  │  │   Similar-Movie Lookup     │
│ recommendForAllUsers() │  │  cosine / euclidean over   │
│  → highest predicted   │  │  the item-factor matrix    │
│    rating, unseen movies│  │                            │
└───────────────────────┘  └───────────────────────────┘
```

---

## Key Results

3-fold cross-validated grid search over `rank × regParam` (80/20 train/test split, 80,578 / 20,258 ratings):

| Rank | regParam | maxIter | CV RMSE |
|------|----------|---------|---------|
| **25** | **0.1** | **10** | **0.9255** |
| 20 | 0.1 | 10 | 0.9285 |
| 15 | 0.1 | 10 | 0.9318 |
| 10 | 0.1 | 10 | 0.9322 |
| 10 | 0.01 | 10 | 1.2676 |

**Best model: rank=25, regParam=0.1, maxIter=10 → held-out test RMSE = 0.8802** (on a 0.5–5.0 rating scale).

> Low `regParam` (0.01, 0.001) combined with higher rank causes severe overfitting — RMSE blows up past 1.2. Regularization strength dominates model quality far more than the number of latent factors; see `outputs/rmse_vs_rank.png` for the isolated rank effect at the best regParam.

### Visualizations

| | |
|---|---|
| ![Ratings Distribution](outputs/ratings_distribution.png) | ![Genre Breakdown](outputs/genre_breakdown.png) |
| ![RMSE vs Rank](outputs/rmse_vs_rank.png) | |

### Example: Movies Similar to *Forrest Gump (1994)* (cosine similarity on item factors)

| Rank | Movie | Cosine Similarity |
|------|-------|-------------------|
| 1 | Shawshank Redemption, The (1994) | 0.954 |
| 2 | Catch Me If You Can (2002) | 0.950 |
| 3 | Made in America (1993) | 0.943 |
| 4 | Prestige, The (2006) | 0.938 |
| 5 | Beautiful Mind, A (2001) | 0.937 |

Full tables (top 15 recommendations for a sample user, top 10 similar movies by both metrics) are in `outputs/*.csv`.

---

## Project Structure

```
movie-recommender-system/
├── config.py                            # Paths, Spark config, ALS hyperparameters
├── requirements.txt
├── README.md
│
├── data/raw/
│   ├── movies.csv, ratings.csv, links.csv, tags.csv   ✓ committed (~2.7 MB)
│
├── src/
│   ├── data_prep.py       # SparkSession setup, data loading, OLAP queries
│   ├── models.py          # ALSRecommender: CV search, recommend, similarity
│   ├── train.py           # Training entry point (CV + save model)
│   └── evaluate.py        # RMSE report, plots, recommendation examples
│
├── scripts/
│   ├── download_data.py          # Fetches MovieLens if data/raw/ is empty
│   └── run_training.py           # Full pipeline: download → train → evaluate
│
├── models/
│   └── als_movie_recommender/    # Saved Spark ALS model (user/item factors)
│
├── outputs/
│   ├── ratings_distribution.png
│   ├── genre_breakdown.png
│   ├── rmse_vs_rank.png
│   ├── cv_results.csv
│   ├── metrics.json
│   ├── recommendations_user_*.csv
│   └── similar_to_*_{cosine,euclidean}.csv
│
└── notebooks/
    └── movie_recommender_demo.ipynb    # Full walkthrough, executed end-to-end
```

---

## Quickstart

```bash
git clone https://github.com/Qinzilei/movie-recommender-system
cd movie-recommender-system
pip install -r requirements.txt

# Requires a local JRE (Java 8/11/17) for Spark — install via https://adoptium.net if needed
python scripts/run_training.py
```

This downloads the dataset (if missing), runs the cross-validated ALS training, and regenerates every plot and table in `outputs/`.

To explore interactively:

```bash
jupyter notebook notebooks/movie_recommender_demo.ipynb
```

---

## Skills Demonstrated

`Collaborative Filtering (ALS)` · `Matrix Factorization` · `PySpark / Spark ML` · `Spark SQL` · `Cross-Validated Hyperparameter Search` · `Cosine & Euclidean Similarity` · `Pandas / NumPy` · `Matplotlib`

---

## Acknowledgements

- Dataset: [MovieLens](https://grouplens.org/datasets/movielens/latest/) by GroupLens Research, University of Minnesota.
- Project structure and README format follow the conventions of a companion project, [fraud-detection-pipeline](https://github.com/Qinzilei/fraud-detection-pipeline).
- The ALS/Spark SQL approach was originally prototyped in a coursework notebook and restructured here into a reproducible pipeline; [hu-guanwei/Movie-Recommender](https://github.com/hu-guanwei/Movie-Recommender) (PySpark + Elasticsearch movie recommender) served as an additional reference point for framing a Spark-based recommender as a portfolio project.
