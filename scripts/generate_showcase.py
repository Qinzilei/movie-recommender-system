"""
Generate a poster-grid showcase image for the README: a sample user's
highest-rated movies alongside the ALS model's top recommendations for them,
with real posters fetched from The Movie Database (TMDB).

Recommendations are computed directly from the saved ALS factor matrices
(user_vector · item_vector), so this does NOT require Spark/Java — only the
trained model in models/als_movie_recommender/.

Requires a free TMDB API key:
    export TMDB_API_KEY=xxxxxxxx
    python scripts/generate_showcase.py --user 59

Output: outputs/recommendation_showcase.png
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import glob
import io
import json
import time
import argparse
import urllib.request

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from config import RATINGS_FILE, MOVIES_FILE, LINKS_FILE, MODEL_DIR, OUTPUT_DIR

TMDB_API = "https://api.themoviedb.org/3/movie/{tmdb_id}?api_key={key}"
POSTER_CDN = "https://image.tmdb.org/t/p/w300{path}"
N_TOP_RATED = 5
N_RECOMMEND = 5


def load_factors():
    """Read the saved ALS user/item factor matrices into numpy arrays."""
    uf = pd.concat([pd.read_parquet(f)
                    for f in glob.glob(str(MODEL_DIR / "als_movie_recommender/userFactors/*.parquet"))])
    itf = pd.concat([pd.read_parquet(f)
                     for f in glob.glob(str(MODEL_DIR / "als_movie_recommender/itemFactors/*.parquet"))])
    user_factors = {int(r.id): np.asarray(r.features) for r in uf.itertuples()}
    item_ids = itf["id"].astype(int).values
    item_matrix = np.vstack(itf["features"].values)
    return user_factors, item_ids, item_matrix


def recommend(user_id, user_factors, item_ids, item_matrix, rated_ids, k):
    """Top-K unseen movies by predicted rating = user_vec · item_vec."""
    if user_id not in user_factors:
        raise ValueError(f"User {user_id} not found in the trained model.")
    scores = item_matrix @ user_factors[user_id]
    order = np.argsort(scores)[::-1]
    recs = []
    for idx in order:
        mid = int(item_ids[idx])
        if mid in rated_ids:
            continue
        recs.append((mid, float(scores[idx])))
        if len(recs) == k:
            break
    return recs


def fetch_poster(tmdb_id, api_key):
    """Return an RGB image array for a movie's TMDB poster, or None on failure."""
    if pd.isna(tmdb_id):
        return None
    try:
        url = TMDB_API.format(tmdb_id=int(tmdb_id), key=api_key)
        with urllib.request.urlopen(url, timeout=15) as resp:
            meta = json.loads(resp.read().decode())
        path = meta.get("poster_path")
        if not path:
            return None
        with urllib.request.urlopen(POSTER_CDN.format(path=path), timeout=15) as resp:
            return mpimg.imread(io.BytesIO(resp.read()), format="jpg")
    except Exception as exc:
        print(f"  poster fetch failed for tmdbId={tmdb_id}: {exc}")
        return None


def draw_row(fig, gs_row, movies, api_key, score_prefix=""):
    """Render one row of poster cards into the given list of axes."""
    axes = gs_row
    for ax, movie in zip(axes, movies):
        poster = fetch_poster(movie["tmdbId"], api_key)
        time.sleep(0.15)  # be gentle with the TMDB rate limit
        if poster is not None:
            ax.imshow(poster)
        else:
            ax.set_facecolor("#20232a")
            ax.text(0.5, 0.5, "poster\nunavailable", ha="center", va="center",
                    color="#888", fontsize=9, transform=ax.transAxes)
        title = movie["title"]
        if len(title) > 34:
            title = title[:31] + "..."
        subtitle = f"{score_prefix} {movie['score']:.2f}".strip()
        ax.set_title(title, fontsize=9, fontweight="bold", pad=4)
        ax.set_xlabel(subtitle, fontsize=10, color="#E91E63", fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#dddddd")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", type=int, default=59, help="MovieLens userId to showcase")
    args = parser.parse_args()

    api_key = os.environ.get("TMDB_API_KEY")
    if not api_key:
        sys.exit("Set TMDB_API_KEY environment variable (free key from themoviedb.org).")

    ratings = pd.read_csv(RATINGS_FILE)
    movies = pd.read_csv(MOVIES_FILE)
    links = pd.read_csv(LINKS_FILE)[["movieId", "tmdbId"]]
    meta = movies.merge(links, on="movieId")

    user_ratings = ratings[ratings.userId == args.user]
    rated_ids = set(user_ratings.movieId)

    # Top-rated: highest rating, ties broken by how many users rated it (popularity/recognisability)
    pop = ratings.groupby("movieId").size().rename("pop")
    top_rated = (user_ratings.merge(pop, on="movieId")
                 .sort_values(["rating", "pop"], ascending=False)
                 .head(N_TOP_RATED)
                 .merge(meta, on="movieId"))
    top_rated_rows = [{"title": r.title, "tmdbId": r.tmdbId, "score": r.rating}
                      for r in top_rated.itertuples()]

    user_factors, item_ids, item_matrix = load_factors()
    recs = recommend(args.user, user_factors, item_ids, item_matrix, rated_ids, N_RECOMMEND)
    rec_meta = meta.set_index("movieId")
    rec_rows = [{"title": rec_meta.loc[mid, "title"], "tmdbId": rec_meta.loc[mid, "tmdbId"], "score": score}
                for mid, score in recs]

    # ── Compose figure: two rows of 5 poster cards ────────────────────────
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, N_TOP_RATED, hspace=0.55, wspace=0.15,
                          top=0.88, bottom=0.05, left=0.03, right=0.97)
    fig.suptitle(f"Movie Recommendations for User {args.user}",
                 fontsize=18, fontweight="bold", y=0.97)

    row1 = [fig.add_subplot(gs[0, i]) for i in range(N_TOP_RATED)]
    row2 = [fig.add_subplot(gs[1, i]) for i in range(N_RECOMMEND)]

    fig.text(0.03, 0.905, "Movies this user rated highly", fontsize=13,
             fontweight="bold", color="#333")
    fig.text(0.03, 0.475, "Top ALS recommendations (unseen movies, by predicted rating)",
             fontsize=13, fontweight="bold", color="#333")

    print(f"Fetching posters for user {args.user}...")
    draw_row(fig, row1, top_rated_rows, api_key, score_prefix="Rated")
    draw_row(fig, row2, rec_rows, api_key, score_prefix="Predicted")

    out = OUTPUT_DIR / "recommendation_showcase.png"
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
