"""
Central configuration for the movie recommender pipeline.
"""
from pathlib import Path

ROOT       = Path(__file__).parent
DATA_RAW   = ROOT / "data" / "raw"
MODEL_DIR  = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

for _d in [MODEL_DIR, OUTPUT_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ── Dataset paths (MovieLens ml-latest-small — 100k ratings, committed to git) ─
MOVIES_FILE  = DATA_RAW / "movies.csv"
RATINGS_FILE = DATA_RAW / "ratings.csv"
LINKS_FILE   = DATA_RAW / "links.csv"
TAGS_FILE    = DATA_RAW / "tags.csv"

# ── Spark ────────────────────────────────────────────────────────────────────
SPARK_APP_NAME       = "movie-recommender-system"
SPARK_MASTER         = "local[*]"
SPARK_SHUFFLE_PARTS  = 8   # small dataset — default 200 partitions is overkill

# ── Modelling ────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE    = 0.20

ALS_PARAM_GRID = dict(
    rank      = [10, 15, 20, 25],
    regParam  = [0.1, 0.01, 0.001],
    maxIter   = [10],
    alpha     = [1.0],
)

ALS_DEFAULT_PARAMS = dict(
    rank              = 15,
    maxIter           = 10,
    regParam          = 0.1,
    userCol           = "userId",
    itemCol           = "movieId",
    ratingCol         = "rating",
    coldStartStrategy = "drop",
    nonnegative       = False,
    seed              = RANDOM_STATE,
)

TOP_K_RECOMMEND = 15
TOP_K_SIMILAR   = 10
