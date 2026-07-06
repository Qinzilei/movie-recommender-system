"""
Downloads the MovieLens ml-latest-small dataset (100k ratings, ~1 MB zipped)
into data/raw/. Only needed if data/raw/ratings.csv is missing — the sample
is small enough that it's committed directly to this repo.
Run:  python scripts/download_data.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import shutil
import zipfile
import urllib.request
from pathlib import Path

from config import DATA_RAW

ML_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def main():
    if (DATA_RAW / "ratings.csv").exists():
        print("Dataset already present in data/raw/ — skipping download.")
        return

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_RAW / "ml-latest-small.zip"

    print(f"Downloading {ML_URL} ...")
    urllib.request.urlretrieve(ML_URL, zip_path)

    print("Extracting...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(DATA_RAW)

    extracted_dir = DATA_RAW / "ml-latest-small"
    for csv_file in extracted_dir.glob("*.csv"):
        shutil.move(str(csv_file), str(DATA_RAW / csv_file.name))
    shutil.move(str(extracted_dir / "README.txt"), str(DATA_RAW / "movielens_README.txt"))

    shutil.rmtree(extracted_dir)
    zip_path.unlink()
    print(f"Done. Data ready in {DATA_RAW}")


if __name__ == "__main__":
    main()
