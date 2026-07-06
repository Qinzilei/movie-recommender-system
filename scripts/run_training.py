"""
End-to-end pipeline: download data (if needed) -> train ALS with CV -> evaluate
and generate all output plots/tables in one command.
Run:  python scripts/run_training.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import runpy


def main():
    runpy.run_module("scripts.download_data", run_name="__main__")
    runpy.run_module("src.train", run_name="__main__")
    runpy.run_module("src.evaluate", run_name="__main__")


if __name__ == "__main__":
    main()
