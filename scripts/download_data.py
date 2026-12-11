"""Download the Kaggle dataset into data/raw/.

Needs Kaggle credentials (~/.kaggle/access_token, ~/.kaggle/kaggle.json or KAGGLE_API_TOKEN).
"""
import shutil
from pathlib import Path

import kagglehub

DATASET = "martj42/international-football-results-from-1872-to-2017"
FILES = ["results.csv", "goalscorers.csv", "shootouts.csv", "former_names.csv"]
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def main():
    src = Path(kagglehub.dataset_download(DATASET, force_download=True))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copy(src / name, RAW_DIR / name)
        print(f"{name} -> {RAW_DIR / name}")


if __name__ == "__main__":
    main()
