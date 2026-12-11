"""Load cleaned matches, features and the extra Kaggle tables into the database.

Uses DATABASE_URL (PostgreSQL in docker compose), or data/football.db (SQLite) if unset.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.db import get_engine, has_table, write_tables  # noqa: E402
from src.features import build_features  # noqa: E402
from src.preprocessing import PROCESSED_DIR, RAW_DIR, harmonize_team_names, load_clean_matches  # noqa: E402


def wait_for(engine, retries=30):
    for _ in range(retries):
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return
        except OperationalError:
            time.sleep(2)
    raise RuntimeError("database not reachable")


def main(force=False):
    engine = get_engine()
    wait_for(engine)
    if has_table(engine, "matches") and not force:
        print("tables déjà présentes, rien à faire (--force pour recharger)")
        return

    matches = load_clean_matches()
    features_path = PROCESSED_DIR / "features.csv"
    if features_path.exists():
        features = pd.read_csv(features_path, parse_dates=["date"])
    else:
        features = build_features(matches)

    former = pd.read_csv(RAW_DIR / "former_names.csv")
    extra = {}
    for name in ["goalscorers", "shootouts"]:
        df = pd.read_csv(RAW_DIR / f"{name}.csv", parse_dates=["date"])
        extra[name] = harmonize_team_names(df, former, columns=[c for c in ["home_team", "away_team", "team", "winner"] if c in df])

    matches = matches.reset_index(names="match_id")
    features = features.reset_index(names="match_id")
    upcoming = pd.read_csv(PROCESSED_DIR / "upcoming_matches.csv", parse_dates=["date"])

    write_tables({"matches": matches, "features": features, "upcoming_matches": upcoming, **extra}, engine)
    with engine.begin() as conn:
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_matches_date ON matches (date)"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_matches_home ON matches (home_team)"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_matches_away ON matches (away_team)"))
    print(f"{engine.url.render_as_string(hide_password=True)} : {len(matches)} matchs, {len(features)} lignes de features")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="recharge les tables même si elles existent")
    main(parser.parse_args().force)
