import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, inspect

ROOT = Path(__file__).resolve().parents[1]
SQLITE_PATH = ROOT / "data" / "football.db"


def get_engine(url=None):
    """PostgreSQL when DATABASE_URL is set, local SQLite file otherwise."""
    url = url or os.getenv("DATABASE_URL") or f"sqlite:///{SQLITE_PATH}"
    return create_engine(url)


def write_tables(tables, engine):
    """Write {table_name: DataFrame} to the database, replacing existing tables."""
    method = "multi" if engine.dialect.name == "postgresql" else None
    for name, df in tables.items():
        df.to_sql(name, engine, if_exists="replace", index=False, chunksize=2000, method=method)


def has_table(engine, name):
    return inspect(engine).has_table(name)


def read_matches(engine):
    df = pd.read_sql_table("matches", engine)
    df["date"] = pd.to_datetime(df["date"])
    df["neutral"] = df["neutral"].astype(bool)
    return df
