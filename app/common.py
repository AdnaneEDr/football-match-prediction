import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import load_clean_matches, team_long_format  # noqa: E402

COLORS = {"V": "#2a9d8f", "N": "#8d99ae", "D": "#e76f51"}
OUTCOME_LABELS = {"V": "Victoires", "N": "Nuls", "D": "Défaites"}
TEAM_PALETTE = ["#264653", "#e9c46a", "#e76f51", "#2a9d8f", "#6d597a"]

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
div[data-testid="stMetric"] {background: #f6f8fa; border: 1px solid #e3e7ec; border-radius: 8px; padding: 0.6rem 0.9rem;}
div[data-testid="stMetricLabel"] p {font-size: 0.85rem; color: #4a5568;}
</style>
"""


@st.cache_data(show_spinner="Chargement des matchs...")
def load_matches():
    if os.getenv("DATABASE_URL"):
        from src.db import get_engine, read_matches
        return read_matches(get_engine())
    return load_clean_matches()


@st.cache_data
def load_long():
    return team_long_format(load_matches())


def team_list():
    long = load_long()
    counts = long["team"].value_counts()
    return sorted(counts.index), counts


def filter_long(long, years, tournaments):
    mask = long["date"].dt.year.between(*years)
    if tournaments:
        mask &= long["tournament"].isin(tournaments)
    return long[mask]


def summary(games):
    n = len(games)
    wins, draws, losses = (games["outcome"] == "V").sum(), (games["outcome"] == "N").sum(), (games["outcome"] == "D").sum()
    return {
        "Matchs": n,
        "Victoires": int(wins),
        "Nuls": int(draws),
        "Défaites": int(losses),
        "% victoires": wins / n * 100 if n else 0.0,
        "Buts marqués": int(games["goals_for"].sum()),
        "Buts encaissés": int(games["goals_against"].sum()),
        "Buts marqués / match": games["goals_for"].mean() if n else 0.0,
        "Buts encaissés / match": games["goals_against"].mean() if n else 0.0,
    }


def period_filters(long, key, default_start=1990):
    years_min, years_max = int(long["date"].dt.year.min()), int(long["date"].dt.year.max())
    c1, c2 = st.columns([1, 2])
    with c1:
        years = st.slider("Période", years_min, years_max, (max(default_start, years_min), years_max), key=f"{key}_years")
    with c2:
        top = long["tournament"].value_counts().index.tolist()
        tournaments = st.multiselect("Compétitions", top, key=f"{key}_tournaments", placeholder="Toutes les compétitions")
    return years, tournaments


def fmt_float(x, digits=2):
    return f"{x:.{digits}f}".replace(".", ",")


def fmt_int(n):
    return f"{n:,}".replace(",", " ")


def to_period(dates, freq):
    return pd.to_datetime(dates).dt.to_period(freq).dt.to_timestamp()
