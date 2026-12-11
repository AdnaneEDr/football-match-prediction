from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

RESULT_LABELS = ["H", "D", "A"]


def load_raw(raw_dir=RAW_DIR):
    """Load the four Kaggle CSV files into a dict of DataFrames."""
    raw_dir = Path(raw_dir)
    return {
        name: pd.read_csv(raw_dir / f"{name}.csv")
        for name in ["results", "goalscorers", "shootouts", "former_names"]
    }


def fix_types(df):
    """Cast date to datetime, neutral to bool and scores to nullable integers."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["neutral"].dtype != bool:
        df["neutral"] = df["neutral"].astype(str).str.upper().map({"TRUE": True, "FALSE": False})
    for col in ["home_score", "away_score"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    for col in ["home_team", "away_team", "tournament", "city", "country"]:
        df[col] = df[col].astype("string").str.strip()
    return df


def harmonize_team_names(df, former_names, columns=("home_team", "away_team", "country")):
    """Replace former team names by the current one, only inside the validity period.

    A former name is mapped only when the match date falls between start_date and
    end_date of that name, so a name reused later by another federation stays untouched.
    """
    df = df.copy()
    fn = former_names.copy()
    fn["start_date"] = pd.to_datetime(fn["start_date"])
    fn["end_date"] = pd.to_datetime(fn["end_date"])
    for _, row in fn.iterrows():
        in_period = df["date"].between(row["start_date"], row["end_date"])
        for col in columns:
            mask = in_period & (df[col] == row["former"])
            df.loc[mask, col] = row["current"]
    return df


def add_target_columns(df):
    """Add result (H/D/A), total_goals and goal_diff for played matches."""
    df = df.copy()
    diff = df["home_score"] - df["away_score"]
    df["goal_diff"] = diff
    df["total_goals"] = df["home_score"] + df["away_score"]
    result = pd.Series(pd.NA, index=df.index, dtype="string")
    result[diff > 0] = "H"
    result[diff == 0] = "D"
    result[diff < 0] = "A"
    df["result"] = result
    return df


def flag_score_outliers(df, k=3.0):
    """Flag extreme scorelines with an IQR rule on total_goals (Q3 + k * IQR).

    Rows are flagged, not removed: these scores really happened (e.g. Australia 31-0
    American Samoa in 2001). Only impossible values (negative scores) are invalid.
    """
    df = df.copy()
    q1, q3 = df["total_goals"].quantile([0.25, 0.75])
    threshold = q3 + k * (q3 - q1)
    df["is_extreme_score"] = (df["total_goals"] > threshold).fillna(False).astype(bool)
    df.attrs["outlier_threshold"] = float(threshold)
    return df


def clean_results(results, former_names):
    """Full cleaning of results.csv.

    Returns (played, upcoming, report) where upcoming holds matches without a score.
    """
    report = {"raw_rows": len(results)}
    df = fix_types(results)

    report["missing_values"] = df.isna().sum().to_dict()
    df = df.dropna(subset=["date", "home_team", "away_team"])

    report["exact_duplicates"] = int(df.duplicated().sum())
    df = df.drop_duplicates()

    # same fixture twice on the same day with different scores: impossible to know which is right
    key = ["date", "home_team", "away_team"]
    ambiguous = df.duplicated(key, keep=False) & df["home_score"].notna()
    report["ambiguous_duplicates"] = int(ambiguous.sum())
    df = df[~ambiguous]

    invalid = (df["home_score"] < 0) | (df["away_score"] < 0) | (df["home_team"] == df["away_team"])
    report["invalid_rows"] = int(invalid.fillna(False).sum())
    df = df[~invalid.fillna(False)]

    df = harmonize_team_names(df, former_names)
    df = add_target_columns(df)

    has_score = df["home_score"].notna() & df["away_score"].notna()
    upcoming = df[~has_score].drop(columns=["goal_diff", "total_goals", "result"]).reset_index(drop=True)
    played = df[has_score].copy()
    played["home_score"] = played["home_score"].astype(int)
    played["away_score"] = played["away_score"].astype(int)
    played["goal_diff"] = played["goal_diff"].astype(int)
    played["total_goals"] = played["total_goals"].astype(int)
    played["result"] = played["result"].astype(str)
    played = flag_score_outliers(played)
    report["outlier_threshold"] = played.attrs.get("outlier_threshold")
    report["extreme_scores"] = int(played["is_extreme_score"].sum())

    played = played.sort_values(["date", "home_team"], kind="mergesort").reset_index(drop=True)
    report["played_rows"] = len(played)
    report["upcoming_rows"] = len(upcoming)
    return played, upcoming, report


def save_processed(played, upcoming, out_dir=PROCESSED_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    played.to_csv(out_dir / "matches_clean.csv", index=False)
    upcoming.to_csv(out_dir / "upcoming_matches.csv", index=False)


def load_clean_matches(path=PROCESSED_DIR / "matches_clean.csv"):
    """Read the cleaned matches with the right dtypes."""
    df = pd.read_csv(path, parse_dates=["date"])
    df["neutral"] = df["neutral"].astype(bool)
    return df


def team_long_format(df):
    """One row per (match, team) with goals for/against and the outcome from the team's view."""
    home = pd.DataFrame({
        "date": df["date"], "team": df["home_team"], "opponent": df["away_team"],
        "goals_for": df["home_score"], "goals_against": df["away_score"],
        "tournament": df["tournament"], "neutral": df["neutral"], "venue": np.where(df["neutral"], "neutre", "domicile"),
    })
    away = pd.DataFrame({
        "date": df["date"], "team": df["away_team"], "opponent": df["home_team"],
        "goals_for": df["away_score"], "goals_against": df["home_score"],
        "tournament": df["tournament"], "neutral": df["neutral"], "venue": np.where(df["neutral"], "neutre", "extérieur"),
    })
    long = pd.concat([home, away], ignore_index=True)
    long["outcome"] = np.select(
        [long["goals_for"] > long["goals_against"], long["goals_for"] == long["goals_against"]],
        ["V", "N"], default="D",
    )
    return long.sort_values("date", kind="mergesort").reset_index(drop=True)
