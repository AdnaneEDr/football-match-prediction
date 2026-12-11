import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_matches(rows):
    df = pd.DataFrame(rows, columns=["date", "home_team", "away_team", "home_score", "away_score",
                                     "tournament", "city", "country", "neutral"])
    df["date"] = pd.to_datetime(df["date"])
    return df


@pytest.fixture
def toy_matches():
    rows = [
        ("2020-01-01", "A", "B", 2, 0, "Friendly", "x", "A", False),
        ("2020-01-05", "B", "C", 1, 1, "Friendly", "x", "B", False),
        ("2020-02-01", "C", "A", 0, 3, "FIFA World Cup qualification", "x", "C", False),
        ("2020-03-01", "A", "B", 1, 1, "UEFA Euro", "x", "D", True),
        ("2020-03-01", "C", "D", 2, 1, "Friendly", "x", "C", False),
        ("2020-04-10", "D", "A", 0, 0, "Friendly", "x", "D", False),
        ("2020-05-01", "B", "A", 1, 2, "FIFA World Cup", "x", "E", True),
        ("2020-06-01", "A", "C", 4, 1, "Friendly", "x", "A", False),
    ]
    df = make_matches(rows)
    df["result"] = ["H", "D", "A", "D", "H", "D", "A", "H"]
    return df
