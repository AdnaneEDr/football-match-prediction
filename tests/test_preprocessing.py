import pandas as pd

from src.preprocessing import add_target_columns, clean_results, fix_types, flag_score_outliers, harmonize_team_names

FORMER = pd.DataFrame({
    "current": ["DR Congo", "Myanmar"],
    "former": ["Zaïre", "Burma"],
    "start_date": ["1971-01-10", "1952-03-14"],
    "end_date": ["1997-04-27", "1989-01-01"],
})


def raw(rows):
    return pd.DataFrame(rows, columns=["date", "home_team", "away_team", "home_score", "away_score",
                                       "tournament", "city", "country", "neutral"])


def test_result_and_total_goals():
    df = fix_types(raw([
        ("2020-01-01", "A", "B", 3, 1, "Friendly", "x", "A", "FALSE"),
        ("2020-01-02", "A", "B", 0, 0, "Friendly", "x", "A", "FALSE"),
        ("2020-01-03", "A", "B", 1, 4, "Friendly", "x", "A", "TRUE"),
    ]))
    out = add_target_columns(df)
    assert out["result"].tolist() == ["H", "D", "A"]
    assert out["total_goals"].tolist() == [4, 0, 5]
    assert out["goal_diff"].tolist() == [2, 0, -3]


def test_fix_types():
    df = fix_types(raw([("2020-01-01", " A ", "B", "2", "1", "Friendly", "x", "A", "TRUE")]))
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert df["neutral"].dtype == bool and df["neutral"].iloc[0]
    assert df["home_team"].iloc[0] == "A"
    assert df["home_score"].iloc[0] == 2


def test_harmonize_respects_validity_period():
    df = fix_types(raw([
        ("1980-01-01", "Zaïre", "Burma", 1, 0, "Friendly", "x", "Zaïre", "FALSE"),
        ("2005-01-01", "Burma", "Zaïre", 1, 0, "Friendly", "x", "Burma", "FALSE"),
    ]))
    out = harmonize_team_names(df, FORMER)
    assert out.loc[0, ["home_team", "away_team", "country"]].tolist() == ["DR Congo", "Myanmar", "DR Congo"]
    assert out.loc[1, ["home_team", "away_team"]].tolist() == ["Burma", "Zaïre"]


def test_clean_results_handles_missing_duplicates_and_upcoming():
    df = raw([
        ("2020-01-01", "A", "B", 1, 0, "Friendly", "x", "A", "FALSE"),
        ("2020-01-01", "A", "B", 1, 0, "Friendly", "x", "A", "FALSE"),
        ("2020-01-02", "C", "D", 2, 1, "Friendly", "x", "C", "FALSE"),
        ("2020-01-02", "C", "D", 1, 2, "Friendly", "x", "C", "FALSE"),
        ("2020-01-03", "E", "F", -1, 0, "Friendly", "x", "E", "FALSE"),
        ("2030-01-01", "A", "C", None, None, "Friendly", "x", "A", "FALSE"),
    ])
    played, upcoming, report = clean_results(df, FORMER)
    assert report["exact_duplicates"] == 1
    assert report["ambiguous_duplicates"] == 2
    assert report["invalid_rows"] == 1
    assert len(played) == 1 and played["result"].tolist() == ["H"]
    assert len(upcoming) == 1 and upcoming["home_team"].iloc[0] == "A"
    assert "result" not in upcoming.columns


def test_outliers_are_flagged_not_removed():
    df = pd.DataFrame({"total_goals": [0, 1, 2, 2, 3, 3, 4, 31]})
    out = flag_score_outliers(df)
    assert len(out) == len(df)
    assert out["is_extreme_score"].tolist() == [False] * 7 + [True]
