import numpy as np
import pandas as pd
import pytest

from src.features import (
    FEATURE_COLUMNS,
    TeamHistory,
    build_features,
    chronological_split,
    elo_expected,
    tournament_category,
)

FEATURES_ONLY = [c for c in FEATURE_COLUMNS if c != "tournament_category"]


def assert_same_features(a, b):
    pd.testing.assert_frame_equal(a[FEATURE_COLUMNS].reset_index(drop=True),
                                  b[FEATURE_COLUMNS].reset_index(drop=True))


def test_first_match_has_no_history(toy_matches):
    feats = build_features(toy_matches)
    first = feats.iloc[0]
    assert first["home_matches_played"] == 0 and first["away_matches_played"] == 0
    assert first["home_elo"] == first["away_elo"] == 1500
    assert np.isnan(first["home_form_win_rate"])
    assert first["h2h_matches"] == 0


def test_form_and_goals_use_previous_matches(toy_matches):
    feats = build_features(toy_matches)
    # A before 2020-06-01: W 2-0, W 3-0, D 1-1, D 0-0, W 2-1
    last = feats.iloc[-1]
    assert last["home_team"] == "A"
    assert last["home_matches_played"] == 5
    assert last["home_form_win_rate"] == pytest.approx(3 / 5)
    assert last["home_form_draw_rate"] == pytest.approx(2 / 5)
    assert last["home_avg_scored"] == pytest.approx(8 / 5)
    assert last["home_avg_conceded"] == pytest.approx(2 / 5)
    assert last["home_rest_days"] == 31
    assert last["h2h_matches"] == 1 and last["h2h_home_win_rate"] == 1.0


def test_changing_a_score_does_not_change_its_own_or_past_features(toy_matches):
    base = build_features(toy_matches)
    for i in range(len(toy_matches)):
        modified = toy_matches.copy()
        modified.loc[i, ["home_score", "away_score"]] = [9, 0]
        feats = build_features(modified)
        assert_same_features(base.iloc[: i + 1], feats.iloc[: i + 1])


def test_changing_a_score_changes_later_features(toy_matches):
    modified = toy_matches.copy()
    modified.loc[0, ["home_score", "away_score"]] = [0, 5]
    base, feats = build_features(toy_matches), build_features(modified)
    assert not base.iloc[1:][FEATURES_ONLY].equals(feats.iloc[1:][FEATURES_ONLY])


def test_same_day_matches_do_not_see_each_other(toy_matches):
    # matches 3 and 4 are both on 2020-03-01
    base = build_features(toy_matches)
    modified = toy_matches.copy()
    modified.loc[3, ["home_score", "away_score"]] = [0, 7]
    feats = build_features(modified)
    assert_same_features(base.iloc[:5], feats.iloc[:5])


def test_team_playing_twice_the_same_day():
    from tests.conftest import make_matches
    rows = [
        ("2020-01-01", "A", "B", 1, 0, "Friendly", "x", "A", False),
        ("2020-01-02", "A", "C", 5, 0, "Friendly", "x", "A", False),
        ("2020-01-02", "A", "D", 0, 0, "Friendly", "x", "A", False),
    ]
    df = make_matches(rows)
    df["result"] = ["H", "H", "D"]
    feats = build_features(df)
    assert feats.iloc[1]["home_matches_played"] == feats.iloc[2]["home_matches_played"] == 1


def test_scores_are_not_features():
    for col in ["home_score", "away_score", "total_goals", "goal_diff", "result"]:
        assert col not in FEATURE_COLUMNS


def test_history_features_match_build_features(toy_matches):
    feats = build_features(toy_matches)
    history = TeamHistory().fit(toy_matches.iloc[:7])
    row = toy_matches.iloc[7]
    direct = history.features_for(row.home_team, row.away_team, row.date, row.neutral, row.tournament, row.country)
    expected = feats.iloc[[7]][FEATURE_COLUMNS].reset_index(drop=True)
    pd.testing.assert_frame_equal(pd.DataFrame([direct])[FEATURE_COLUMNS], expected, check_dtype=False)


def test_elo_and_tournaments():
    assert elo_expected(1500, 1500) == pytest.approx(0.5)
    assert elo_expected(1600, 1500) > 0.5
    assert tournament_category("FIFA World Cup") == "world_cup"
    assert tournament_category("UEFA Euro qualification") == "qualification"
    assert tournament_category("Friendly") == "friendly"
    assert tournament_category("King's Cup") == "other_tournament"


def test_home_host_flags(toy_matches):
    feats = build_features(toy_matches)
    assert feats.iloc[0]["home_is_host"] and not feats.iloc[0]["away_is_host"]
    assert not feats.iloc[3]["home_is_host"]


def test_chronological_split_has_no_overlap(toy_matches):
    feats = build_features(toy_matches)
    train, valid, test = chronological_split(feats, valid_start="2020-03-01", test_start="2020-05-01", train_start="2019-01-01")
    assert train["date"].max() < valid["date"].min() <= valid["date"].max() < test["date"].min()
    assert len(train) + len(valid) + len(test) == len(feats)
