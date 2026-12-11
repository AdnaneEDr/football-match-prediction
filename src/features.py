from collections import defaultdict, deque
from itertools import groupby
from operator import itemgetter

import numpy as np
import pandas as pd

FORM_WINDOW = 10
ELO_START = 1500.0
ELO_HOME_ADVANTAGE = 100.0
MAX_REST_DAYS = 365

TOURNAMENT_CATEGORIES = {
    "FIFA World Cup": "world_cup",
    "Confederations Cup": "continental",
    "UEFA Euro": "continental",
    "Copa América": "continental",
    "African Cup of Nations": "continental",
    "AFC Asian Cup": "continental",
    "Gold Cup": "continental",
    "CONCACAF Championship": "continental",
    "Oceania Nations Cup": "continental",
    "UEFA Nations League": "nations_league",
    "CONCACAF Nations League": "nations_league",
    "Friendly": "friendly",
}

CATEGORY_IMPORTANCE = {
    "friendly": 1,
    "other_tournament": 2,
    "qualification": 3,
    "nations_league": 3,
    "continental": 4,
    "world_cup": 5,
}

ELO_K = {1: 20, 2: 30, 3: 40, 4: 50, 5: 60}

NUMERIC_FEATURES = [
    "home_elo", "away_elo", "elo_diff", "abs_elo_diff", "elo_expected_home",
    "home_form_win_rate", "home_form_draw_rate", "home_form_loss_rate",
    "away_form_win_rate", "away_form_draw_rate", "away_form_loss_rate",
    "home_form_points", "away_form_points", "form_points_diff",
    "home_avg_scored", "home_avg_conceded", "away_avg_scored", "away_avg_conceded",
    "avg_scored_diff", "avg_conceded_diff",
    "home_matches_played", "away_matches_played", "experience_diff",
    "home_rest_days", "away_rest_days", "rest_days_diff",
    "h2h_matches", "h2h_home_win_rate", "h2h_draw_rate", "h2h_away_win_rate", "h2h_goal_diff",
    "tournament_importance",
]
BOOLEAN_FEATURES = ["neutral", "home_is_host", "away_is_host"]
CATEGORICAL_FEATURES = ["tournament_category"]
FEATURE_COLUMNS = NUMERIC_FEATURES + BOOLEAN_FEATURES + CATEGORICAL_FEATURES


def tournament_category(name):
    """Map a tournament name to a coarse category."""
    if name in TOURNAMENT_CATEGORIES:
        return TOURNAMENT_CATEGORIES[name]
    if "qualification" in name.lower():
        return "qualification"
    return "other_tournament"


def elo_expected(rating_a, rating_b):
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def goal_diff_multiplier(goal_diff):
    gd = abs(goal_diff)
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11.0 + gd) / 8.0


def _iter_days(matches):
    cols = ["date", "home_team", "away_team", "home_score", "away_score", "neutral", "tournament", "country"]
    records = matches.sort_values("date", kind="mergesort")[cols].assign(match_id=lambda d: d.index)
    records = records.to_dict("records")
    return ((date, list(day)) for date, day in groupby(records, key=itemgetter("date")))


class TeamHistory:
    """Running state of every team, updated match after match.

    features_for() only reads the state, update() only writes it. As long as all
    matches of a given day are read before any of them is written, a match never
    sees its own result nor the result of a match played the same day.
    """

    def __init__(self, window=FORM_WINDOW):
        self.window = window
        self.elo = defaultdict(lambda: ELO_START)
        self.recent = defaultdict(lambda: deque(maxlen=window))
        self.n_matches = defaultdict(int)
        self.last_date = {}
        self.h2h = defaultdict(list)
        self.last_update = None

    def _team_form(self, team):
        games = self.recent[team]
        if not games:
            return {"win_rate": np.nan, "draw_rate": np.nan, "loss_rate": np.nan,
                    "points": np.nan, "scored": np.nan, "conceded": np.nan}
        gf = np.array([g[0] for g in games], dtype=float)
        ga = np.array([g[1] for g in games], dtype=float)
        wins = (gf > ga).mean()
        draws = (gf == ga).mean()
        return {"win_rate": wins, "draw_rate": draws, "loss_rate": 1 - wins - draws,
                "points": 3 * wins + draws, "scored": gf.mean(), "conceded": ga.mean()}

    def _rest_days(self, team, date):
        last = self.last_date.get(team)
        if last is None:
            return MAX_REST_DAYS
        return min((date - last).days, MAX_REST_DAYS)

    def features_for(self, home, away, date, neutral, tournament, country=None):
        """Pre-match features of a fixture, computed from the current state only."""
        date = pd.Timestamp(date)
        hf, af = self._team_form(home), self._team_form(away)
        home_elo, away_elo = self.elo[home], self.elo[away]
        adv = 0.0 if neutral else ELO_HOME_ADVANTAGE

        pair = tuple(sorted((home, away)))
        past = self.h2h.get(pair, [])
        if past:
            gd = np.array([g if t == home else -g for t, g in past], dtype=float)
            h2h = {"h2h_matches": len(past), "h2h_home_win_rate": (gd > 0).mean(),
                   "h2h_draw_rate": (gd == 0).mean(), "h2h_away_win_rate": (gd < 0).mean(),
                   "h2h_goal_diff": gd.mean()}
        else:
            h2h = {"h2h_matches": 0, "h2h_home_win_rate": np.nan, "h2h_draw_rate": np.nan,
                   "h2h_away_win_rate": np.nan, "h2h_goal_diff": 0.0}

        category = tournament_category(tournament)
        home_rest, away_rest = self._rest_days(home, date), self._rest_days(away, date)
        return {
            "home_elo": home_elo,
            "away_elo": away_elo,
            "elo_diff": home_elo + adv - away_elo,
            "abs_elo_diff": abs(home_elo + adv - away_elo),
            "elo_expected_home": elo_expected(home_elo + adv, away_elo),
            "home_form_win_rate": hf["win_rate"],
            "home_form_draw_rate": hf["draw_rate"],
            "home_form_loss_rate": hf["loss_rate"],
            "away_form_win_rate": af["win_rate"],
            "away_form_draw_rate": af["draw_rate"],
            "away_form_loss_rate": af["loss_rate"],
            "home_form_points": hf["points"],
            "away_form_points": af["points"],
            "form_points_diff": hf["points"] - af["points"],
            "home_avg_scored": hf["scored"],
            "home_avg_conceded": hf["conceded"],
            "away_avg_scored": af["scored"],
            "away_avg_conceded": af["conceded"],
            "avg_scored_diff": hf["scored"] - af["scored"],
            "avg_conceded_diff": hf["conceded"] - af["conceded"],
            "home_matches_played": self.n_matches[home],
            "away_matches_played": self.n_matches[away],
            "experience_diff": self.n_matches[home] - self.n_matches[away],
            "home_rest_days": home_rest,
            "away_rest_days": away_rest,
            "rest_days_diff": home_rest - away_rest,
            **h2h,
            "tournament_importance": CATEGORY_IMPORTANCE[category],
            "neutral": bool(neutral),
            "home_is_host": country is not None and country == home,
            "away_is_host": country is not None and country == away,
            "tournament_category": category,
        }

    def update(self, home, away, date, home_score, away_score, neutral, tournament):
        """Add a played match to the state (Elo, form, head-to-head, rest days)."""
        date = pd.Timestamp(date)
        adv = 0.0 if neutral else ELO_HOME_ADVANTAGE
        expected = elo_expected(self.elo[home] + adv, self.elo[away])
        actual = 1.0 if home_score > away_score else 0.5 if home_score == away_score else 0.0
        k = ELO_K[CATEGORY_IMPORTANCE[tournament_category(tournament)]]
        delta = k * goal_diff_multiplier(home_score - away_score) * (actual - expected)
        self.elo[home] += delta
        self.elo[away] -= delta

        self.recent[home].append((home_score, away_score))
        self.recent[away].append((away_score, home_score))
        self.n_matches[home] += 1
        self.n_matches[away] += 1
        self.last_date[home] = date
        self.last_date[away] = date
        self.h2h[tuple(sorted((home, away)))].append((home, home_score - away_score))
        self.last_update = date

    def fit(self, matches):
        """Replay a whole history of played matches, day by day."""
        for _, day in _iter_days(matches):
            for m in day:
                self.update(m["home_team"], m["away_team"], m["date"], m["home_score"],
                            m["away_score"], m["neutral"], m["tournament"])
        return self

    def teams(self):
        return sorted(self.n_matches)


def build_features(matches, window=FORM_WINDOW):
    """Compute pre-match features for every played match.

    Matches are processed day by day: features of all matches of a day are computed
    first, then the state is updated with their results.
    """
    matches = matches.sort_values(["date", "home_team"], kind="mergesort").reset_index(drop=True)
    history = TeamHistory(window)
    rows = []
    for _, day in _iter_days(matches):
        for m in day:
            feats = history.features_for(m["home_team"], m["away_team"], m["date"], m["neutral"],
                                         m["tournament"], m["country"])
            feats["match_id"] = m["match_id"]
            rows.append(feats)
        for m in day:
            history.update(m["home_team"], m["away_team"], m["date"], m["home_score"],
                           m["away_score"], m["neutral"], m["tournament"])
    feats = pd.DataFrame(rows).set_index("match_id").sort_index()
    meta = matches[["date", "home_team", "away_team", "tournament", "country", "home_score", "away_score", "result"]]
    return pd.concat([meta, feats], axis=1)


def chronological_split(df, valid_start="2019-01-01", test_start="2022-01-01", train_start="1990-01-01"):
    """Split a feature table into train / validation / test by date."""
    date = df["date"]
    train = df[(date >= train_start) & (date < valid_start)]
    valid = df[(date >= valid_start) & (date < test_start)]
    test = df[date >= test_start]
    return train, valid, test
