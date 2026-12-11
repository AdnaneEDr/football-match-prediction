from functools import lru_cache

import pandas as pd

from .features import FEATURE_COLUMNS, TeamHistory
from .models import load_model


class UnknownTeamError(ValueError):
    pass


class MatchPredictor:
    """Predict H/D/A probabilities for any fixture from the saved pipeline.

    Features are rebuilt from the matches played strictly before the requested date.
    """

    def __init__(self, matches, pipeline=None, metadata=None):
        if pipeline is None:
            pipeline, metadata = load_model()
        self.pipeline = pipeline
        self.metadata = metadata or {}
        self.matches = matches.sort_values("date", kind="mergesort").reset_index(drop=True)
        self.last_date = self.matches["date"].max()
        self.teams = sorted(set(self.matches["home_team"]) | set(self.matches["away_team"]))
        self._full_history = TeamHistory().fit(self.matches)
        self._history_before = lru_cache(maxsize=32)(self._build_history_before)

    def _build_history_before(self, date):
        return TeamHistory().fit(self.matches[self.matches["date"] < date])

    def history_at(self, date):
        date = pd.Timestamp(date).normalize()
        if date > self.last_date:
            return self._full_history
        return self._history_before(date)

    def features(self, home_team, away_team, date, neutral=False, tournament="Friendly", country=None):
        for team in (home_team, away_team):
            if team not in self.teams:
                raise UnknownTeamError(f"Équipe inconnue : {team}")
        if home_team == away_team:
            raise ValueError("Les deux équipes doivent être différentes")
        if country is None and not neutral:
            country = home_team
        row = self.history_at(date).features_for(home_team, away_team, date, neutral, tournament, country)
        return pd.DataFrame([row])[FEATURE_COLUMNS]

    def predict(self, home_team, away_team, date, neutral=False, tournament="Friendly", country=None):
        """Return the feature row and a dict {H, D, A} of probabilities."""
        X = self.features(home_team, away_team, date, neutral, tournament, country)
        proba = self.pipeline.predict_proba(X)[0]
        probs = {label: float(p) for label, p in zip(self.pipeline.classes_, proba)}
        return X, {k: probs[k] for k in ["H", "D", "A"]}
