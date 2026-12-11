import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["n_matches"] > 40000


def test_teams(client):
    r = client.get("/teams")
    assert r.status_code == 200
    teams = r.json()["teams"]
    assert "France" in teams and "Morocco" in teams
    assert teams == sorted(teams)


def test_predict_returns_probabilities(client):
    r = client.post("/predict", json={"home_team": "Morocco", "away_team": "France", "date": "2027-03-26",
                                      "neutral": False, "tournament": "Friendly"})
    assert r.status_code == 200
    body = r.json()
    probs = body["probabilities"]
    assert set(probs) == {"home_win", "draw", "away_win"}
    assert sum(probs.values()) == pytest.approx(1, abs=1e-3)
    assert all(0 <= p <= 1 for p in probs.values())
    assert body["prediction"] in probs
    assert body["features"]["home_is_host"] is True


def test_predict_in_the_past_uses_only_previous_matches(client):
    r = client.post("/predict", json={"home_team": "Scotland", "away_team": "England", "date": "1872-11-30"})
    assert r.status_code == 200
    feats = r.json()["features"]
    assert feats["home_matches_played"] == 0 and feats["away_matches_played"] == 0


def test_neutral_changes_prediction(client):
    payload = {"home_team": "Brazil", "away_team": "Argentina", "date": "2027-06-01", "tournament": "Copa América"}
    home = client.post("/predict", json={**payload, "neutral": False}).json()["probabilities"]
    neutral = client.post("/predict", json={**payload, "neutral": True}).json()["probabilities"]
    assert home["home_win"] > neutral["home_win"]


def test_unknown_team_returns_404(client):
    r = client.post("/predict", json={"home_team": "Atlantis", "away_team": "France"})
    assert r.status_code == 404
    assert "Atlantis" in r.json()["detail"]


@pytest.mark.parametrize("payload", [
    {"home_team": "France", "away_team": "France"},
    {"home_team": "", "away_team": "France"},
    {"home_team": "France"},
    {"home_team": "France", "away_team": "Spain", "date": "pas une date"},
    {"home_team": "France", "away_team": "Spain", "neutral": "peut-être"},
])
def test_invalid_payload_returns_422(client, payload):
    assert client.post("/predict", json=payload).status_code == 422
