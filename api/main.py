import datetime as dt
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator, model_validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.predict import MatchPredictor, UnknownTeamError  # noqa: E402
from src.preprocessing import load_clean_matches  # noqa: E402

state = {}


def load_matches():
    if os.getenv("DATABASE_URL"):
        from src.db import get_engine, read_matches
        return read_matches(get_engine())
    return load_clean_matches()


def get_predictor():
    if "predictor" not in state:
        state["predictor"] = MatchPredictor(load_matches())
    return state["predictor"]


@asynccontextmanager
async def lifespan(app):
    get_predictor()
    yield


app = FastAPI(
    title="Football match prediction API",
    description="Probabilités de victoire domicile / nul / victoire extérieur pour un match international.",
    version="1.0.0",
    lifespan=lifespan,
)


class MatchRequest(BaseModel):
    home_team: str = Field(..., min_length=1, examples=["France"])
    away_team: str = Field(..., min_length=1, examples=["Morocco"])
    date: dt.date = Field(default_factory=dt.date.today, examples=["2026-12-15"])
    neutral: bool = False
    tournament: str = Field("Friendly", examples=["FIFA World Cup"])
    country: Optional[str] = Field(None, description="Pays hôte ; par défaut le pays de l'équipe à domicile si neutral=false")

    @field_validator("home_team", "away_team", "tournament")
    @classmethod
    def strip(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("ne doit pas être vide")
        return value

    @model_validator(mode="after")
    def different_teams(self):
        if self.home_team == self.away_team:
            raise ValueError("home_team et away_team doivent être différentes")
        return self


class Probabilities(BaseModel):
    home_win: float
    draw: float
    away_win: float


class PredictionResponse(BaseModel):
    home_team: str
    away_team: str
    date: dt.date
    probabilities: Probabilities
    prediction: str
    model: str
    features: dict


def _to_json(value):
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and value != value:
        return None
    return value


@app.get("/health")
def health():
    predictor = get_predictor()
    return {
        "status": "ok",
        "model": predictor.metadata.get("model"),
        "history_end": str(predictor.last_date.date()),
        "n_matches": len(predictor.matches),
    }


@app.get("/teams")
def teams():
    predictor = get_predictor()
    return {"count": len(predictor.teams), "teams": predictor.teams}


@app.post("/predict", response_model=PredictionResponse)
def predict(req: MatchRequest):
    predictor = get_predictor()
    try:
        X, probs = predictor.predict(req.home_team, req.away_team, req.date, req.neutral, req.tournament, req.country)
    except UnknownTeamError as exc:
        raise HTTPException(status_code=404, detail=f"{exc}. Voir GET /teams pour la liste des équipes.")
    labels = {"H": "home_win", "D": "draw", "A": "away_win"}
    row = X.iloc[0].to_dict()
    return PredictionResponse(
        home_team=req.home_team,
        away_team=req.away_team,
        date=req.date,
        probabilities=Probabilities(**{labels[k]: round(v, 4) for k, v in probs.items()}),
        prediction=labels[max(probs, key=probs.get)],
        model=predictor.metadata.get("model", "unknown"),
        features={k: _to_json(v) for k, v in row.items()},
    )
