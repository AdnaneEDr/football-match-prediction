import datetime as dt
import os

import plotly.graph_objects as go
import requests
import streamlit as st

from common import MODEL_LABELS, fmt_num, load_matches, show_chart, slugify, team_list

st.title("Prédire l'issue d'un match")

API_URL = os.getenv("API_URL")
TOURNAMENTS = ["Friendly", "FIFA World Cup", "FIFA World Cup qualification", "UEFA Euro", "UEFA Euro qualification",
               "UEFA Nations League", "African Cup of Nations", "African Cup of Nations qualification", "Copa América",
               "AFC Asian Cup", "Gold Cup", "CONCACAF Nations League", "Arab Cup"]


@st.cache_resource(show_spinner="Chargement du modèle...")
def local_predictor():
    from src.predict import MatchPredictor
    return MatchPredictor(load_matches())


def predict(payload):
    if API_URL:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=30)
        if resp.status_code != 200:
            raise RuntimeError(resp.json().get("detail", resp.text))
        body = resp.json()
        p = body["probabilities"]
        return {"H": p["home_win"], "D": p["draw"], "A": p["away_win"]}, body["features"], body["model"]
    predictor = local_predictor()
    X, probs = predictor.predict(payload["home_team"], payload["away_team"], payload["date"], payload["neutral"],
                                 payload["tournament"])
    return probs, X.iloc[0].to_dict(), predictor.metadata.get("model")


teams, _ = team_list()
c1, c2 = st.columns(2)
home = c1.selectbox("Équipe à domicile (ou équipe 1)", teams, index=teams.index("Morocco") if "Morocco" in teams else 0)
away = c2.selectbox("Équipe à l'extérieur (ou équipe 2)", teams, index=teams.index("France") if "France" in teams else 1)

c3, c4 = st.columns(2)
tournament = c3.selectbox("Compétition", TOURNAMENTS)
date = c4.date_input("Date du match", dt.date.today(), format="DD/MM/YYYY")
venue = st.radio("Terrain", ["Chez l'équipe 1", "Neutre"], horizontal=True)
neutral = venue == "Neutre"

st.caption("Prédictions renvoyées par l'API FastAPI." if API_URL else "Prédictions calculées avec le modèle sauvegardé dans models/.")

if home == away:
    st.warning("Choisissez deux équipes différentes.")
    st.stop()

try:
    probs, features, model_name = predict({"home_team": home, "away_team": away, "date": date.isoformat(),
                                           "neutral": neutral, "tournament": tournament})
except (RuntimeError, ValueError, requests.RequestException) as exc:
    st.error(f"Prédiction impossible : {exc}")
    st.stop()

labels = {"H": f"Victoire {home}", "D": "Match nul", "A": f"Victoire {away}"}
colors = {"H": "#2a9d8f", "D": "#8d99ae", "A": "#e76f51"}
cols = st.columns(3)
for col, k in zip(cols, ["H", "D", "A"]):
    col.metric(labels[k], fmt_num(probs[k] * 100, 1, " %"))

fig = go.Figure()
for k in ["H", "D", "A"]:
    fig.add_bar(y=[""], x=[probs[k] * 100], orientation="h", name=labels[k], marker_color=colors[k],
                text=(f"{labels[k]}<br>" if probs[k] > 0.12 else "") + fmt_num(probs[k] * 100, 0, " %"),
                textposition="inside", insidetextanchor="middle", textfont=dict(color="white", size=14),
                hovertemplate=f"{labels[k]} : %{{x:.1f}} %<extra></extra>")
fig.update_layout(barmode="stack", height=140, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
                  xaxis=dict(range=[0, 100], visible=False), yaxis=dict(visible=False))
show_chart(fig, slugify("prediction", home, away, date.isoformat()))
st.caption(f"Modèle : {MODEL_LABELS.get(model_name, model_name)}. Les variables sont calculées uniquement avec les matchs joués avant le {date:%d/%m/%Y}.")

with st.expander("Variables utilisées pour cette prédiction"):
    def row(label, h, a, digits=2, suffix=""):
        return {"Indicateur": label, home: fmt_num(h, digits, suffix), away: fmt_num(a, digits, suffix)}

    def pct(value):
        return None if value is None else value * 100

    table = [
        row("Classement Elo", features["home_elo"], features["away_elo"], 0),
        row("Points par match (10 derniers)", features["home_form_points"], features["away_form_points"]),
        row("% victoires (10 derniers)", pct(features["home_form_win_rate"]), pct(features["away_form_win_rate"]), 0, " %"),
        row("Buts marqués / match (10 derniers)", features["home_avg_scored"], features["away_avg_scored"]),
        row("Buts encaissés / match (10 derniers)", features["home_avg_conceded"], features["away_avg_conceded"]),
        row("Matchs joués", features["home_matches_played"], features["away_matches_played"], 0),
        row("Jours depuis le dernier match", features["home_rest_days"], features["away_rest_days"], 0),
    ]
    st.dataframe(table, width="stretch", hide_index=True)
    h2h = features["h2h_matches"]
    if h2h:
        st.write(f"{int(h2h)} confrontations directes : {home} en a gagné "
                 f"{fmt_num(features['h2h_home_win_rate'] * 100, 0, ' %')}, {fmt_num(features['h2h_draw_rate'] * 100, 0, ' %')} de nuls.")
    else:
        st.write("Aucune confrontation directe dans l'historique.")
