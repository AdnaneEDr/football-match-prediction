import os
import re
import sys
import unicodedata
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import load_clean_matches, team_long_format  # noqa: E402

MODEL_LABELS = {
    "Logistic Regression": "Régression logistique",
    "Decision Tree": "Arbre de décision",
    "Random Forest": "Forêt aléatoire",
    "Gradient Boosting": "Gradient Boosting",
}
COLORS = {"V": "#2a9d8f", "N": "#8d99ae", "D": "#e76f51"}
OUTCOME_LABELS = {"V": "Victoires", "N": "Nuls", "D": "Défaites"}
TEAM_PALETTE = ["#264653", "#e9c46a", "#e76f51", "#2a9d8f", "#6d597a"]

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
div[data-testid="stMetric"] {background: #f6f8fa; border: 1px solid #e3e7ec; border-radius: 8px; padding: 0.6rem 0.9rem;}
div[data-testid="stMetricLabel"] p {font-size: 0.85rem; color: #4a5568;}
.author {font-size: 0.8rem; color: #6b7280; margin-top: 1.5rem; padding-top: 0.8rem; border-top: 1px solid #e3e7ec;}
[data-testid="stSidebarContent"], [data-testid="stSidebarUserContent"], [data-testid="stSidebarUserContent"] > div,
[data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] {display: flex; flex-direction: column; flex-grow: 1;}
[data-testid="stSidebarUserContent"] [data-testid="stElementContainer"]:last-child {margin-top: auto;}
[data-testid="stSidebar"] .author {border-top: none; margin-top: 0;}
@media (max-width: 1000px) {
  section[data-testid="stSidebar"] {width: 210px !important; min-width: 210px !important;}
}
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


def fmt_num(value, digits=0, suffix=""):
    if value is None or value != value:
        return "-"
    text = f"{value:,.{digits}f}".replace(",", "\u202f").replace(".", ",")
    return text + suffix


def styled(df, digits):
    return df.style.format({col: (lambda v, d=d: fmt_num(v, d)) for col, d in digits.items()})


CHART_TEMPLATE = go.layout.Template(pio.templates["plotly_white"])
CHART_TEMPLATE.layout.update(font=dict(family="Source Sans Pro, DejaVu Sans, sans-serif", size=13, color="#1f2933"),
                             title=dict(font=dict(size=16)), separators=",\u202f")
CHART_TEMPLATE.data.bar = [go.Bar(marker_line_width=0)]
FR_LOCALE = {
    "dictionary": {
        "Zoom": "Zoom", "Pan": "Déplacer", "Zoom in": "Zoom avant", "Zoom out": "Zoom arrière",
        "Autoscale": "Échelle automatique", "Reset axes": "Réinitialiser les axes", "Fullscreen": "Plein écran",
        "Box Select": "Sélection rectangulaire", "Lasso Select": "Sélection lasso", "Reset view": "Réinitialiser la vue",
        "Show closest data on hover": "Afficher la donnée la plus proche",
        "Compare data on hover": "Comparer les données au survol",
        "Double-click to zoom back out": "Double-cliquez pour dézoomer",
        "Click to enter Colorscale title": "Cliquez pour saisir le titre",
    },
    "format": {
        "days": ["Dimanche", "Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi"],
        "shortDays": ["Dim", "Lun", "Mar", "Mer", "Jeu", "Ven", "Sam"],
        "months": ["Janvier", "Février", "Mars", "Avril", "Mai", "Juin", "Juillet", "Août", "Septembre", "Octobre",
                   "Novembre", "Décembre"],
        "shortMonths": ["Janv.", "Févr.", "Mars", "Avr.", "Mai", "Juin", "Juil.", "Août", "Sept.", "Oct.", "Nov.", "Déc."],
        "date": "%d/%m/%Y", "decimal": ",", "thousands": "\u202f",
    },
}
CHART_CONFIG = {"locale": "fr", "locales": {"fr": FR_LOCALE}, "displaylogo": False,
                "modeBarButtonsToRemove": ["toImage"]}


def slugify(*parts):
    text = "_".join(str(p) for p in parts if p not in (None, ""))
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9-]+", "_", text.lower()).strip("_")


def show_chart(fig, file_name, width=1000):
    fig.update_layout(template=CHART_TEMPLATE, separators=",\u202f")
    st.plotly_chart(fig, width="stretch", theme=None, config=CHART_CONFIG)
    height = fig.layout.height or 450
    with st.container(horizontal=True, horizontal_alignment="right"):
        st.download_button("Télécharger le graphique (PNG)",
                           data=lambda: fig.to_image(format="png", width=width, height=height, scale=2),
                           file_name=f"{slugify(file_name)}.png", mime="image/png", on_click="ignore",
                           type="tertiary", icon=":material/download:", key=f"download_{slugify(file_name)}")


def author_note():
    st.markdown('<div class="author">Réalisé par Adnane Edrissi</div>', unsafe_allow_html=True)
