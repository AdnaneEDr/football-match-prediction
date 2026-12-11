import plotly.express as px
import streamlit as st

from common import fmt_num, load_matches, show_chart

matches = load_matches()

st.title("Résultats des matchs internationaux de football")
st.caption(
    f"{fmt_num(len(matches))} matchs entre le {matches['date'].min():%d/%m/%Y} et le {matches['date'].max():%d/%m/%Y} "
    "· données Kaggle (Mart Jürisoo, licence CC0)"
)

teams = set(matches["home_team"]) | set(matches["away_team"])
c1, c2 = st.columns(2)
c3, c4 = st.columns(2)
c1.metric("Matchs", fmt_num(len(matches)))
c2.metric("Équipes", fmt_num(len(teams)))
c3.metric("Compétitions", fmt_num(matches["tournament"].nunique()))
c4.metric("Buts par match", fmt_num(matches["total_goals"].mean(), 2))

st.markdown(
    """
Ce tableau de bord accompagne l'analyse et le modèle de prédiction du projet. Trois pages sont disponibles dans le menu :

- **Équipe** : le bilan historique d'une sélection, filtrable par période et par compétition ;
- **Comparaison** : plusieurs équipes côte à côte et leurs confrontations directes ;
- **Prédiction** : les probabilités de victoire, de nul et de défaite pour un match à venir.
"""
)

per_year = matches.groupby(matches["date"].dt.year).size().reset_index(name="matchs")
per_year = per_year.rename(columns={"date": "année"})

left, right = st.columns(2)
with left:
    fig = px.bar(per_year, x="année", y="matchs", title="Matchs joués par année")
    fig.update_traces(marker_color="#264653", hovertemplate="Année %{x} : %{y} matchs<extra></extra>")
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10), yaxis_title="Matchs", xaxis_title=None)
    show_chart(fig)
with right:
    shares = matches["result"].value_counts(normalize=True).reindex(["H", "D", "A"]).mul(100)
    labels = {"H": "Domicile", "D": "Nul", "A": "Extérieur"}
    fig = px.bar(x=[labels[k] for k in shares.index], y=shares.values,
                 text=[fmt_num(v, 1, " %") for v in shares.values], title="Répartition des résultats")
    fig.update_traces(marker_color=["#2a9d8f", "#8d99ae", "#e76f51"], textposition="outside", cliponaxis=False,
                      hovertemplate="%{x} : %{y:.1f} % des matchs<extra></extra>")
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10), yaxis_title="% des matchs", xaxis_title=None,
                      yaxis_range=[0, shares.max() * 1.2])
    show_chart(fig)
