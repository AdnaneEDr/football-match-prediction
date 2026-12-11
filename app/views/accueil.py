import plotly.express as px
import streamlit as st

from common import fmt_float, fmt_int, load_matches


matches = load_matches()

st.title("Résultats des matchs internationaux de football")
st.caption(
    f"{fmt_int(len(matches))} matchs entre le {matches['date'].min():%d/%m/%Y} et le {matches['date'].max():%d/%m/%Y} "
    "· données Kaggle (Mart Jürisoo, licence CC0)"
)

teams = set(matches["home_team"]) | set(matches["away_team"])
c1, c2, c3, c4 = st.columns(4)
c1.metric("Matchs", fmt_int(len(matches)))
c2.metric("Équipes", fmt_int(len(teams)))
c3.metric("Compétitions", fmt_int(matches["tournament"].nunique()))
c4.metric("Buts par match", fmt_float(matches["total_goals"].mean()))

st.markdown(
    """
Ce tableau de bord accompagne l'analyse et le modèle de prédiction du projet. Trois pages sont disponibles dans le menu :

- **Équipe** : le bilan historique d'une sélection, filtrable par période et par compétition ;
- **Comparaison** : plusieurs équipes côte à côte et leurs confrontations directes ;
- **Prédiction** : les probabilités de victoire, de nul et de défaite pour un match à venir.
"""
)

per_year = matches.groupby(matches["date"].dt.year).agg(matchs=("result", "size"), buts=("total_goals", "mean")).reset_index()
per_year = per_year.rename(columns={"date": "année"})

left, right = st.columns(2)
with left:
    fig = px.bar(per_year, x="année", y="matchs", title="Matchs joués par année")
    fig.update_traces(marker_color="#264653")
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10), yaxis_title="matchs", xaxis_title=None)
    st.plotly_chart(fig, width="stretch")
with right:
    shares = matches["result"].value_counts(normalize=True).reindex(["H", "D", "A"]).mul(100).round(1)
    labels = {"H": "Victoire domicile", "D": "Nul", "A": "Victoire extérieur"}
    fig = px.bar(x=[labels[k] for k in shares.index], y=shares.values, text=[f"{v:.1f} %" for v in shares.values],
                 title="Répartition des résultats")
    fig.update_traces(marker_color=["#2a9d8f", "#8d99ae", "#e76f51"], textposition="outside", cliponaxis=False)
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10), yaxis_title="% des matchs", xaxis_title=None,
                      yaxis_range=[0, shares.max() * 1.2])
    st.plotly_chart(fig, width="stretch")
