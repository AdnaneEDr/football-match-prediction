import plotly.express as px
import streamlit as st

from common import author_note, fmt_num, load_matches, show_chart

matches = load_matches()
first, last = matches["date"].min(), matches["date"].max()

st.title("Résultats des matchs internationaux de football")
st.markdown(
    "Ce projet analyse plus de 150 ans de matchs internationaux de football, des premières rencontres de 1872 "
    "jusqu'à aujourd'hui. Il prédit aussi l'issue d'un match : victoire de l'équipe à domicile, match nul ou "
    "victoire de l'équipe à l'extérieur, grâce à un modèle de Machine Learning entraîné uniquement sur les matchs passés."
)

cards = [
    ("views/equipe.py", "Équipe", ":material/shield:", "Le bilan historique d'une équipe : résultats, buts, compétitions et derniers matchs."),
    ("views/comparaison.py", "Comparaison", ":material/compare_arrows:", "Plusieurs équipes côte à côte et leurs confrontations directes."),
    ("views/prediction.py", "Prédiction", ":material/insights:", "Les probabilités de victoire, de nul et de défaite pour un match entre deux équipes."),
]
for col, (page, label, icon, text) in zip(st.columns(3), cards):
    with col.container(border=True, height="stretch"):
        st.page_link(page, label=f"**{label}**", icon=icon)
        st.caption(text)

teams = set(matches["home_team"]) | set(matches["away_team"])
c1, c2 = st.columns(2)
c3, c4 = st.columns(2)
c1.metric("Matchs", fmt_num(len(matches)))
c2.metric("Équipes", fmt_num(len(teams)))
c3.metric("Compétitions", fmt_num(matches["tournament"].nunique()))
c4.metric("Buts par match", fmt_num(matches["total_goals"].mean(), 2))

per_year = matches.groupby(matches["date"].dt.year).size().reset_index(name="matchs")
per_year = per_year.rename(columns={"date": "année"})

left, right = st.columns(2)
with left:
    fig = px.bar(per_year, x="année", y="matchs", title="Matchs joués par année")
    fig.update_traces(marker_color="#264653", hovertemplate="Année %{x} : %{y} matchs<extra></extra>")
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10), yaxis_title="Matchs", xaxis_title=None)
    show_chart(fig, f"matchs_par_annee_{first.year}-{last.year}", width=700)
with right:
    shares = matches["result"].value_counts(normalize=True).reindex(["H", "D", "A"]).mul(100)
    labels = {"H": "Domicile", "D": "Nul", "A": "Extérieur"}
    fig = px.bar(x=[labels[k] for k in shares.index], y=shares.values,
                 text=[fmt_num(v, 1, " %") for v in shares.values], title="Répartition des résultats")
    fig.update_traces(marker_color=["#2a9d8f", "#8d99ae", "#e76f51"], textposition="outside", cliponaxis=False,
                      hovertemplate="%{x} : %{y:.1f} % des matchs<extra></extra>")
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10), yaxis_title="% des matchs", xaxis_title=None,
                      yaxis_range=[0, shares.max() * 1.2])
    show_chart(fig, f"repartition_resultats_{first.year}-{last.year}", width=700)

with st.container(border=True):
    st.markdown("**Données**")
    st.markdown(
        f"Jeu de données « International Football Results » de Mart Jürisoo, publié sur "
        f"[Kaggle](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017). "
        f"Il contient {fmt_num(len(matches))} matchs internationaux masculins joués entre le {first:%d/%m/%Y} "
        f"et le {last:%d/%m/%Y}, avec le score, la compétition et le lieu de chaque rencontre."
    )
    st.caption("Licence CC0 : les données sont dans le domaine public et peuvent être utilisées et partagées librement.")

author_note()
