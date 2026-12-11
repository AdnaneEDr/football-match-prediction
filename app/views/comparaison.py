from itertools import combinations

import pandas as pd
import plotly.express as px
import streamlit as st

from common import TEAM_PALETTE, filter_long, load_long, period_filters, summary, team_list

st.title("Comparer plusieurs équipes")

long = load_long()
teams, _ = team_list()
default = [t for t in ["France", "Morocco", "Brazil", "Argentina"] if t in teams]
selected = st.multiselect("Équipes (2 à 5)", teams, default=default, max_selections=5)

if len(selected) < 2:
    st.info("Choisissez au moins deux équipes.")
    st.stop()

years, tournaments = period_filters(long, "cmp")
games = filter_long(long[long["team"].isin(selected)], years, tournaments)
color_map = {team: TEAM_PALETTE[i % len(TEAM_PALETTE)] for i, team in enumerate(selected)}

table = pd.DataFrame({team: summary(games[games["team"] == team]) for team in selected}).T
st.dataframe(table.style.format({"Matchs": "{:.0f}", "Victoires": "{:.0f}", "Nuls": "{:.0f}", "Défaites": "{:.0f}",
                                 "% victoires": "{:.1f}", "Buts marqués": "{:.0f}", "Buts encaissés": "{:.0f}",
                                 "Buts marqués / match": "{:.2f}", "Buts encaissés / match": "{:.2f}"}),
             width="stretch")

left, right = st.columns(2)
with left:
    rates = table[["% victoires"]].reset_index(names="équipe")
    fig = px.bar(rates, x="équipe", y="% victoires", color="équipe", color_discrete_map=color_map,
                 text=rates["% victoires"].map(lambda v: f"{v:.1f} %"), title="Pourcentage de victoires")
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(height=380, showlegend=False, margin=dict(l=10, r=10, t=50, b=10), xaxis_title=None,
                      yaxis_range=[0, max(rates["% victoires"].max() * 1.2, 10)])
    st.plotly_chart(fig, width="stretch")
with right:
    gpm = table[["Buts marqués / match", "Buts encaissés / match"]].reset_index(names="équipe")
    gpm = gpm.melt("équipe", var_name="indicateur", value_name="buts par match")
    gpm["indicateur"] = gpm["indicateur"].map({"Buts marqués / match": "marqués", "Buts encaissés / match": "encaissés"})
    fig = px.bar(gpm, x="indicateur", y="buts par match", color="équipe", barmode="group",
                 color_discrete_map=color_map, title="Buts par match")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10), xaxis_title=None, legend_title=None,
                      legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, width="stretch")

yearly = (games.assign(année=games["date"].dt.year, win=games["outcome"].eq("V"))
          .groupby(["team", "année"])["win"].mean().mul(100).reset_index())
yearly["% victoires (moyenne glissante 3 ans)"] = (yearly.groupby("team")["win"]
                                                   .transform(lambda s: s.rolling(3, min_periods=1).mean()))
fig = px.line(yearly, x="année", y="% victoires (moyenne glissante 3 ans)", color="team", color_discrete_map=color_map,
              title="Évolution du pourcentage de victoires")
fig.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10), legend_title=None)
st.plotly_chart(fig, width="stretch")

st.subheader("Confrontations directes")
h2h = games[games["opponent"].isin(selected)]
rows = []
for a, b in combinations(selected, 2):
    g = h2h[(h2h["team"] == a) & (h2h["opponent"] == b)]
    rows.append({"équipe 1": a, "équipe 2": b, "matchs": len(g),
                 "victoires équipe 1": int((g["outcome"] == "V").sum()),
                 "nuls": int((g["outcome"] == "N").sum()),
                 "victoires équipe 2": int((g["outcome"] == "D").sum()),
                 "buts équipe 1": int(g["goals_for"].sum()), "buts équipe 2": int(g["goals_against"].sum()),
                 "dernier match": g["date"].max().strftime("%d/%m/%Y") if len(g) else "-"})
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

pair = st.selectbox("Détail d'une confrontation", [f"{a} - {b}" for a, b in combinations(selected, 2)])
a, b = pair.split(" - ")
detail = h2h[(h2h["team"] == a) & (h2h["opponent"] == b)].sort_values("date", ascending=False)
if detail.empty:
    st.info("Pas de confrontation sur la période choisie.")
else:
    detail = detail.assign(date=detail["date"].dt.strftime("%d/%m/%Y"),
                           score=detail["goals_for"].astype(str) + " - " + detail["goals_against"].astype(str))
    st.dataframe(detail[["date", "score", "tournament", "venue"]]
                 .rename(columns={"score": f"score ({a} - {b})", "tournament": "compétition", "venue": f"terrain de {a}"}),
                 width="stretch", hide_index=True)
