from itertools import combinations

import pandas as pd
import plotly.express as px
import streamlit as st

from common import (TEAM_PALETTE, filter_long, fmt_num, load_long, period_filters, show_chart, slugify, summary,
                    team_list)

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
scope = ("_".join(selected), f"{years[0]}-{years[1]}", "filtre" if tournaments else "")
color_map = {team: TEAM_PALETTE[i % len(TEAM_PALETTE)] for i, team in enumerate(selected)}

table = pd.DataFrame({team: summary(games[games["team"] == team]) for team in selected}).T
digits = {"% victoires": 1, "Buts marqués / match": 2, "Buts encaissés / match": 2}
overview = pd.DataFrame({
    team: [fmt_num(table.loc[team, col], digits.get(col, 0)) for col in table.columns] for team in selected
}, index=pd.Index(table.columns, name="Indicateur"))
st.dataframe(overview, width="stretch")

left, right = st.columns(2)
with left:
    rates = table[["% victoires"]].reset_index(names="Équipe")
    fig = px.bar(rates, x="Équipe", y="% victoires", color="Équipe", color_discrete_map=color_map,
                 text=[fmt_num(v, 1, " %") for v in rates["% victoires"]], title="Pourcentage de victoires")
    fig.update_traces(textposition="outside", cliponaxis=False, hovertemplate="%{x} : %{y:.1f} % de victoires<extra></extra>")
    fig.update_layout(height=380, showlegend=False, margin=dict(l=10, r=10, t=50, b=10), xaxis_title=None,
                      yaxis_range=[0, max(rates["% victoires"].max() * 1.2, 10)])
    show_chart(fig, slugify("victoires", *scope), width=700)
with right:
    gpm = table[["Buts marqués / match", "Buts encaissés / match"]].reset_index(names="Équipe")
    gpm = gpm.melt("Équipe", var_name="Indicateur", value_name="Buts par match")
    gpm["Indicateur"] = gpm["Indicateur"].map({"Buts marqués / match": "marqués", "Buts encaissés / match": "encaissés"})
    fig = px.bar(gpm, x="Indicateur", y="Buts par match", color="Équipe", barmode="group",
                 color_discrete_map=color_map, title="Buts par match")
    fig.update_traces(hovertemplate="%{fullData.name} (buts %{x}) : %{y:.2f} par match<extra></extra>")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10), xaxis_title=None, legend_title=None,
                      legend=dict(orientation="h", y=-0.15))
    show_chart(fig, slugify("buts_par_match", *scope), width=700)

yearly = (games.assign(année=games["date"].dt.year, win=games["outcome"].eq("V"))
          .groupby(["team", "année"])["win"].mean().mul(100).reset_index())
yearly["rolling"] = yearly.groupby("team")["win"].transform(lambda s: s.rolling(3, min_periods=1).mean())
fig = px.line(yearly, x="année", y="rolling", color="team", color_discrete_map=color_map,
              title="Évolution du pourcentage de victoires (moyenne glissante sur 3 ans)")
fig.update_traces(hovertemplate="%{fullData.name}, %{x} : %{y:.1f} % de victoires<extra></extra>")
fig.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10), legend_title=None,
                  xaxis_title="Année", yaxis_title="% de victoires")
show_chart(fig, slugify("evolution_victoires", *scope))

st.subheader("Confrontations directes")
h2h = games[games["opponent"].isin(selected)]
rows = []
for a, b in combinations(selected, 2):
    g = h2h[(h2h["team"] == a) & (h2h["opponent"] == b)]
    wins, draws, losses = (g["outcome"] == "V").sum(), (g["outcome"] == "N").sum(), (g["outcome"] == "D").sum()
    rows.append({"Affiche": f"{a} - {b}", "Matchs": len(g),
                 "Bilan (V / N / D)": f"{wins} / {draws} / {losses}",
                 "Buts": f"{g['goals_for'].sum()} - {g['goals_against'].sum()}",
                 "Dernier match": g["date"].max().strftime("%d/%m/%Y") if len(g) else "-"})
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
st.caption("Le bilan et les buts sont donnés du point de vue de la première équipe de l'affiche.")

pair = st.selectbox("Détail d'une confrontation", [f"{a} - {b}" for a, b in combinations(selected, 2)])
a, b = pair.split(" - ")
detail = h2h[(h2h["team"] == a) & (h2h["opponent"] == b)].sort_values("date", ascending=False)
if detail.empty:
    st.info("Pas de confrontation sur la période choisie.")
else:
    st.dataframe(pd.DataFrame({
        "Date": detail["date"].dt.strftime("%d/%m/%Y"),
        "Score": detail["goals_for"].astype(str) + " - " + detail["goals_against"].astype(str),
        "Compétition": detail["tournament"],
        f"Terrain ({a})": detail["venue"].str.capitalize(),
    }), width="stretch", hide_index=True)
