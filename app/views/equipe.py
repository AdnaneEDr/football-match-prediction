import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import (COLORS, OUTCOME_LABELS, filter_long, fmt_num, load_long, period_filters, show_chart, slugify, styled,
                    summary, team_list)

st.title("Bilan d'une équipe")

long = load_long()
teams, counts = team_list()
team = st.selectbox("Équipe", teams, index=teams.index("France") if "France" in teams else 0)

games = long[long["team"] == team]
years, tournaments = period_filters(games, "team")
games = filter_long(games, years, tournaments)

if games.empty:
    st.info("Aucun match pour cette équipe avec ces filtres.")
    st.stop()

s = summary(games)
row1, row2 = st.columns(3), st.columns(3)
row1[0].metric("Matchs", fmt_num(s["Matchs"]))
row1[1].metric("Victoires", fmt_num(s["Victoires"]), fmt_num(s["% victoires"], 1, " %"), delta_color="off", delta_arrow="off")
row1[2].metric("Nuls / défaites", f"{fmt_num(s['Nuls'])} / {fmt_num(s['Défaites'])}")
row2[0].metric("Buts marqués", fmt_num(s["Buts marqués"]), fmt_num(s["Buts marqués / match"], 2, " / match"),
               delta_color="off", delta_arrow="off")
row2[1].metric("Buts encaissés", fmt_num(s["Buts encaissés"]), fmt_num(s["Buts encaissés / match"], 2, " / match"),
               delta_color="off", delta_arrow="off")
row2[2].metric("Différence de buts", ("+" if s["Buts marqués"] >= s["Buts encaissés"] else "−")
               + fmt_num(abs(s["Buts marqués"] - s["Buts encaissés"])))

scope = (team, f"{years[0]}-{years[1]}", "filtre" if tournaments else "")
span = years[1] - years[0]
freq = "Y" if span > 12 else "Q" if span > 3 else "M"
freq_label = {"Y": "année", "Q": "trimestre", "M": "mois"}[freq]
date_fmt = "%Y" if freq == "Y" else "%m/%Y"
period = games["date"].dt.to_period(freq).dt.to_timestamp()

left, right = st.columns([3, 2])
with left:
    by_period = games.groupby([period, "outcome"]).size().unstack(fill_value=0).reindex(columns=["V", "N", "D"], fill_value=0)
    fig = go.Figure()
    for outcome in ["V", "N", "D"]:
        fig.add_bar(x=by_period.index, y=by_period[outcome], name=OUTCOME_LABELS[outcome], marker_color=COLORS[outcome],
                    hovertemplate=f"%{{x|{date_fmt}}} : %{{y}} {OUTCOME_LABELS[outcome].lower()}<extra></extra>")
    fig.update_layout(barmode="stack", title=f"Résultats par {freq_label}", height=380,
                      margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.15), yaxis_title="Matchs",
                      xaxis=dict(tickformat=date_fmt))
    show_chart(fig, slugify("bilan", *scope), width=700)
with right:
    shares = games["outcome"].value_counts().reindex(["V", "N", "D"], fill_value=0)
    fig = px.pie(values=shares.values, names=[OUTCOME_LABELS[k] for k in shares.index], hole=0.55,
                 color=[OUTCOME_LABELS[k] for k in shares.index],
                 color_discrete_map={OUTCOME_LABELS[k]: COLORS[k] for k in COLORS}, title="Répartition des résultats")
    pct = [fmt_num(v, 1, " %") for v in shares / shares.sum() * 100]
    fig.update_traces(sort=False, customdata=pct, texttemplate="%{label}<br>%{customdata}",
                      hovertemplate="%{label} : %{value} matchs (%{customdata})<extra></extra>")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10), showlegend=False)
    show_chart(fig, slugify("repartition", *scope), width=500)

goals = games.groupby(period)[["goals_for", "goals_against"]].mean().reset_index(names="période")
goals = goals.melt("période", var_name="type", value_name="buts par match")
goals["type"] = goals["type"].map({"goals_for": "Marqués", "goals_against": "Encaissés"})
fig = px.line(goals, x="période", y="buts par match", color="type", markers=True,
              color_discrete_map={"Marqués": "#2a9d8f", "Encaissés": "#e76f51"},
              title=f"Buts marqués et encaissés par match ({freq_label})")
fig.update_traces(hovertemplate=f"%{{x|{date_fmt}}} : %{{y:.2f}} but(s) par match<extra>%{{fullData.name}}</extra>")
fig.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10), legend_title=None, xaxis_title=None,
                  yaxis_title="Buts par match", xaxis=dict(tickformat=date_fmt))
show_chart(fig, slugify("buts", *scope))

st.subheader("Par compétition")
by_tournament = (games.groupby("tournament")
                 .agg(Matchs=("outcome", "size"),
                      Victoires=("outcome", lambda o: (o == "V").sum()),
                      Nuls=("outcome", lambda o: (o == "N").sum()),
                      Défaites=("outcome", lambda o: (o == "D").sum()))
                 .sort_values("Matchs", ascending=False)
                 .rename_axis("Compétition"))
by_tournament["% victoires"] = by_tournament["Victoires"] / by_tournament["Matchs"] * 100
st.dataframe(styled(by_tournament, {"% victoires": 1}), width="stretch", height=320)

st.subheader("Domicile, extérieur, neutre")
by_venue = pd.DataFrame({v.capitalize(): summary(g) for v, g in games.groupby("venue")}).T
by_venue = by_venue[["Matchs", "% victoires", "Buts marqués / match", "Buts encaissés / match"]].rename_axis("Terrain")
st.dataframe(styled(by_venue, {"Matchs": 0, "% victoires": 1, "Buts marqués / match": 2, "Buts encaissés / match": 2}),
             width="stretch")

st.subheader("Derniers matchs")
last = games.sort_values("date", ascending=False).head(15)
last = pd.DataFrame({
    "Date": last["date"].dt.strftime("%d/%m/%Y"),
    "Adversaire": last["opponent"],
    "Score": last["goals_for"].astype(str) + " - " + last["goals_against"].astype(str),
    "Résultat": last["outcome"].map(OUTCOME_LABELS).str[:-1],
    "Compétition": last["tournament"],
    "Terrain": last["venue"].str.capitalize(),
})
st.dataframe(last, width="stretch", hide_index=True)
