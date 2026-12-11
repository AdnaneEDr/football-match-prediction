import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import COLORS, OUTCOME_LABELS, filter_long, fmt_float, fmt_int, load_long, period_filters, summary, team_list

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
row1[0].metric("Matchs", fmt_int(s["Matchs"]))
row1[1].metric("Victoires", fmt_int(s["Victoires"]), f"{fmt_float(s['% victoires'], 1)} %", delta_color="off", delta_arrow="off")
row1[2].metric("Nuls / défaites", f"{fmt_int(s['Nuls'])} / {fmt_int(s['Défaites'])}")
row2[0].metric("Buts marqués", fmt_int(s["Buts marqués"]), f"{fmt_float(s['Buts marqués / match'])} / match", delta_color="off", delta_arrow="off")
row2[1].metric("Buts encaissés", fmt_int(s["Buts encaissés"]), f"{fmt_float(s['Buts encaissés / match'])} / match", delta_color="off", delta_arrow="off")
row2[2].metric("Différence de buts", f"{s['Buts marqués'] - s['Buts encaissés']:+d}")

span = years[1] - years[0]
freq = "Y" if span > 12 else "Q" if span > 3 else "M"
freq_label = {"Y": "année", "Q": "trimestre", "M": "mois"}[freq]
period = games["date"].dt.to_period(freq).dt.to_timestamp()

left, right = st.columns([3, 2])
with left:
    by_period = games.groupby([period, "outcome"]).size().unstack(fill_value=0).reindex(columns=["V", "N", "D"], fill_value=0)
    fig = go.Figure()
    for outcome in ["V", "N", "D"]:
        fig.add_bar(x=by_period.index, y=by_period[outcome], name=OUTCOME_LABELS[outcome], marker_color=COLORS[outcome])
    fig.update_layout(barmode="stack", title=f"Résultats par {freq_label}", height=380,
                      margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.15), yaxis_title="matchs")
    st.plotly_chart(fig, width="stretch")
with right:
    shares = games["outcome"].value_counts().reindex(["V", "N", "D"], fill_value=0)
    fig = px.pie(values=shares.values, names=[OUTCOME_LABELS[k] for k in shares.index], hole=0.55,
                 color=[OUTCOME_LABELS[k] for k in shares.index],
                 color_discrete_map={OUTCOME_LABELS[k]: COLORS[k] for k in COLORS}, title="Répartition des résultats")
    fig.update_traces(textinfo="percent+label", sort=False)
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10), showlegend=False)
    st.plotly_chart(fig, width="stretch")

goals = games.groupby(period)[["goals_for", "goals_against"]].mean().reset_index(names="période")
goals = goals.melt("période", var_name="type", value_name="buts par match")
goals["type"] = goals["type"].map({"goals_for": "marqués", "goals_against": "encaissés"})
fig = px.line(goals, x="période", y="buts par match", color="type", markers=True,
              color_discrete_map={"marqués": "#2a9d8f", "encaissés": "#e76f51"},
              title=f"Buts marqués et encaissés par match ({freq_label})")
fig.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10), legend_title=None, xaxis_title=None)
st.plotly_chart(fig, width="stretch")

left, right = st.columns(2)
with left:
    st.subheader("Par compétition")
    by_tournament = (games.groupby("tournament")
                     .agg(matchs=("outcome", "size"),
                          victoires=("outcome", lambda o: (o == "V").sum()),
                          nuls=("outcome", lambda o: (o == "N").sum()),
                          défaites=("outcome", lambda o: (o == "D").sum()),
                          buts_pour=("goals_for", "sum"),
                          buts_contre=("goals_against", "sum"))
                     .sort_values("matchs", ascending=False)
                     .rename(columns={"buts_pour": "buts pour", "buts_contre": "buts contre"})
                     .rename_axis("compétition"))
    by_tournament["% victoires"] = (by_tournament["victoires"] / by_tournament["matchs"] * 100).round(1)
    st.dataframe(by_tournament, width="stretch", height=320)
with right:
    st.subheader("Domicile, extérieur, neutre")
    by_venue = pd.DataFrame({v: summary(g) for v, g in games.groupby("venue")}).T
    by_venue = by_venue[["Matchs", "% victoires", "Buts marqués / match", "Buts encaissés / match"]].rename_axis("terrain")
    st.dataframe(by_venue.style.format({"Matchs": "{:.0f}", "% victoires": "{:.1f}",
                                        "Buts marqués / match": "{:.2f}", "Buts encaissés / match": "{:.2f}"}),
                 width="stretch")

st.subheader("Derniers matchs")
last = games.sort_values("date", ascending=False).head(15)
last = last.assign(date=last["date"].dt.strftime("%d/%m/%Y"), score=last["goals_for"].astype(str) + " - " + last["goals_against"].astype(str),
                   résultat=last["outcome"].map(OUTCOME_LABELS).str[:-1])
st.dataframe(last[["date", "opponent", "score", "résultat", "tournament", "venue"]]
             .rename(columns={"opponent": "adversaire", "tournament": "compétition", "venue": "terrain"}),
             width="stretch", hide_index=True)
