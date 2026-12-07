# RCEL 506 Final Project - NFL injury risk app (Matthew Reed & Santiago Florez-Tascon)
# Uses the Poisson regression from the notebook (model.json) to predict new injuries after a game

import json, os
import numpy as np
import pandas as pd
import streamlit as st

folder = os.path.dirname(os.path.abspath(__file__))
model = json.load(open(os.path.join(folder, "model.json")))
teams = pd.read_csv(os.path.join(folder, "team_form.csv")).set_index("franchise")
coefs, league_avg = model["coefficients"], model["league_avg_last_season"]


def predict(x):
    # poisson regression: exp(intercept + sum of coef * value)
    return np.exp(model["intercept"] + sum(coefs[f] * x[f] for f in model["features"]))


st.set_page_config(page_title="NFL Game Injury Risk", layout="wide")
st.title("NFL Game Injury Risk")
st.write("Predicted new players on a team's injury report after a game. Trained on 7,829 team-games (2010-2025).")
tab1, tab2, tab3 = st.tabs(["Predict a game", "Hypothesis results", "Model performance"])

with tab1:
    col1, col2 = st.columns(2)
    team = col1.selectbox("Team", sorted(teams.index))
    team_avg = float(teams.loc[team, "team_season_avg"])
    turf = col1.radio("Surface", ["Grass", "Turf"], horizontal=True) == "Turf"
    indoor = col1.radio("Stadium", ["Outdoors", "Dome / closed roof"], horizontal=True) != "Outdoors"
    temp = 70 if indoor else col1.slider("Temperature (F)", -5, 100, 60)
    wind = 0 if indoor else col1.slider("Wind (mph)", 0, 30, 8)
    home = col1.checkbox("Home game", value=True)
    division = col1.checkbox("Division game")
    week = col1.slider("Week", 1, 18, 8)
    rest = col1.slider("Days of rest before the game", 4, 14, 7)
    next_game = col1.slider("Days until next game", 4, 14, 7)
    on_report = col1.slider("Players already on the injury report", 0, 25, 8)
    last4 = col1.slider("Avg new injuries, team's last 4 games", 0.0, 10.0, round(team_avg, 1), 0.1)
    season = col1.selectbox("Season", [2026, 2025])

    x = {"turf": int(turf), "indoor": int(indoor), "cold": int(not indoor and temp < 50), "wind": wind,
         "short_rest": int(rest <= 4), "days_to_next": next_game, "home": int(home), "div_game": int(division),
         "week": week, "season_trend": season - 2009, "helmet_rule_2018": 1, "kickoff_2024": 1,
         "on_report_entering": on_report, "team_last4": last4, "team_prev_season": team_avg,
         "league_prev_season": league_avg}
    pred = predict(x)
    decile = int(np.searchsorted(model["risk_deciles"], pred)) + 1  # 1 = safest, 10 = riskiest

    col2.metric("Expected new injuries", round(pred, 2), f"{pred - league_avg:+.2f} vs league avg")
    col2.metric("Risk decile", f"{decile} / 10")
    if decile >= 9:
        col2.error("High risk game: lighter practice, backups ready, more medical staff")
    elif decile >= 5:
        col2.warning("Moderate risk game")
    else:
        col2.success("Low risk game")
    pred_other = predict({**x, "turf": 1 - x["turf"]})
    col2.write(f"Same game on {'grass' if turf else 'turf'}: {pred_other:.2f} ({pred_other - pred:+.2f})")

with tab2:
    hyp = pd.DataFrame(model["hypotheses"])
    hyp["Effect (%)"] = ((hyp["Rate ratio"] - 1) * 100).round(1)
    st.subheader("Our 5 hypotheses (set before testing, Holm correction)")
    st.dataframe(hyp[["ID", "Hypothesis", "Effect (%)", "p-value", "p (Holm)", "Verdict"]].round(4), hide_index=True)

with tab3:
    st.subheader("Model vs baseline (2017-2025, each season predicted from earlier seasons only)")
    st.dataframe(pd.DataFrame(model["test_results"]).T.round(3))
    st.write("Limits: reported injuries (not diagnoses), associations (not causes). "
             "Better for ranking risk across a season than predicting one game.")
