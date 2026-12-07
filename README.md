# Predicting NFL Game Injury Risk from Game Conditions

RCEL 506 Final Project - Matthew Reed and Santiago Flórez-Tascón, Rice University (Fall 2026)

- Streamlit app: https://rcel506finalpresentation.streamlit.app/
- Final presentation: `RCEL506_FinalPresentation.pdf`
- OWLET-AI evaluation: `OWLET_Q&A_FlorezTasconGamero_Santiago (1).pdf` & `Exit Interview - Matthew Reed.pdf`

## Executive Summary

### The problem
Injuries are currently one of the biggest costs in the NFL. This is because teams lose games and have to pay for rehab, the league gets pressure about the player safety, and sponsors lose exposure when their star players are out. Our question was: Can we tell before a game is played which games are going to put the most players on the injury report, and which of the causes are actually things that the league or teams can control (field surface, scheduling, rules)?

### What we did
At the midterm we were working with season totals overall, which only gave us 15 data points. Due to the feedback, for the final we changed our approach and decided to use one row per team per game. By doing this we managed to get many more rows and data points covering the 2010 to 2025 seasons, 7,829 to be exact. For each game we know the surface it was played in, whether it was indoors or outdoors, the temperature, wind, rest days, and which rule era it was played in.

We then went on to building a Poisson regression model that predicts how many new players a team will add to its injury report after a game, and also compared it against a naive baseline that just predicts the historical average every time.

### Results

| Method | Average error (MAE) | Poisson deviance |
|---|---|---|
| Naive baseline (historical average) | 1.650 | 1.198 |
| Our model (Poisson regression) | 1.590 (3.7% lower) | 1.109 (7.4% lower) |

- We tested the model on 9 seasons (2017 to 2025, 4,470 games). Each season was predicted using only the seasons before it, so the model never saw the games it was predicting. The improvement over the baseline was statistically significant (paired Wilcoxon test, p < 0.001).
- The games the model rated as the riskiest 10% averaged 4.6 new injuries per team, compared to 3.0 for the safest 10%.
- Artificial turf was linked to about 5% more lower-body injuries (p = 0.018 after correction). For the 2025 season, that works out to roughly 34 lower-body injuries that could have been avoided if those games had been on grass.
- Since the 2018 lowering-the-head rule, head injuries per game are about 34% lower (p < 0.001), after controlling for game conditions and the overall trend.
- Cold weather, short rest, and the 2024 kickoff rule were not significant once we corrected for running multiple tests. We still report them, because we decided on all five hypotheses before running the tests.

### Who this is useful for
Team medical and performance staff could use it to plan practice load and roster depth before high-risk games. The league could use it when looking at field surface policy and evaluating rule changes.

## What's in this repository

| File / folder | Description |
|---|---|
| `RCEL506_NFL_Injury_Risk_Final.ipynb` | Main notebook: loads the data, builds the dataset, runs the hypothesis tests, compares the model to the baselines, and exports the model |
| `team_games.csv` | The final dataset the notebook creates (7,829 rows) |
| `streamlit_app/` | Code for the Streamlit app (`app.py`), the exported model, and its requirements |
| `RCEL506_FinalPresentation` | Final presentation (PDF) |
| `OWLET_Q&A_FlorezTasconGamero_Santiago (1).pdf` & `Exit Interview - Matthew Reed.pdf` | One-page OWLET-AI performance evaluation |
| `requirements.txt` | Python packages needed to run the notebook |

## Data
All the data is public and comes from nflverse. The notebook downloads it automatically, so nothing needs to be downloaded by hand.
- Weekly injury reports (2009-2025): https://github.com/nflverse/nflverse-data/releases/tag/injuries
- Game schedule with surface, roof, weather and rest days: https://github.com/nflverse/nflverse-data/releases/tag/schedules

What we predict: the number of players who show up on a team's next injury report but were not on it before the game. We left out listings for illness, rest, and personal reasons.

## How to run it

Google Colab (easiest): open `RCEL506_NFL_Injury_Risk_Final.ipynb` in Colab and click Runtime > Run all. It takes about a minute.

Running it locally:
    pip install -r requirements.txt
    jupyter notebook RCEL506_NFL_Injury_Risk_Final.ipynb

Section 0 of the notebook has the main settings (test seasons, cold temperature threshold, short rest definition, significance level), so you can change them and re-run.

Running the app locally:
    cd streamlit_app
    pip install -r requirements.txt
    streamlit run app.py

## Methods
Before running any tests, we wrote down five hypotheses: turf, cold weather, short rest, the 2024 kickoff rule, and the 2018 helmet rule. We tested each one with a Poisson regression that controls for the other game conditions and for the team, and used a Holm correction since we ran five tests. This was part of addressing the p-hacking feedback from our midterm.

For prediction we compared four options: the historical average, last season's average, Poisson regression, and a gradient boosting model tuned with cross-validation. Gradient boosting and Poisson regression performed almost the same, so we chose Poisson regression because its results are much easier to explain (for example, "turf adds about 5% more lower-body injuries").

## Limitations
- The data comes from official injury reports, not medical records. Players who are placed directly on injured reserve might not show up.
- Our results show associations, not cause and effect. For example, the helmet rule came around the same time as better helmets and new concussion protocols.
- A lot of what happens in a single game is random, so the model is better for ranking risk across a season than for predicting one specific game.
