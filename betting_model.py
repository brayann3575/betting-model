import pandas as pd
import numpy as np
from scipy.stats import poisson

# Load data
df = pd.read_csv("data/matches.csv")

# -----------------------------
# FORM CALCULATION
# -----------------------------
def calculate_form(df, team, last_n=10):
    matches = df[(df["HomeTeam"] == team) | (df["AwayTeam"] == team)]
    matches = matches.tail(last_n)

    scored = 0
    conceded = 0

    for _, row in matches.iterrows():
        if row["HomeTeam"] == team:
            scored += row["HomeGoals"]
            conceded += row["AwayGoals"]
        else:
            scored += row["AwayGoals"]
            conceded += row["HomeGoals"]

    form_diff = scored - conceded
    form_multiplier = 1 + (form_diff / 40)
    form_multiplier = max(0.75, min(form_multiplier, 1.25))

    return form_multiplier


# -----------------------------
# TEAM STRENGTHS (UPGRADED)
# -----------------------------
def build_team_strength(df):
    teams = sorted(set(df["HomeTeam"]).union(df["AwayTeam"]))

    stats = {
        t: {
            "home_attack": 1.0,
            "home_defense": 1.0,
            "away_attack": 1.0,
            "away_defense": 1.0
        }
        for t in teams
    }

    for t in teams:

        home = df[df["HomeTeam"] == t]
        away = df[df["AwayTeam"] == t]

        # Home performance
        if len(home) > 0:
            stats[t]["home_attack"] = np.mean(home["HomeGoals"])
            stats[t]["home_defense"] = max(0.1, np.mean(home["AwayGoals"]))

        # Away performance
        if len(away) > 0:
            stats[t]["away_attack"] = np.mean(away["AwayGoals"])
            stats[t]["away_defense"] = max(0.1, np.mean(away["HomeGoals"]))

    return stats


team_stats = build_team_strength(df)


# -----------------------------
# POISSON MODEL (UPGRADED)
# -----------------------------
def predict_match_poisson(home, away):
    hA = team_stats[home]["home_attack"]
    hD = team_stats[home]["home_defense"]
    aA = team_stats[away]["away_attack"]
    aD = team_stats[away]["away_defense"]

    # Form influence
    home_form = calculate_form(df, home)
    away_form = calculate_form(df, away)

    hA *= home_form
    aA *= away_form

    # Home advantage constant
    home_advantage = 1.18

    exp_home = hA * aD * home_advantage
    exp_away = aA * hD

    return exp_home, exp_away


def match_probabilities(exp_home, exp_away, max_goals=6):
    matrix = []
    for hg in range(max_goals + 1):
        row = []
        for ag in range(max_goals + 1):
            p = poisson.pmf(hg, exp_home) * poisson.pmf(ag, exp_away)
            row.append(p)
        matrix.append(row)

    home_win = sum(matrix[h][a] for h in range(7) for a in range(7) if h > a)
    draw = sum(matrix[h][a] for h in range(7) for a in range(7) if h == a)
    away_win = 1 - home_win - draw

    return matrix, home_win, draw, away_win


# -----------------------------
# BETTING TOOLS
# -----------------------------
def prob_to_odds(prob):
    return round(1 / prob, 2) if prob > 0 else None


def value_bets(model_home, model_draw, model_away, book_home, book_draw, book_away):
    return {
        "Home Edge": round(model_home - 1/book_home, 4),
        "Draw Edge": round(model_draw - 1/book_draw, 4),
        "Away Edge": round(model_away - 1/book_away, 4),
    }


# -----------------------------
# MAIN PREDICTION FUNCTION
# -----------------------------
def predict_match(home, away, book_home=2.50, book_draw=3.20, book_away=2.90):
    exp_home, exp_away = predict_match_poisson(home, away)
    _, p_home, p_draw, p_away = match_probabilities(exp_home, exp_away)

    print(f"\n--- {home} vs {away} ---")
    print("Expected Goals:")
    print(" Home:", round(exp_home, 3))
    print(" Away:", round(exp_away, 3))

    print("\nModel Probabilities:")
    print(" Home:", round(p_home, 3))
    print(" Draw:", round(p_draw, 3))
    print(" Away:", round(p_away, 3))

    print("\nFair Odds:")
    print(" Home:", prob_to_odds(p_home))
    print(" Draw:", prob_to_odds(p_draw))
    print(" Away:", prob_to_odds(p_away))

    print("\nBookmaker Odds:")
    print(" Home:", book_home)
    print(" Draw:", book_draw)
    print(" Away:", book_away)

    edges = value_bets(p_home, p_draw, p_away, book_home, book_draw, book_away)
    print("\nValue Bet Edges (positive = good):")
    for market, val in edges.items():
        print(" ", market, ":", val)

    return p_home, p_draw, p_away


# -----------------------------
# SAMPLE CALLS
# -----------------------------
predict_match("Arsenal", "Chelsea")
predict_match("Barcelona", "Real Madrid")
