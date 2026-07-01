"""
IPL Match Winner / Win-Probability Model Trainer
--------------------------------------------------
Builds a "second innings win probability" model from historical IPL data
(matches.csv + deliveries.csv), the same style of model broadcasters show
during a run-chase: given the match situation (target, current score,
wickets, overs), predict the chasing team's chance of winning.

Run:
    python train_model.py

Outputs:
    model/win_predictor.pkl   -> trained sklearn Pipeline
    model/teams.json          -> list of teams / cities for the frontend dropdowns
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import joblib

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
os.makedirs(MODEL_DIR, exist_ok=True)

# Team name normalization -> keeps historical renamed franchises consistent
TEAM_RENAME = {
    "Delhi Daredevils": "Delhi Capitals",
    "Deccan Chargers": "Sunrisers Hyderabad",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
}

CONSISTENT_TEAMS = [
    "Chennai Super Kings", "Delhi Capitals", "Kings XI Punjab",
    "Kolkata Knight Riders", "Mumbai Indians", "Rajasthan Royals",
    "Royal Challengers Bangalore", "Sunrisers Hyderabad",
]


def load_data():
    matches = pd.read_csv(os.path.join(DATA_DIR, "matches.csv"))
    deliveries = pd.read_csv(os.path.join(DATA_DIR, "deliveries.csv"))
    return matches, deliveries


def build_dataset(matches: pd.DataFrame, deliveries: pd.DataFrame) -> pd.DataFrame:
    matches = matches.copy()
    deliveries = deliveries.copy()

    # Normalize renamed franchises so history from all seasons counts together
    for col in ["team1", "team2", "winner"]:
        matches[col] = matches[col].replace(TEAM_RENAME)
    for col in ["batting_team", "bowling_team"]:
        deliveries[col] = deliveries[col].replace(TEAM_RENAME)

    # Only keep normal-result matches (drop ties / no-result / D-L revised games,
    # since those don't have a clean chase target)
    matches = matches[(matches["result"] == "normal") & (matches["dl_applied"] == 0)]
    matches = matches[matches["team1"].isin(CONSISTENT_TEAMS) & matches["team2"].isin(CONSISTENT_TEAMS)]

    # First-innings total per match -> the target the 2nd innings is chasing
    first_innings = deliveries[deliveries["inning"] == 1]
    target_totals = first_innings.groupby("match_id")["total_runs"].sum().reset_index()
    target_totals.columns = ["match_id", "first_innings_total"]

    matches = matches.merge(target_totals, left_on="id", right_on="match_id", how="inner")
    matches["city"] = matches["city"].fillna("Unknown")

    # Only second-innings deliveries: this is the chase we model
    second_innings = deliveries[deliveries["inning"] == 2].merge(
        matches[["id", "city", "winner", "first_innings_total"]],
        left_on="match_id", right_on="id", how="inner",
    )
    second_innings = second_innings[
        second_innings["batting_team"].isin(CONSISTENT_TEAMS)
        & second_innings["bowling_team"].isin(CONSISTENT_TEAMS)
    ]

    rows = []
    for match_id, grp in second_innings.groupby("match_id"):
        grp = grp.sort_values(["over", "ball"])
        target = int(grp["first_innings_total"].iloc[0]) + 1
        winner = grp["winner"].iloc[0]
        batting_team = grp["batting_team"].iloc[0]
        bowling_team = grp["bowling_team"].iloc[0]
        city = grp["city"].iloc[0]

        cum_runs = 0
        cum_wickets = 0
        balls_bowled = 0

        for _, ball in grp.iterrows():
            cum_runs += int(ball["total_runs"])
            balls_bowled += 1
            if pd.notna(ball["player_dismissed"]):
                cum_wickets += 1

            # Skip the very first couple of balls: crr is noisy/undefined
            if balls_bowled < 6:
                continue

            runs_left = target - cum_runs
            balls_left = max(120 - balls_bowled, 0)
            wickets_left = 10 - cum_wickets
            crr = cum_runs / (balls_bowled / 6)
            rrr = (runs_left * 6 / balls_left) if balls_left > 0 else 0

            if runs_left <= 0 or wickets_left <= 0 or balls_left < 0:
                continue

            rows.append({
                "batting_team": batting_team,
                "bowling_team": bowling_team,
                "city": city,
                "runs_left": runs_left,
                "balls_left": balls_left,
                "wickets_left": wickets_left,
                "target": target,
                "crr": round(crr, 2),
                "rrr": round(rrr, 2),
                "result": 1 if winner == batting_team else 0,
            })

    df = pd.DataFrame(rows)
    return df


def train():
    print("Loading raw data...")
    matches, deliveries = load_data()

    print("Engineering ball-by-ball win-probability dataset...")
    df = build_dataset(matches, deliveries)
    print(f"Dataset shape: {df.shape}")
    print(df["result"].value_counts(normalize=True))

    X = df.drop("result", axis=1)
    y = df["result"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    categorical = ["batting_team", "bowling_team", "city"]
    numeric = ["runs_left", "balls_left", "wickets_left", "target", "crr", "rrr"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ],
        remainder="passthrough",
    )

    candidates = {
        "logistic_regression": Pipeline(steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=1000)),
        ]),
        "random_forest": Pipeline(steps=[
            ("prep", preprocessor),
            ("clf", RandomForestClassifier(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)),
        ]),
    }

    best_name, best_pipe, best_auc = None, None, -1
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, preds)
        auc = roc_auc_score(y_test, proba)
        print(f"[{name}] accuracy={acc*100:.2f}%  roc_auc={auc:.4f}")
        if auc > best_auc:
            best_name, best_pipe, best_auc = name, pipe, auc

    print(f"\nBest model: {best_name} (roc_auc={best_auc:.4f}) -> saving")
    joblib.dump(best_pipe, os.path.join(MODEL_DIR, "win_predictor.pkl"))

    meta = {
        "teams": CONSISTENT_TEAMS,
        "cities": sorted(df["city"].unique().tolist()),
        "best_model": best_name,
        "roc_auc": round(best_auc, 4),
    }
    with open(os.path.join(MODEL_DIR, "teams.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("Saved model/win_predictor.pkl and model/teams.json")


if __name__ == "__main__":
    train()
