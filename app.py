"""
IPL Win Predictor - Flask app
Run:
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""
import json
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "model", "win_predictor.pkl")
META_PATH = os.path.join(BASE_DIR, "model", "teams.json")

app = Flask(__name__)

model = None
meta = {}


def load_artifacts():
    global model, meta
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "model/win_predictor.pkl not found. Run `python train_model.py` first."
        )
    model = joblib.load(MODEL_PATH)
    with open(META_PATH) as f:
        meta = json.load(f)


@app.route("/")
def index():
    return render_template("index.html", teams=meta.get("teams", []), cities=meta.get("cities", []))


@app.route("/api/meta")
def api_meta():
    return jsonify(meta)


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)

    try:
        batting_team = data["batting_team"]
        bowling_team = data["bowling_team"]
        city = data["city"]
        target = float(data["target"])
        current_score = float(data["current_score"])
        overs_completed = float(data["overs_completed"])
        wickets_fallen = int(data["wickets_fallen"])
    except (KeyError, ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid or missing input: {e}"}), 400

    if batting_team == bowling_team:
        return jsonify({"error": "Batting and bowling team must be different."}), 400
    if not (0 <= overs_completed <= 20):
        return jsonify({"error": "Overs completed must be between 0 and 20."}), 400
    if not (0 <= wickets_fallen <= 9):
        return jsonify({"error": "Wickets fallen must be between 0 and 9."}), 400

    balls_bowled = round(overs_completed * 6)
    balls_left = max(120 - balls_bowled, 0)
    runs_left = max(target - current_score, 0)
    wickets_left = 10 - wickets_fallen
    crr = current_score / (balls_bowled / 6) if balls_bowled > 0 else 0.0
    rrr = (runs_left * 6 / balls_left) if balls_left > 0 else 99.0

    # Already-decided situations: short-circuit the model
    if runs_left <= 0:
        return jsonify({
            "batting_team": batting_team, "bowling_team": bowling_team,
            "batting_win_pct": 100.0, "bowling_win_pct": 0.0,
            "runs_left": 0, "balls_left": balls_left, "wickets_left": wickets_left,
            "crr": round(crr, 2), "rrr": 0.0, "decided": True,
        })
    if wickets_left <= 0 or balls_left <= 0:
        return jsonify({
            "batting_team": batting_team, "bowling_team": bowling_team,
            "batting_win_pct": 0.0, "bowling_win_pct": 100.0,
            "runs_left": int(runs_left), "balls_left": balls_left, "wickets_left": max(wickets_left, 0),
            "crr": round(crr, 2), "rrr": round(rrr, 2) if balls_left > 0 else 0.0, "decided": True,
        })

    X = pd.DataFrame([{
        "batting_team": batting_team,
        "bowling_team": bowling_team,
        "city": city,
        "runs_left": runs_left,
        "balls_left": balls_left,
        "wickets_left": wickets_left,
        "target": target,
        "crr": crr,
        "rrr": rrr,
    }])

    proba = model.predict_proba(X)[0]
    # class 1 = batting team wins, class 0 = bowling team wins
    classes = list(model.classes_)
    batting_win = proba[classes.index(1)] * 100
    bowling_win = proba[classes.index(0)] * 100

    return jsonify({
        "batting_team": batting_team,
        "bowling_team": bowling_team,
        "batting_win_pct": round(float(batting_win), 1),
        "bowling_win_pct": round(float(bowling_win), 1),
        "runs_left": int(runs_left),
        "balls_left": int(balls_left),
        "wickets_left": int(wickets_left),
        "crr": round(crr, 2),
        "rrr": round(rrr, 2),
        "decided": False,
    })


if __name__ == "__main__":
    load_artifacts()
    app.run(debug=True, port=5000)
else:
    load_artifacts()
