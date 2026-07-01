# IPL Run-Chase Win Predictor

An interactive, browser-based tool that predicts an IPL chasing team's win
probability from the current match situation (target, score, overs,
wickets) — the same kind of "win probability bar" you see on TV broadcasts.

It's trained on the ball-by-ball IPL dataset you provided (`matches.csv` +
`deliveries.csv`, seasons 2008–2017).

> **Note:** the notebook you originally attached (`Copy_of_IPL_Prediction_Model_Training.ipynb`)
> predicts a **1st-innings final score** (a number like "178"), not a winner.
> Since you asked for a **winning-team / win-percentage** tool, this project
> builds a different but related model: a **2nd-innings win-probability
> classifier**, using the same two CSVs. If you actually wanted the score
> predictor turned into an app instead, say so and I'll build that version too.

## Project structure

```
ipl-win-predictor/
├── app.py                 # Flask server (backend + API)
├── train_model.py         # Builds the dataset and trains the model
├── requirements.txt
├── data/
│   ├── matches.csv
│   └── deliveries.csv
├── model/                 # created by train_model.py
│   ├── win_predictor.pkl
│   └── teams.json
├── templates/
│   └── index.html         # the web page
└── static/
    ├── style.css
    └── script.js
```

## 1. Open the project in VS Code

Unzip/copy the `ipl-win-predictor` folder anywhere, then in VS Code:
`File → Open Folder…` → select `ipl-win-predictor`.

## 2. Create a virtual environment (recommended)

Open a terminal in VS Code (`` Ctrl+` ``) and run:

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 4. Train the model

This reads `data/matches.csv` and `data/deliveries.csv`, engineers the
win-probability dataset, trains Logistic Regression and Random Forest,
picks the better one, and saves it to `model/win_predictor.pkl`.

```bash
python train_model.py
```

You should see output like:

```
[logistic_regression] accuracy=80.93%  roc_auc=0.8949
[random_forest] accuracy=93.88%  roc_auc=0.9883
Best model: random_forest (roc_auc=0.9883) -> saving
```

(You only need to re-run this if you change the data or the feature logic —
the trained model is reused every time you start the app.)

## 5. Run the app

```bash
python app.py
```

Then open your browser to:

```
http://127.0.0.1:5000
```

You'll see the scoreboard-style page. Pick the batting/bowling teams and
venue city, enter the target, current score, overs completed and wickets
fallen, then click **Get win probability**. The floodlight bar animates to
show each team's live win percentage, plus runs needed / balls left / current
& required run rate.

## How the model works

For every ball of every 2nd innings in the dataset, the model sees a
snapshot of the chase:

| Feature | Meaning |
|---|---|
| `batting_team`, `bowling_team`, `city` | who's playing, where |
| `runs_left` | target − current score |
| `balls_left` | balls remaining in the innings |
| `wickets_left` | 10 − wickets fallen |
| `target` | 1st innings total + 1 |
| `crr` | current run rate |
| `rrr` | required run rate |

...labeled with whether the batting (chasing) team **actually went on to
win** that match. A Random Forest classifier learns the relationship between
match situation and outcome, so at inference time it outputs a probability
(win %) rather than a hard prediction.

## Retraining with more/different data

Drop updated `matches.csv` / `deliveries.csv` into `data/` (same column
names) and re-run `python train_model.py` — it will overwrite the model.

## Limitations

- Trained on 2008–2017 data (8 "consistent" franchises); teams that
  rebranded (e.g. Delhi Daredevils → Delhi Capitals) are merged.
- Doesn't account for player-level strength, pitch conditions on the day,
  weather, or injuries — it only reasons from match-state numbers.
- This is a probabilistic estimate for exploration/learning purposes, not a
  betting or professional forecasting tool.
