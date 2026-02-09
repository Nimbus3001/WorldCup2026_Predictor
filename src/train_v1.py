import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score

INITIAL_ELO = 1500
K = 20

# -------------------------
# Load & preprocess data
# -------------------------
df = pd.read_csv("../data/results.csv")
df["date"] = pd.to_datetime(df["date"])
df = df[df["date"] >= "1998-01-01"].reset_index(drop=True)

# Recency + tournament weights
CURRENT_YEAR = df["date"].dt.year.max()
LAMBDA = 0.1

df["recency_weight"] = np.exp(-LAMBDA * (CURRENT_YEAR - df["date"].dt.year))

def tournament_weight(t):
    if "World Cup" in t:
        return 3.0
    elif "Copa América" in t or "UEFA Euro" in t:
        return 2.5
    elif "qualification" in t.lower():
        return 2.0
    elif "Friendly" in t:
        return 0.5
    else:
        return 1.0

df["tournament_weight"] = df["tournament"].apply(tournament_weight)
df["sample_weight"] = df["recency_weight"] * df["tournament_weight"]

# Target
def get_result(row):
    if row["home_score"] > row["away_score"]:
        return 2
    elif row["home_score"] < row["away_score"]:
        return 0
    else:
        return 1

df["result"] = df.apply(get_result, axis=1)
df = df.sort_values("date").reset_index(drop=True)

# -------------------------
# Feature construction + Elo
# -------------------------
def expected_score(a, b):
    return 1 / (1 + 10 ** ((b - a) / 400))

team_stats = {}
elo = {}
rows = []

for _, row in df.iterrows():
    home, away = row["home_team"], row["away_team"]

    for team in (home, away):
        if team not in team_stats:
            team_stats[team] = {"scored": 0, "conceded": 0, "matches": 0}
        if team not in elo:
            elo[team] = INITIAL_ELO

    rows.append({
        "home_avg_scored": team_stats[home]["scored"] / max(1, team_stats[home]["matches"]),
        "home_avg_conceded": team_stats[home]["conceded"] / max(1, team_stats[home]["matches"]),
        "away_avg_scored": team_stats[away]["scored"] / max(1, team_stats[away]["matches"]),
        "away_avg_conceded": team_stats[away]["conceded"] / max(1, team_stats[away]["matches"]),
        "neutral": int(row["neutral"]),
        "home_elo": elo[home],
        "away_elo": elo[away],
        "result": row["result"]
    })

    # update stats
    team_stats[home]["scored"] += row["home_score"]
    team_stats[home]["conceded"] += row["away_score"]
    team_stats[home]["matches"] += 1

    team_stats[away]["scored"] += row["away_score"]
    team_stats[away]["conceded"] += row["home_score"]
    team_stats[away]["matches"] += 1

    # update Elo
    h_exp = expected_score(elo[home], elo[away])
    a_exp = 1 - h_exp

    if row["home_score"] > row["away_score"]:
        h_act, a_act = 1, 0
    elif row["home_score"] < row["away_score"]:
        h_act, a_act = 0, 1
    else:
        h_act = a_act = 0.5

    elo[home] += K * (h_act - h_exp)
    elo[away] += K * (a_act - a_exp)

feature_df = pd.DataFrame(rows)

# -------------------------
# Train model
# -------------------------
X = feature_df.drop("result", axis=1)
y = feature_df["result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    random_state=42
)

model.fit(X_train, y_train, sample_weight=df.loc[X_train.index, "sample_weight"])
print("Accuracy:", accuracy_score(y_test, model.predict(X_test)))

# Calibration
calibrated_model = CalibratedClassifierCV(
    estimator=RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        random_state=42
    ),
    method="sigmoid",
    cv=5
)

calibrated_model.fit(X_train, y_train)

# -------------------------
# SAVE ARTIFACTS (PERMANENT)
# -------------------------
with open("../models/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("../models/calibrated_model.pkl", "wb") as f:
    pickle.dump(calibrated_model, f)

with open("../models/team_stats.pkl", "wb") as f:
    pickle.dump(team_stats, f)

with open("../models/elo.pkl", "wb") as f:
    pickle.dump(elo, f)

print("Models and data saved.")
