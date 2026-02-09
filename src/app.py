import streamlit as st
import os
import pickle
from utils import predict_match

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "..", "models")


st.set_page_config(page_title="WC 2026 Predictor", layout="centered")
st.title("⚽ World Cup 2026 Match Predictor")

# -------------------------
# Load saved artifacts
# -------------------------
with open(os.path.join(MODELS_DIR, "calibrated_model.pkl"), "rb") as f:
    model = pickle.load(f)

with open(os.path.join(MODELS_DIR, "team_stats.pkl"), "rb") as f:
    team_stats = pickle.load(f)

with open(os.path.join(MODELS_DIR, "elo.pkl"), "rb") as f:
    elo = pickle.load(f)


teams = sorted(team_stats.keys())

# -------------------------
# UI
# -------------------------
team_a = st.selectbox("Team A", teams, index=teams.index("England"))
team_b = st.selectbox("Team B", teams, index=teams.index("Croatia"))

neutral = st.checkbox("Neutral venue", value=True)

if st.button("Predict"):
    result = predict_match(
        team_a,
        team_b,
        model,
        team_stats,
        elo,
        neutral
    )

    st.subheader(f"{team_a} vs {team_b}")
    st.write(f"**{team_a} win:** {result['home_win_prob']*100:.2f}%")
    st.write(f"**Draw:** {result['draw_prob']*100:.2f}%")
    st.write(f"**{team_b} win:** {result['away_win_prob']*100:.2f}%")

    st.success(f"Prediction: **{result['predicted_winner']}**")
