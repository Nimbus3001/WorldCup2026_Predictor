import pandas as pd

def get_latest_features(team_a, team_b, team_stats, elo, neutral=True):
    return pd.DataFrame([{
        "home_avg_scored": team_stats[team_a]["scored"] / max(1, team_stats[team_a]["matches"]),
        "home_avg_conceded": team_stats[team_a]["conceded"] / max(1, team_stats[team_a]["matches"]),
        "away_avg_scored": team_stats[team_b]["scored"] / max(1, team_stats[team_b]["matches"]),
        "away_avg_conceded": team_stats[team_b]["conceded"] / max(1, team_stats[team_b]["matches"]),
        "neutral": int(neutral),
        "home_elo": elo[team_a],
        "away_elo": elo[team_b]
    }])


def predict_match(team_a, team_b, model, team_stats, elo, neutral=True):
    X = get_latest_features(team_a, team_b, team_stats, elo, neutral)
    p = model.predict_proba(X)[0]

    return {
        "home_win_prob": float(p[2]),
        "draw_prob": float(p[1]),
        "away_win_prob": float(p[0]),
        "predicted_winner": (
            team_a if p[2] > p[0] and p[2] > p[1]
            else team_b if p[0] > p[2] and p[0] > p[1]
            else "Draw"
        )
    }
