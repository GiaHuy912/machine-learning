"""Prediction helper & CLI for UFC fight matchups using the trained model."""

from __future__ import annotations

import json
import sys
from difflib import get_close_matches
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
PROFILES_PATH = ROOT_DIR / "data" / "processed" / "fighter_profiles.csv"
MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"
FEATURES_PATH = ROOT_DIR / "models" / "feature_columns.json"
METRICS_PATH = ROOT_DIR / "models" / "model_metrics.json"

DIFF_COLS = [
    "fights",
    "wins",
    "losses",
    "win_rate",
    "win_streak",
    "lose_streak",
    "ko_rate",
    "sub_rate",
    "finish_rate",
    "avg_fight_min",
    "days_since_last",
    "age",
    "height_in",
    "reach_in",
    "weight_lbs",
    "sig_str_pm",
    "sig_str_abs_pm",
    "sig_str_acc",
    "sig_str_def",
    "total_str_pm",
    "td_pf",
    "td_acc",
    "td_def",
    "kd_pf",
    "sub_att_pf",
    "rev_pf",
    "ctrl_sec_pm",
    "recent_win_rate",
    "recent_sig_pm",
    "recent_sig_abs_pm",
    "recent_td_pf",
    "recent_ctrl_pm",
]


class UFCPredictor:
    def __init__(self) -> None:
        self.model = joblib.load(MODEL_PATH)
        with open(FEATURES_PATH, "r", encoding="utf-8") as f:
            self.feature_cols: list[str] = json.load(f)
        self.metrics: dict = {}
        if METRICS_PATH.exists():
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                self.metrics = json.load(f)

        self.profiles = pd.read_csv(PROFILES_PATH)
        self.profiles["fighter_lower"] = self.profiles["fighter"].str.lower()
        self.fighter_names: list[str] = sorted(self.profiles["fighter"].dropna().tolist())

    def resolve_name(self, query: str) -> str:
        q = query.strip().lower()
        exact = self.profiles[self.profiles["fighter_lower"] == q]
        if not exact.empty:
            return str(exact.iloc[0]["fighter"])
        contains = self.profiles[self.profiles["fighter_lower"].str.contains(q, regex=False, na=False)]
        if not contains.empty:
            # Prefer fighter with the most fights if multiple match
            best = contains.sort_values("fights", ascending=False).iloc[0]
            return str(best["fighter"])
        matches = get_close_matches(query, self.fighter_names, n=1, cutoff=0.5)
        if matches:
            return matches[0]
        raise ValueError(f"Khong tim thay vo si: '{query}'")

    def get_profile(self, name: str) -> dict[str, object]:
        resolved = self.resolve_name(name)
        row = self.profiles[self.profiles["fighter"] == resolved].iloc[0]
        return {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items() if k != "fighter_lower"}

    def _build_features(self, prof_a: dict[str, object], prof_b: dict[str, object]) -> pd.DataFrame:
        row: dict[str, float] = {}
        for col in DIFF_COLS:
            va = prof_a.get(col)
            vb = prof_b.get(col)
            if va is not None and vb is not None:
                fva, fvb = float(va), float(vb)
                row[f"diff_{col}"] = (fva - fvb) if (np.isfinite(fva) and np.isfinite(fvb)) else np.nan
            else:
                row[f"diff_{col}"] = np.nan

        row["a_fights"] = float(prof_a.get("fights") or 0.0)
        row["b_fights"] = float(prof_b.get("fights") or 0.0)
        stance_a = str(prof_a.get("stance") or "Unknown")
        stance_b = str(prof_b.get("stance") or "Unknown")
        row["a_is_southpaw"] = 1.0 if stance_a == "Southpaw" else 0.0
        row["b_is_southpaw"] = 1.0 if stance_b == "Southpaw" else 0.0
        row["same_stance"] = 1.0 if (stance_a == stance_b and stance_a != "Unknown") else 0.0
        return pd.DataFrame([[row[c] for c in self.feature_cols]], columns=self.feature_cols)

    def predict(self, fighter_a: str, fighter_b: str) -> dict[str, object]:
        prof_a = self.get_profile(fighter_a)
        prof_b = self.get_profile(fighter_b)

        x_ab = self._build_features(prof_a, prof_b)
        x_ba = self._build_features(prof_b, prof_a)

        p_ab = float(self.model.predict_proba(x_ab)[0, 1])
        p_ba = float(self.model.predict_proba(x_ba)[0, 1])
        # Symmetric average guarantees P(A beats B) + P(B beats A) == 1.0
        prob_a = 0.5 * (p_ab + (1.0 - p_ba))
        prob_b = 1.0 - prob_a

        winner = str(prof_a["fighter"]) if prob_a >= prob_b else str(prof_b["fighter"])
        confidence = max(prob_a, prob_b)

        return {
            "fighter_a": prof_a,
            "fighter_b": prof_b,
            "prob_a": round(prob_a, 4),
            "prob_b": round(prob_b, 4),
            "predicted_winner": winner,
            "confidence": round(confidence, 4),
            "model_name": self.metrics.get("best_model", "Unknown"),
        }


def main() -> None:
    if len(sys.argv) < 3:
        print('Cach dung: python models/predict.py "Fighter A" "Fighter B"')
        sys.exit(1)

    predictor = UFCPredictor()
    result = predictor.predict(sys.argv[1], sys.argv[2])
    fa = result["fighter_a"]
    fb = result["fighter_b"]
    print(f"\n========== DU DOAN ({result['model_name']}) ==========")
    print(f"{fa['fighter']} vs. {fb['fighter']}")
    print(f"  {fa['fighter']:25s}: {result['prob_a'] * 100:5.1f}%  (Record: {int(fa['wins'])}-{int(fa['losses'])}, Reach: {fa['reach_in']}\")")
    print(f"  {fb['fighter']:25s}: {result['prob_b'] * 100:5.1f}%  (Record: {int(fb['wins'])}-{int(fb['losses'])}, Reach: {fb['reach_in']}\")")
    print(f"--> Du doan thang: {result['predicted_winner']} ({result['confidence'] * 100:.1f}%)")


if __name__ == "__main__":
    main()
