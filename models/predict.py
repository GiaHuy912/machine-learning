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
DATASET_PATH = ROOT_DIR / "data" / "processed" / "ufc_ml_dataset.csv"
MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"
FEATURES_PATH = ROOT_DIR / "models" / "feature_columns.json"
METRICS_PATH = ROOT_DIR / "models" / "model_metrics.json"

DIVISION_WEIGHT_LBS: dict[str, float] = {
    "Women's Strawweight": 115.0,
    "Strawweight": 115.0,
    "Women's Flyweight": 125.0,
    "Flyweight": 125.0,
    "Women's Bantamweight": 135.0,
    "Bantamweight": 135.0,
    "Women's Featherweight": 145.0,
    "Featherweight": 145.0,
    "Lightweight": 155.0,
    "Welterweight": 170.0,
    "Middleweight": 185.0,
    "Light Heavyweight": 205.0,
    "Heavyweight": 265.0,
}

ALL_DIVISIONS: list[str] = [
    "Flyweight",
    "Bantamweight",
    "Featherweight",
    "Lightweight",
    "Welterweight",
    "Middleweight",
    "Light Heavyweight",
    "Heavyweight",
    "Women's Strawweight",
    "Women's Flyweight",
    "Women's Bantamweight",
    "Women's Featherweight",
    "Catch Weight",
    "Open Weight",
]


def normalize_division(raw: object) -> str:
    if not isinstance(raw, str):
        return "Unknown"
    s = raw.lower()
    if "open weight" in s or "super heavyweight" in s:
        return "Open Weight"
    if "catch weight" in s or "catchweight" in s:
        return "Catch Weight"
    is_women = "women" in s
    for name in ("strawweight", "flyweight", "bantamweight", "featherweight", "lightweight", "welterweight", "middleweight", "light heavyweight", "heavyweight"):
        if name in s:
            if name == "lightweight" and "light heavyweight" in s:
                continue
            title = name.title()
            return f"Women's {title}" if is_women else title
    return "Unknown"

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
        self.fighter_divisions: dict[str, list[str]] = {}
        self.current_division: dict[str, str] = {}
        self.champions_by_division: dict[str, str] = {}
        self.champion_divisions_by_fighter: dict[str, list[str]] = {}
        self._load_division_history()

    def _load_division_history(self) -> None:
        if not DATASET_PATH.exists():
            return
        hist = pd.read_csv(DATASET_PATH, usecols=["date", "fighter_a", "weightclass", "target"])
        hist["division"] = hist["weightclass"].apply(normalize_division)
        hist = hist.sort_values("date", ascending=True)

        seen: dict[str, list[str]] = {}
        last_regular: dict[str, str] = {}
        last_any: dict[str, str] = {}
        for row in hist.itertuples(index=False):
            name = str(row.fighter_a)
            div = str(row.division)
            if div == "Unknown":
                continue
            lst = seen.setdefault(name, [])
            if div not in lst:
                lst.append(div)
            last_any[name] = div
            if div not in {"Catch Weight", "Open Weight"}:
                last_regular[name] = div

        self.fighter_divisions = seen
        for name in seen:
            self.current_division[name] = last_regular.get(name, last_any.get(name, "Unknown"))

        # Determine current champion per division from the most recent undisputed Title Bout winner
        title_mask = (
            (hist["target"] == 1)
            & hist["weightclass"].astype(str).str.contains("Title Bout", na=False)
            & (~hist["weightclass"].astype(str).str.contains("Interim|Tournament|BMF", na=False))
            & (hist["division"] != "Unknown")
        )
        title_df = hist.loc[title_mask].sort_values("date", ascending=False).drop_duplicates(subset=["division"], keep="first")
        for row in title_df.itertuples(index=False):
            div = str(row.division)
            champ = str(row.fighter_a)
            self.champions_by_division[div] = champ
            self.champion_divisions_by_fighter.setdefault(champ, []).append(div)

    def get_roster(self, division: str = "Auto") -> list[dict[str, object]]:
        allowed = set(self.get_fighters_by_division(division))
        use_specific_div = division in DIVISION_WEIGHT_LBS
        items: list[dict[str, object]] = []

        for row in self.profiles.itertuples(index=False):
            name = str(row.fighter)
            if name not in allowed:
                continue
            wins = int(row.wins) if pd.notna(row.wins) else 0
            losses = int(row.losses) if pd.notna(row.losses) else 0
            curr_div = self.current_division.get(name, "Unknown")
            champ_divs = self.champion_divisions_by_fighter.get(name, [])
            if use_specific_div:
                is_champ = self.champions_by_division.get(division) == name
                champ_label = division if is_champ else ""
            else:
                is_champ = len(champ_divs) > 0
                champ_label = champ_divs[0] if champ_divs else ""

            items.append(
                {
                    "name": name,
                    "wins": wins,
                    "losses": losses,
                    "division": curr_div,
                    "is_champion": is_champ,
                    "champion_division": champ_label,
                }
            )

        # Champions pinned at the top, then sorted by UFC wins descending
        items.sort(key=lambda x: (0 if x["is_champion"] else 1, -int(x["wins"]), str(x["name"])))
        return items

    def get_fighters_by_division(self, division: str = "") -> list[str]:
        if not division or division in {"Auto", "Catch Weight", "Open Weight"}:
            return self.fighter_names
        return sorted(
            name
            for name in self.fighter_names
            if division in self.fighter_divisions.get(name, [])
        )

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
        prof = {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items() if k != "fighter_lower"}
        curr_div = self.current_division.get(resolved, "Unknown")
        all_divs = self.fighter_divisions.get(resolved, [])
        prof["current_division"] = curr_div
        prof["divisions_history"] = all_divs
        # Use effective weight of current division so multi-division fighters (e.g., Alex Pereira -> Heavyweight)
        # aren't stuck with their outdated debut weight from ufc_fighter_tott.csv
        if curr_div in DIVISION_WEIGHT_LBS:
            prof["effective_weight_lbs"] = DIVISION_WEIGHT_LBS[curr_div]
        else:
            prof["effective_weight_lbs"] = prof.get("weight_lbs")
        return prof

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

    def predict(self, fighter_a: str, fighter_b: str, fight_mode: str = "Auto") -> dict[str, object]:
        prof_a = self.get_profile(fighter_a)
        prof_b = self.get_profile(fighter_b)

        x_ab = self._build_features(prof_a, prof_b)
        x_ba = self._build_features(prof_b, prof_a)

        p_ab = float(self.model.predict_proba(x_ab)[0, 1])
        p_ba = float(self.model.predict_proba(x_ba)[0, 1])
        # Symmetric average guarantees P(A beats B) + P(B beats A) == 1.0
        prob_a = 0.5 * (p_ab + (1.0 - p_ba))

        div_a = str(prof_a.get("current_division") or "Unknown")
        div_b = str(prof_b.get("current_division") or "Unknown")
        shared_divisions = [d for d in prof_a.get("divisions_history", []) if d in prof_b.get("divisions_history", [])]

        # Out-of-distribution (OOD) cross-weight-class adjustment:
        # Uses each fighter's CURRENT division weight (e.g., Alex Pereira = Heavyweight),
        # NOT their outdated debut weight from ufc_fighter_tott.csv.
        # - In a regular shared division or Catch Weight: fighters weigh in at the agreed limit -> no penalty.
        # - In Open Weight or Auto with different current divisions: apply smooth symmetric log-odds shift.
        wa = prof_a.get("effective_weight_lbs")
        wb = prof_b.get("effective_weight_lbs")
        weight_diff_lbs: float | None = None
        cross_weight_adjusted = False
        warning_reason = ""

        if wa is not None and wb is not None and np.isfinite(float(wa)) and np.isfinite(float(wb)):
            delta_w = float(wa) - float(wb)
            weight_diff_lbs = round(abs(delta_w), 1)
        else:
            delta_w = 0.0

        same_current_div = (div_a == div_b and div_a != "Unknown")
        if fight_mode == "Catch Weight":
            warning_reason = "Trận Catch Weight — hai võ sĩ thống nhất mức cân chung (không áp dụng phạt chênh lệch trọng lượng)."
        elif fight_mode == "Open Weight":
            if abs(delta_w) > 15.0:
                excess = abs(delta_w) - 15.0
                logit_a = float(np.log(np.clip(prob_a, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(prob_a, 1e-6, 1.0 - 1e-6))))
                logit_shift = 0.045 * excess * (1.0 if delta_w > 0 else -1.0)
                prob_a = float(1.0 / (1.0 + np.exp(-(logit_a + logit_shift))))
                cross_weight_adjusted = True
                warning_reason = f"Trận Open Weight (không giới hạn cân nặng, chênh lệch {weight_diff_lbs:.0f} lbs) — đã áp dụng hiệu chỉnh trọng lượng thực tế."
        elif fight_mode != "Auto" and fight_mode in DIVISION_WEIGHT_LBS:
            # User explicitly picked a specific weight class
            if fight_mode not in prof_a.get("divisions_history", []) or fight_mode not in prof_b.get("divisions_history", []):
                warning_reason = f"Lưu ý: Ít nhất một võ sĩ chưa từng thi đấu ở hạng {fight_mode} trong dữ liệu lịch sử."
        else:
            # Auto mode: only adjust if fighters are genuinely in DIFFERENT current divisions
            if not same_current_div and abs(delta_w) > 15.0:
                excess = abs(delta_w) - 15.0
                logit_a = float(np.log(np.clip(prob_a, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(prob_a, 1e-6, 1.0 - 1e-6))))
                logit_shift = 0.045 * excess * (1.0 if delta_w > 0 else -1.0)
                prob_a = float(1.0 / (1.0 + np.exp(-(logit_a + logit_shift))))
                cross_weight_adjusted = True
                warning_reason = (
                    f"Khác hạng cân hiện tại ({div_a} vs {div_b}, chênh lệch {weight_diff_lbs:.0f} lbs) "
                    "— đã áp dụng hiệu chỉnh trọng lượng thực tế."
                )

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
            "fight_mode": fight_mode,
            "shared_divisions": shared_divisions,
            "weight_diff_lbs": weight_diff_lbs,
            "cross_weight_adjusted": cross_weight_adjusted,
            "warning_reason": warning_reason,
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
    if result.get("cross_weight_adjusted"):
        print(f"  [!] Khac hang can (chenh lech {result['weight_diff_lbs']:.0f} lbs) - da hieu chinh trong luong.")
    print(f"--> Du doan thang: {result['predicted_winner']} ({result['confidence'] * 100:.1f}%)")


if __name__ == "__main__":
    main()
