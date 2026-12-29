"""Build a clean, leak-free, chronologically ordered UFC ML dataset.

Outputs:
    data/processed/ufc_ml_dataset.csv     -- Fight-level rows (symmetrized A/B pairs)
    data/processed/fighter_profiles.csv   -- Latest post-history stats per fighter for inference
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"

RECENT_WINDOW = 3  # rolling window for recent form averages


def strip_str(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip()


def parse_height_inches(value: object) -> float:
    """Convert strings like 5' 11\" into inches."""
    if not isinstance(value, str):
        return np.nan
    match = re.match(r"(\d+)'\s*(\d+)", value.strip())
    if not match:
        return np.nan
    feet, inches = int(match.group(1)), int(match.group(2))
    return float(feet * 12 + inches)


def parse_reach_inches(value: object) -> float:
    """Convert strings like 72\" into inches."""
    if not isinstance(value, str):
        return np.nan
    match = re.search(r"(\d+(?:\.\d+)?)", value.strip())
    return float(match.group(1)) if match else np.nan


def parse_weight_lbs(value: object) -> float:
    """Convert strings like '155 lbs.' into float pounds."""
    if not isinstance(value, str):
        return np.nan
    match = re.search(r"(\d+(?:\.\d+)?)", value.strip())
    return float(match.group(1)) if match else np.nan


def parse_x_of_y(value: object) -> tuple[float, float]:
    """Convert strings like '27 of 45' into (landed, attempted)."""
    if not isinstance(value, str):
        return 0.0, 0.0
    match = re.match(r"\s*(\d+)\s+of\s+(\d+)\s*", value)
    if not match:
        return 0.0, 0.0
    return float(match.group(1)), float(match.group(2))


def parse_ctrl_seconds(value: object) -> float:
    """Convert strings like '2:23' into seconds."""
    if not isinstance(value, str):
        return 0.0
    s = value.strip()
    if s in {"", "--", "---", "nan"}:
        return 0.0
    parts = s.split(":")
    if len(parts) != 2:
        return 0.0
    try:
        return float(int(parts[0]) * 60 + int(parts[1]))
    except ValueError:
        return 0.0


def parse_fight_duration_minutes(round_num: object, time_str: object) -> float:
    """Approximate fight duration in minutes (assumes standard 5-minute rounds)."""
    try:
        r = int(round_num)
    except (TypeError, ValueError):
        return 5.0
    sec_in_round = parse_ctrl_seconds(time_str)
    if r <= 0:
        return 5.0
    total_sec = (r - 1) * 300.0 + min(sec_in_round, 300.0)
    return max(total_sec / 60.0, 0.25)


def parse_method_bucket(method: object) -> str:
    if not isinstance(method, str):
        return "other"
    m = method.lower()
    if "ko" in m or "tko" in m:
        return "ko"
    if "sub" in m:
        return "sub"
    if "dec" in m:
        return "dec"
    return "other"


def parse_bout_fighters(bout: object) -> tuple[str | None, str | None]:
    if not isinstance(bout, str) or " vs. " not in bout:
        return None, None
    parts = bout.split(" vs. ")
    if len(parts) != 2:
        return None, None
    return parts[0].strip(), parts[1].strip()


def load_fighter_tott() -> dict[str, dict[str, object]]:
    tott = pd.read_csv(DATA_DIR / "ufc_fighter_tott.csv")
    tott["FIGHTER"] = strip_str(tott["FIGHTER"])
    tott["HEIGHT_IN"] = tott["HEIGHT"].apply(parse_height_inches)
    tott["REACH_IN"] = tott["REACH"].apply(parse_reach_inches)
    tott["WEIGHT_LBS"] = tott["WEIGHT"].apply(parse_weight_lbs)
    tott["DOB_DT"] = pd.to_datetime(tott["DOB"], errors="coerce")
    tott["STANCE_CLEAN"] = strip_str(tott["STANCE"]).fillna("Unknown")

    # Deduplicate by fighter name keeping the row with the most non-null info
    tott["_info"] = tott[["HEIGHT_IN", "REACH_IN", "WEIGHT_LBS", "DOB_DT"]].notna().sum(axis=1)
    tott = tott.sort_values("_info", ascending=False).drop_duplicates(subset=["FIGHTER"], keep="first")

    profiles: dict[str, dict[str, object]] = {}
    for row in tott.itertuples(index=False):
        if pd.isna(row.FIGHTER):
            continue
        profiles[str(row.FIGHTER)] = {
            "height_in": float(row.HEIGHT_IN) if pd.notna(row.HEIGHT_IN) else np.nan,
            "reach_in": float(row.REACH_IN) if pd.notna(row.REACH_IN) else np.nan,
            "weight_lbs": float(row.WEIGHT_LBS) if pd.notna(row.WEIGHT_LBS) else np.nan,
            "dob": row.DOB_DT if pd.notna(row.DOB_DT) else pd.NaT,
            "stance": str(row.STANCE_CLEAN),
        }
    return profiles


def aggregate_fight_stats(fights_df: pd.DataFrame) -> dict[tuple[str, str, str], dict[str, float]]:
    """Aggregate round-by-round stats to (EVENT, BOUT, FIGHTER) level.

    Drops the 21 legacy bouts with NaN fighter/round and excludes the 2 duplicate
    (EVENT, BOUT) rows so the join is strictly unambiguous.
    """
    dup_keys = set(
        fights_df.loc[
            fights_df.duplicated(subset=["EVENT", "BOUT"], keep=False),
            ["EVENT", "BOUT"],
        ].itertuples(index=False, name=None)
    )

    stats = pd.read_csv(DATA_DIR / "ufc_fight_stats.csv")
    stats["EVENT"] = strip_str(stats["EVENT"])
    stats["BOUT"] = strip_str(stats["BOUT"])
    stats["FIGHTER"] = strip_str(stats["FIGHTER"])

    # Drop NaN fighters/rounds (legacy UFC events without round stats)
    stats = stats.dropna(subset=["EVENT", "BOUT", "FIGHTER", "ROUND"]).copy()

    # Parse 'X of Y' and control time columns
    for col, prefix in [
        ("SIG.STR.", "sig_str"),
        ("TOTAL STR.", "total_str"),
        ("TD", "td"),
        ("HEAD", "head"),
        ("BODY", "body"),
        ("LEG", "leg"),
        ("DISTANCE", "distance"),
        ("CLINCH", "clinch"),
        ("GROUND", "ground"),
    ]:
        parsed = stats[col].apply(parse_x_of_y)
        stats[f"{prefix}_landed"] = [p[0] for p in parsed]
        stats[f"{prefix}_att"] = [p[1] for p in parsed]

    stats["kd"] = pd.to_numeric(stats["KD"], errors="coerce").fillna(0.0)
    stats["sub_att"] = pd.to_numeric(stats["SUB.ATT"], errors="coerce").fillna(0.0)
    stats["rev"] = pd.to_numeric(stats["REV."], errors="coerce").fillna(0.0)
    stats["ctrl_sec"] = stats["CTRL"].apply(parse_ctrl_seconds)

    sum_cols = [
        "kd",
        "sig_str_landed",
        "sig_str_att",
        "total_str_landed",
        "total_str_att",
        "td_landed",
        "td_att",
        "sub_att",
        "rev",
        "ctrl_sec",
        "head_landed",
        "body_landed",
        "leg_landed",
        "distance_landed",
        "clinch_landed",
        "ground_landed",
    ]
    grouped = stats.groupby(["EVENT", "BOUT", "FIGHTER"], as_index=False)[sum_cols].sum()

    result: dict[tuple[str, str, str], dict[str, float]] = {}
    for row in grouped.itertuples(index=False):
        key_eb = (str(row.EVENT), str(row.BOUT))
        if key_eb in dup_keys:
            continue
        result[(str(row.EVENT), str(row.BOUT), str(row.FIGHTER))] = {
            c: float(getattr(row, c)) for c in sum_cols
        }
    return result


class FighterState:
    """Running strictly pre-fight historical accumulator for a single fighter."""

    def __init__(self) -> None:
        self.elo = 1500.0
        self.opp_elo_sum = 0.0
        self.opp_elo_count = 0
        self.fights = 0
        self.wins = 0
        self.losses = 0
        self.draws_nc = 0
        self.win_streak = 0
        self.lose_streak = 0
        self.ko_wins = 0
        self.sub_wins = 0
        self.dec_wins = 0
        self.total_minutes = 0.0
        self.last_fight_date: pd.Timestamp | None = None

        # Cumulative raw totals across fights that have stats
        self.stat_fights = 0
        self.stat_minutes = 0.0
        self.kd = 0.0
        self.sig_str_landed = 0.0
        self.sig_str_att = 0.0
        self.sig_str_absorbed = 0.0
        self.sig_str_opp_att = 0.0
        self.total_str_landed = 0.0
        self.td_landed = 0.0
        self.td_att = 0.0
        self.td_absorbed = 0.0
        self.td_opp_att = 0.0
        self.sub_att = 0.0
        self.rev = 0.0
        self.ctrl_sec = 0.0

        # Recent window deques
        self.recent_results: deque[float] = deque(maxlen=RECENT_WINDOW)
        self.recent_sig_pm: deque[float] = deque(maxlen=RECENT_WINDOW)
        self.recent_sig_abs_pm: deque[float] = deque(maxlen=RECENT_WINDOW)
        self.recent_td_pf: deque[float] = deque(maxlen=RECENT_WINDOW)
        self.recent_ctrl_pm: deque[float] = deque(maxlen=RECENT_WINDOW)

    def snapshot(
        self,
        fight_date: pd.Timestamp,
        tott: dict[str, object] | None,
    ) -> dict[str, float | str]:
        f = self.fights
        sf = self.stat_fights
        sm = self.stat_minutes

        age = np.nan
        height = np.nan
        reach = np.nan
        weight = np.nan
        stance = "Unknown"
        if tott is not None:
            height = float(tott["height_in"])
            reach = float(tott["reach_in"])
            weight = float(tott["weight_lbs"])
            stance = str(tott["stance"])
            dob = tott["dob"]
            if pd.notna(dob) and pd.notna(fight_date):
                age = (fight_date - dob).days / 365.25

        days_since = (
            float((fight_date - self.last_fight_date).days)
            if (self.last_fight_date is not None and pd.notna(fight_date))
            else np.nan
        )

        # Empirical Bayes smoothed rate / per-minute metrics (prevents 1-2 fight rookie spikes)
        # Veterans (10+ fights / 100+ mins) remain virtually unchanged.
        win_rate = (self.wins + 3.0 * 0.5) / (self.wins + self.losses + 3.0) if (self.wins + self.losses) > 0 else np.nan
        finish_rate = (self.ko_wins + self.sub_wins + 2.0 * 0.5) / (self.wins + 2.0) if self.wins > 0 else np.nan
        ko_rate = (self.ko_wins / self.wins) if self.wins > 0 else np.nan
        sub_rate = (self.sub_wins / self.wins) if self.wins > 0 else np.nan
        avg_fight_min = (self.total_minutes / f) if f > 0 else np.nan

        sig_pm = (self.sig_str_landed + 10.0 * 3.8) / (sm + 10.0) if sm > 0 else np.nan
        sig_abs_pm = (self.sig_str_absorbed + 10.0 * 3.8) / (sm + 10.0) if sm > 0 else np.nan
        sig_acc = (self.sig_str_landed + 40.0 * 0.45) / (self.sig_str_att + 40.0) if self.sig_str_att > 0 else np.nan
        sig_def = (
            1.0 - (self.sig_str_absorbed + 40.0 * 0.45) / (self.sig_str_opp_att + 40.0)
            if self.sig_str_opp_att > 0
            else np.nan
        )
        td_pf = (self.td_landed + 3.0 * 1.1) / (sf + 3.0) if sf > 0 else np.nan
        td_acc = (self.td_landed + 5.0 * 0.35) / (self.td_att + 5.0) if self.td_att > 0 else np.nan
        td_def = (
            1.0 - (self.td_absorbed + 5.0 * 0.35) / (self.td_opp_att + 5.0)
            if self.td_opp_att > 0
            else np.nan
        )
        kd_pf = (self.kd / sf) if sf > 0 else np.nan
        sub_pf = (self.sub_att / sf) if sf > 0 else np.nan
        rev_pf = (self.rev / sf) if sf > 0 else np.nan
        ctrl_pm = (self.ctrl_sec + 10.0 * 14.0) / (sm + 10.0) if sm > 0 else np.nan
        total_str_pm = (self.total_str_landed + 10.0 * 5.2) / (sm + 10.0) if sm > 0 else np.nan

        return {
            "elo": float(self.elo),
            # Bayesian smoothing (m=5 prior fights at Elo 1500) to avoid small-sample spikes
            "avg_opp_elo": (self.opp_elo_sum + 5.0 * 1500.0) / (self.opp_elo_count + 5.0),
            "fights": float(f),
            "wins": float(self.wins),
            "losses": float(self.losses),
            "win_rate": win_rate,
            "win_streak": float(self.win_streak),
            "lose_streak": float(self.lose_streak),
            "ko_wins": float(self.ko_wins),
            "sub_wins": float(self.sub_wins),
            "dec_wins": float(self.dec_wins),
            "ko_rate": ko_rate,
            "sub_rate": sub_rate,
            "finish_rate": finish_rate,
            "avg_fight_min": avg_fight_min,
            "days_since_last": days_since,
            "age": age,
            "height_in": height,
            "reach_in": reach,
            "weight_lbs": weight,
            "stance": stance,
            "sig_str_pm": sig_pm,
            "sig_str_abs_pm": sig_abs_pm,
            "sig_str_acc": sig_acc,
            "sig_str_def": sig_def,
            "total_str_pm": total_str_pm,
            "td_pf": td_pf,
            "td_acc": td_acc,
            "td_def": td_def,
            "kd_pf": kd_pf,
            "sub_att_pf": sub_pf,
            "rev_pf": rev_pf,
            "ctrl_sec_pm": ctrl_pm,
            "recent_win_rate": float(np.mean(self.recent_results)) if self.recent_results else np.nan,
            "recent_sig_pm": float(np.mean(self.recent_sig_pm)) if self.recent_sig_pm else np.nan,
            "recent_sig_abs_pm": float(np.mean(self.recent_sig_abs_pm)) if self.recent_sig_abs_pm else np.nan,
            "recent_td_pf": float(np.mean(self.recent_td_pf)) if self.recent_td_pf else np.nan,
            "recent_ctrl_pm": float(np.mean(self.recent_ctrl_pm)) if self.recent_ctrl_pm else np.nan,
        }

    def update(
        self,
        fight_date: pd.Timestamp,
        outcome: str,  # "W", "L", or "NC"
        method_bucket: str,
        duration_min: float,
        own_stats: dict[str, float] | None,
        opp_stats: dict[str, float] | None,
    ) -> None:
        self.fights += 1
        self.total_minutes += duration_min
        if pd.notna(fight_date):
            self.last_fight_date = fight_date

        if outcome == "W":
            self.wins += 1
            self.win_streak += 1
            self.lose_streak = 0
            self.recent_results.append(1.0)
            if method_bucket == "ko":
                self.ko_wins += 1
            elif method_bucket == "sub":
                self.sub_wins += 1
            elif method_bucket == "dec":
                self.dec_wins += 1
        elif outcome == "L":
            self.losses += 1
            self.lose_streak += 1
            self.win_streak = 0
            self.recent_results.append(0.0)
        else:
            self.draws_nc += 1

        if own_stats is not None and opp_stats is not None and duration_min > 0:
            self.stat_fights += 1
            self.stat_minutes += duration_min
            self.kd += own_stats["kd"]
            self.sig_str_landed += own_stats["sig_str_landed"]
            self.sig_str_att += own_stats["sig_str_att"]
            self.sig_str_absorbed += opp_stats["sig_str_landed"]
            self.sig_str_opp_att += opp_stats["sig_str_att"]
            self.total_str_landed += own_stats["total_str_landed"]
            self.td_landed += own_stats["td_landed"]
            self.td_att += own_stats["td_att"]
            self.td_absorbed += opp_stats["td_landed"]
            self.td_opp_att += opp_stats["td_att"]
            self.sub_att += own_stats["sub_att"]
            self.rev += own_stats["rev"]
            self.ctrl_sec += own_stats["ctrl_sec"]

            self.recent_sig_pm.append(own_stats["sig_str_landed"] / duration_min)
            self.recent_sig_abs_pm.append(opp_stats["sig_str_landed"] / duration_min)
            self.recent_td_pf.append(own_stats["td_landed"])
            self.recent_ctrl_pm.append(own_stats["ctrl_sec"] / duration_min)


DIFF_COLS = [
    "elo",
    "avg_opp_elo",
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


def build_feature_row(
    snap_a: dict[str, float | str],
    snap_b: dict[str, float | str],
) -> dict[str, float]:
    row: dict[str, float] = {}
    for col in DIFF_COLS:
        va = float(snap_a[col])
        vb = float(snap_b[col])
        row[f"diff_{col}"] = (va - vb) if (np.isfinite(va) and np.isfinite(vb)) else np.nan
    # Keep a small set of raw experience/context features for both fighters
    row["a_fights"] = float(snap_a["fights"])
    row["b_fights"] = float(snap_b["fights"])
    row["a_is_southpaw"] = 1.0 if snap_a["stance"] == "Southpaw" else 0.0
    row["b_is_southpaw"] = 1.0 if snap_b["stance"] == "Southpaw" else 0.0
    row["same_stance"] = 1.0 if (snap_a["stance"] == snap_b["stance"] and snap_a["stance"] != "Unknown") else 0.0
    return row


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Load fights + results (already merged 1-1 by URL)
    fights = pd.read_csv(DATA_DIR / "processed" / "ufc_fights_merged.csv")
    fights["EVENT"] = strip_str(fights["EVENT_fight"])
    fights["BOUT"] = strip_str(fights["BOUT_fight"])
    fights["OUTCOME"] = strip_str(fights["OUTCOME"])
    fights["WEIGHTCLASS"] = strip_str(fights["WEIGHTCLASS"]).fillna("Unknown")

    # Join event dates so everything is strictly chronological
    events = pd.read_csv(DATA_DIR / "ufc_event_details.csv")
    events["EVENT"] = strip_str(events["EVENT"])
    events["DATE_DT"] = pd.to_datetime(events["DATE"], errors="coerce")
    events = events.drop_duplicates(subset=["EVENT"], keep="first")

    fights = fights.merge(events[["EVENT", "DATE_DT"]], on="EVENT", how="left")
    fights = fights.dropna(subset=["DATE_DT"]).copy()
    fights = fights.sort_values(["DATE_DT", "EVENT", "URL"], ascending=True).reset_index(drop=True)

    tott_map = load_fighter_tott()
    fight_stats_map = aggregate_fight_stats(fights)

    states: dict[str, FighterState] = defaultdict(FighterState)
    rows: list[dict[str, object]] = []

    # Process chronologically grouped by EVENT so same-event fights don't leak into each other
    for event_name, event_group in fights.groupby("EVENT", sort=False):
        pending_updates: list[tuple[str, pd.Timestamp, str, str, float, dict[str, float] | None, dict[str, float] | None]] = []

        for r in event_group.itertuples(index=False):
            fa, fb = parse_bout_fighters(r.BOUT)
            if not fa or not fb:
                continue

            fight_date = r.DATE_DT
            duration_min = parse_fight_duration_minutes(r.ROUND, r.TIME)
            method_bucket = parse_method_bucket(r.METHOD)

            snap_a = states[fa].snapshot(fight_date, tott_map.get(fa))
            snap_b = states[fb].snapshot(fight_date, tott_map.get(fb))

            outcome = str(r.OUTCOME)
            if outcome in {"W/L", "L/W"}:
                label_ab = 1 if outcome == "W/L" else 0
                base_meta = {
                    "date": fight_date.strftime("%Y-%m-%d"),
                    "event": event_name,
                    "bout": str(r.BOUT),
                    "url": str(r.URL),
                    "weightclass": str(r.WEIGHTCLASS),
                    "method": method_bucket,
                }
                # Symmetrized pair 1: (A, B)
                rec_ab = {**base_meta, "fighter_a": fa, "fighter_b": fb, "target": label_ab}
                rec_ab.update(build_feature_row(snap_a, snap_b))
                rows.append(rec_ab)

                # Symmetrized pair 2: (B, A) -> eliminates positional bias (64.4% W/L vs 35.6% L/W)
                rec_ba = {**base_meta, "fighter_a": fb, "fighter_b": fa, "target": 1 - label_ab}
                rec_ba.update(build_feature_row(snap_b, snap_a))
                rows.append(rec_ba)

            own_a = fight_stats_map.get((event_name, str(r.BOUT), fa))
            own_b = fight_stats_map.get((event_name, str(r.BOUT), fb))

            out_a = "W" if outcome == "W/L" else ("L" if outcome == "L/W" else ("D" if outcome == "D/D" else "NC"))
            out_b = "L" if outcome == "W/L" else ("W" if outcome == "L/W" else ("D" if outcome == "D/D" else "NC"))

            pending_updates.append((fa, fight_date, out_a, method_bucket, duration_min, own_a, own_b, float(snap_b["elo"]), float(snap_a["elo"])))
            pending_updates.append((fb, fight_date, out_b, method_bucket, duration_min, own_b, own_a, float(snap_a["elo"]), float(snap_b["elo"])))

        # Apply updates only after the entire event has been snapshotted
        for fa_name, fdate, out, mbucket, dur, own_s, opp_s, opp_elo_pre, own_elo_pre in pending_updates:
            st = states[fa_name]
            # Track average pre-fight Elo of opponents (Strength of Schedule)
            st.opp_elo_sum += opp_elo_pre
            st.opp_elo_count += 1
            # Update Elo rating (slightly higher K for early fights so fighters calibrate faster)
            if out in {"W", "L", "D"}:
                k = 40.0 if st.fights < 5 else 32.0
                expected = 1.0 / (1.0 + 10.0 ** ((opp_elo_pre - own_elo_pre) / 400.0))
                score = 1.0 if out == "W" else (0.0 if out == "L" else 0.5)
                st.elo += k * (score - expected)
            st.update(fdate, out, mbucket, dur, own_s, opp_s)

    dataset = pd.DataFrame(rows)
    dataset_path = PROCESSED_DIR / "ufc_ml_dataset.csv"
    dataset.to_csv(dataset_path, index=False, encoding="utf-8-sig")

    # Export latest fighter profiles for live matchup predictions
    latest_date = fights["DATE_DT"].max()
    profile_rows: list[dict[str, object]] = []
    for fighter_name, state in sorted(states.items()):
        snap = state.snapshot(latest_date, tott_map.get(fighter_name))
        last_dt = state.last_fight_date.strftime("%Y-%m-%d") if state.last_fight_date is not None else ""
        profile_rows.append(
            {
                "fighter": fighter_name,
                "last_fight_date": last_dt,
                **snap,
            }
        )
    profiles_df = pd.DataFrame(profile_rows)
    profiles_path = PROCESSED_DIR / "fighter_profiles.csv"
    profiles_df.to_csv(profiles_path, index=False, encoding="utf-8-sig")

    print("========== BUILD DATASET COMPLETE ==========")
    print(f"Fights processed (decisive): {len(dataset) // 2}")
    print(f"Symmetrized ML rows: {len(dataset)}")
    print(f"Feature columns: {len(build_feature_row(states[next(iter(states))].snapshot(latest_date, None), states[next(iter(states))].snapshot(latest_date, None)))}")
    print(f"Target balance: {dataset['target'].value_counts().to_dict()}")
    print(f"Date range: {dataset['date'].min()} -> {dataset['date'].max()}")
    print(f"Fighter profiles exported: {len(profiles_df)}")
    print(f"Saved: {dataset_path}")
    print(f"Saved: {profiles_path}")


if __name__ == "__main__":
    main()
