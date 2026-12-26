
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

fights = pd.read_csv(
    DATA_DIR / "processed" / "ufc_fights_merged.csv"
)

stats = pd.read_csv(
    DATA_DIR / "ufc_fight_stats.csv"
)

print("========== 1. KIEM TRA KHOA TRAN DAU ==========")

duplicates = fights.duplicated(
    subset=["EVENT_fight", "BOUT_fight"],
    keep=False
)

print("So tran bi trung EVENT + BOUT:", duplicates.sum())

print("\n10 dong bi trung dau tien:")
print(
    fights.loc[
        duplicates,
        ["EVENT_fight", "BOUT_fight", "URL"]
    ].head(10).to_string(index=False)
)

print("\n========== 2. KIEM TRA ROUND NA ==========")

missing_round = stats[stats["ROUND"].isna()]

print("So dong ROUND bi thieu:", len(missing_round))
print(
    missing_round[
        ["EVENT", "BOUT", "FIGHTER", "ROUND"]
    ].head(15).to_string(index=False)
)

print("\n========== 3. KIEM TRA 21 TRAN KHONG CO VO SI ==========")

fighter_count = stats.groupby(
    ["EVENT", "BOUT"]
)["FIGHTER"].nunique()

no_fighter = fighter_count[fighter_count == 0]

print("So tran khong co vo si:", len(no_fighter))

print("\n========== HOAN TAT ==========")
