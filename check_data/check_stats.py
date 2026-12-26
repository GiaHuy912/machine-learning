
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Doc du lieu
fights = pd.read_csv(DATA_DIR / "processed" / "ufc_fights_merged.csv")
stats = pd.read_csv(DATA_DIR / "ufc_fight_stats.csv")

print("========== 1. KIEM TRA DU LIEU ==========")

print("So tran:", len(fights))
print("So dong thong ke:", len(stats))

print("\nCac cot cua stats:")
print(stats.columns.tolist())

# Chuan hoa cac cot chuoi
for col in ["EVENT_fight", "BOUT_fight"]:
    fights[col] = fights[col].astype("string").str.strip()

for col in ["EVENT", "BOUT", "FIGHTER"]:
    stats[col] = stats[col].astype("string").str.strip()

stats["FIGHTER"] = stats["FIGHTER"].astype("string").str.strip()

print("\n========== 2. KIEM TRA KHA NANG GHEP ==========")

# Ghep theo EVENT va BOUT
merged = stats.merge(
    fights[["EVENT_fight", "BOUT_fight", "URL", "WINNER"]],
    left_on=["EVENT", "BOUT"],
    right_on=["EVENT_fight", "BOUT_fight"],
    how="left",
    indicator=True
)

print("\nKet qua ghep:")
print(merged["_merge"].value_counts().to_string())

print("\nSo dong co URL:", merged["URL"].notna().sum())

print("\n========== 3. KIEM TRA SO VO SI MOI TRAN ==========")

fighter_count = (
    stats.groupby(["EVENT", "BOUT"])["FIGHTER"]
    .nunique()
)

print("\nSo tran co 2 vo si:")
print((fighter_count == 2).sum())

print("\nSo tran co khac 2 vo si:")
print((fighter_count != 2).sum())

print("\nPhan bo so vo si trong moi tran:")
print(fighter_count.value_counts().sort_index().to_string())

print("\n========== 4. KIEM TRA THONG KE THEO HIEP ==========")

print("\nSo hiệp:")
print(stats["ROUND"].value_counts(dropna=False).sort_index().to_string())

print("\n========== 5. KIEM TRA VO SI KHONG CO THONG KE ==========")

missing = merged[merged["_merge"] == "left_only"]

print("So dong khong ghep duoc:", len(missing))

print("\n10 dong dau:")
print(
    missing[["EVENT", "BOUT", "FIGHTER"]]
    .head(10)
    .to_string(index=False)
)

print("\n========== HOAN TAT ==========")
