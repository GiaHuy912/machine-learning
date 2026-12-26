
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

fights = pd.read_csv(DATA_DIR / "ufc_fight_details.csv")
results = pd.read_csv(DATA_DIR / "ufc_fight_results.csv")

print("========== KIEM TRA KHOA GHEP ==========")

# In gia tri dau tien, giu ca ky tu an
for col in ["EVENT", "BOUT", "URL"]:
    print(f"\n--- {col} ---")
    print("FIGHTS :", repr(fights.loc[0, col]))
    print("RESULTS:", repr(results.loc[0, col]))

# Chuan hoa chuoi
for df in [fights, results]:
    for col in ["EVENT", "BOUT", "URL"]:
        df[col] = df[col].astype("string").str.strip()

# So sanh tung cot
for col in ["EVENT", "BOUT", "URL"]:
    a = set(fights[col].dropna())
    b = set(results[col].dropna())

    print(f"\nGia tri {col} trung nhau:", len(a & b))

# Kiem tra URL co trung khop khong
print("\nSo URL cua fights co trong results:")
print(fights["URL"].isin(results["URL"]).sum())

# Thu ghep bang URL
merged = fights.merge(
    results,
    on="URL",
    how="inner",
    suffixes=("_fight", "_result")
)

print("\nSo tran ghep duoc bang URL:", len(merged))

if len(merged) > 0:
    print("\n5 tran ghep dau tien:")
    print(
        merged[
            ["EVENT_fight", "BOUT_fight",
             "OUTCOME", "METHOD"]
        ].head().to_string(index=False)
    )

# Kiem tra URL khong khop
missing = fights[~fights["URL"].isin(results["URL"])]

print("\n5 URL khong tim thay trong results:")
print(missing["URL"].head().to_string(index=False))

print("\n========== KET THUC ==========")
