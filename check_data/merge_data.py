
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Doc du lieu
fights = pd.read_csv(DATA_DIR / "ufc_fight_details.csv")
results = pd.read_csv(DATA_DIR / "ufc_fight_results.csv")

# Chuan hoa URL va loai bo trung lap neu co
fights["URL"] = fights["URL"].astype("string").str.strip()
results["URL"] = results["URL"].astype("string").str.strip()

fights = fights.drop_duplicates(subset=["URL"], keep="first")
results = results.drop_duplicates(subset=["URL"], keep="first")

# Ghep du lieu bang URL
merged = fights.merge(
    results,
    on="URL",
    how="inner",
    suffixes=("_fight", "_result"),
    validate="one_to_one"
)

# Tao nhan ket qua
def get_winner(outcome):
    if outcome == "W/L":
        return 1
    elif outcome == "L/W":
        return 0
    else:
        return None

merged["WINNER"] = merged["OUTCOME"].apply(get_winner)

# Luu du lieu
output_dir = DATA_DIR / "processed"
output_dir.mkdir(exist_ok=True)

output_file = output_dir / "ufc_fights_merged.csv"
merged.to_csv(output_file, index=False, encoding="utf-8-sig")

print("========== KET QUA ==========")
print("Tong so tran:", len(merged))
print("So tran co nguoi thang:", merged["WINNER"].notna().sum())
print("So tran hoa/NC:", merged["WINNER"].isna().sum())
print("So tran W/L:", (merged["WINNER"] == 1).sum())
print("So tran L/W:", (merged["WINNER"] == 0).sum())
print("Da luu:", output_file)
