
import pandas as pd
from pathlib import Path

# Xac dinh thu muc data
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Doc du lieu
fights = pd.read_csv(DATA_DIR / "ufc_fight_details.csv")
results = pd.read_csv(DATA_DIR / "ufc_fight_results.csv")
stats = pd.read_csv(DATA_DIR / "ufc_fight_stats.csv")
fighters = pd.read_csv(DATA_DIR / "ufc_fighter_details.csv")
tott = pd.read_csv(DATA_DIR / "ufc_fighter_tott.csv")
events = pd.read_csv(DATA_DIR / "ufc_event_details.csv")

print("\n========== 1. KIEM TRA KET QUA TRAN DAU ==========")

print("\nCac gia tri OUTCOME:")
print(results["OUTCOME"].value_counts(dropna=False).to_string())

print("\n10 tran dau mau:")
print(
    results[["EVENT", "BOUT", "OUTCOME", "METHOD", "ROUND"]]
    .head(10)
    .to_string(index=False)
)

print("\n========== 2. KIEM TRA TRAN DAU ==========")

print("So tran:", len(fights))
print("So URL trung lap:", fights["URL"].duplicated().sum())
print("So tran khong co ket qua:", fights["URL"].isin(results["URL"]).value_counts().get(False, 0))

print("\n5 tran dau mau:")
print(fights[["EVENT", "BOUT", "URL"]].head().to_string(index=False))

print("\n========== 3. KIEM TRA THONG KE ==========")

print("So dong thong ke:", len(stats))
print("So võ si khac nhau trong thong ke:", stats["FIGHTER"].nunique())
print("So vong dau:", stats["ROUND"].nunique())

print("\n10 dong thong ke mau:")
print(
    stats[["EVENT", "BOUT", "ROUND", "FIGHTER", "KD",
           "SIG.STR.", "TD", "SUB.ATT", "CTRL"]]
    .head(10)
    .to_string(index=False)
)

print("\n========== 4. KIEM TRA HO SO VO SI ==========")

print("So ho so:", len(fighters))
print("So URL trung lap:", fighters["URL"].duplicated().sum())
print("So ho so the chat:", len(tott))
print("So ten vo si khac nhau:", tott["FIGHTER"].nunique())

print("\n5 ho so mau:")
print(tott.head().to_string(index=False))

print("\n========== 5. KIEM TRA SU KIEN ==========")

print("So su kien:", len(events))
print("\n5 su kien mau:")
print(events.head().to_string(index=False))

print("\n========== 6. KIEM TRA KHA NANG GHEP DU LIEU ==========")

merged = fights.merge(
    results,
    on=["EVENT", "BOUT", "URL"],
    how="outer",
    indicator=True
)

print("\nKet qua ghep tran dau va ket qua:")
print(merged["_merge"].value_counts().to_string())

# Kiem tra ten hai vo si trong ten tran
names = set(tott["FIGHTER"].dropna().str.strip())

def check_fighters(bout):
    if not isinstance(bout, str):
        return None

    parts = bout.split(" vs. ")

    if len(parts) != 2:
        return "Khong tach duoc"

    a = parts[0].strip()
    b = parts[1].strip()

    missing = []

    if a not in names:
        missing.append(a)

    if b not in names:
        missing.append(b)

    return ", ".join(missing) if missing else "OK"

fights["CHECK_FIGHTERS"] = fights["BOUT"].apply(check_fighters)

print("\nKet qua doi chieu ten vo si:")
print(fights["CHECK_FIGHTERS"].value_counts().head(10).to_string())

print("\n10 tran can kiem tra neu co loi:")
errors = fights[fights["CHECK_FIGHTERS"] != "OK"]
print(errors[["BOUT", "CHECK_FIGHTERS"]].head(10).to_string(index=False))

print("\n========== HOAN TAT KIEM TRA ==========")
