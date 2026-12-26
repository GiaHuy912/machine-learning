
import pandas as pd
import os

folder = "data"

files = [
    "ufc_fighter_details.csv",
    "ufc_fighter_tott.csv",
    "ufc_fight_details.csv",
    "ufc_fight_results.csv",
    "ufc_fight_stats.csv",
    "ufc_event_details.csv"
]

for file in files:

    path = os.path.join(folder, file)

    if os.path.exists(path):

        df = pd.read_csv(path)

        print("\n==============================")
        print("FILE:", file)
        print("So dong:", len(df))
        print("So cot:", len(df.columns))

        print("\nTen cac cot:")
        print(df.columns.tolist())

        print("\n5 dong dau:")
        print(df.head())

    
print("\n========== KIEM TRA CHI TIET CAC COT GHEP ==========")

# Chuan hoa du lieu dang chuoi
for df in [fights, results]:
    for col in ["EVENT", "BOUT", "URL"]:
        df[col] = df[col].astype("string").str.strip()

# Kiem tra URL
print("\n1. URL trong fights:")
print(fights["URL"].head(5).to_string(index=False))

print("\n2. URL trong results:")
print(results["URL"].head(5).to_string(index=False))

print("\n3. So URL trung nhau:")
print(
    len(
        set(fights["URL"].dropna())
        & set(results["URL"].dropna())
    )
)

# Kiem tra tung cot
for col in ["EVENT", "BOUT", "URL"]:
    count = len(
        set(fights[col].dropna())
        & set(results[col].dropna())
    )

    print(f"So gia tri {col} trung nhau: {count}")

# Thu ghep rieng bang URL
test = fights.merge(
    results,
    on="URL",
    how="inner"
)

print("\n4. So tran ghep duoc bang URL:", len(test))

if len(test) > 0:
    print("\n5 tran ghep thu duoc:")
    print(
        test[["EVENT_x", "BOUT_x", "OUTCOME", "METHOD"]]
        .head()
        .to_string(index=False)
    )
