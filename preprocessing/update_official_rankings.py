"""Fetch official UFC division rankings (Champion + #1-#15) from ufc.com/rankings.

Outputs:
    data/processed/ufc_official_rankings.json
"""

from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from bs4 import BeautifulSoup

ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT_DIR / "data" / "processed" / "ufc_official_rankings.json"
UFC_RANKINGS_URL = "https://www.ufc.com/rankings"

VALID_DIVISIONS = {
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
}


def fetch_rankings() -> dict[str, object]:
    req = urllib.request.Request(UFC_RANKINGS_URL, headers={"User-Agent": "Mozilla/5.0"})
    html = urllib.request.urlopen(req, timeout=20).read()
    soup = BeautifulSoup(html, "html.parser")

    divisions: dict[str, dict[str, object]] = {}
    for group in soup.select(".view-grouping"):
        header_el = group.select_one(".view-grouping-header")
        if not header_el:
            continue
        div_name = header_el.get_text(" ", strip=True)
        if div_name not in VALID_DIVISIONS or div_name in divisions:
            continue

        champ_el = group.select_one(".rankings--athlete--champion h5") or group.select_one(".info h5")
        champion = champ_el.get_text(" ", strip=True) if champ_el else ""

        ranked: list[dict[str, object]] = []
        for idx, tr in enumerate(group.select("tbody tr"), start=1):
            name_el = tr.select_one(".views-field-title a") or tr.select_one("td a")
            rank_el = tr.select_one(".views-field-weight-class-rank")
            if not name_el:
                continue
            rank_text = rank_el.get_text(strip=True) if rank_el else str(idx)
            try:
                rank_num = int(rank_text)
            except ValueError:
                rank_num = idx
            ranked.append({"rank": rank_num, "name": name_el.get_text(" ", strip=True)})

        divisions[div_name] = {
            "champion": champion,
            "ranked": ranked,
        }

    return {
        "source": UFC_RANKINGS_URL,
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "divisions": divisions,
    }


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = fetch_rankings()
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Saved official UFC rankings to: {OUTPUT_PATH}")
    print(f"Updated at: {data['updated_at']} | Divisions: {len(data['divisions'])}")
    for div, info in data["divisions"].items():
        top3 = ", ".join(f"#{r['rank']} {r['name']}" for r in info["ranked"][:3])
        print(f"  {div:22s} | C: {info['champion']:22s} | {top3}")


if __name__ == "__main__":
    main()
