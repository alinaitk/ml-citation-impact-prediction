
import json
from pathlib import Path
from collections import Counter

DATA_FILE = Path("DBLP-Citation-network-V15.1.json")

years = Counter()
total = 0

with DATA_FILE.open("r", encoding="utf-8") as f:
    for line in f:
        total += 1

        try:
            paper = json.loads(line)
        except json.JSONDecodeError:
            continue

        year = paper.get("year")
        if isinstance(year, int):
            years[year] += 1

        if total % 1_000_000 == 0:
            print(f"Обработано {total:,} статей", flush=True)

print("\nПоследние годы в архиве:")
for year, count in sorted(years.items()):
    if year >= 2018:
        print(year, count)

print("\nМаксимальный год:", max(years))
