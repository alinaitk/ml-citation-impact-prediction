
import json
from pathlib import Path
from collections import Counter

import pandas as pd

DATA_FILE = Path("DBLP-Citation-network-V15.1.json")
INPUT_FILE = Path("ml_candidates.csv")
OUTPUT_FILE = Path("ml_with_target.csv")

# Загружаем только необходимые колонки
df = pd.read_csv(
    INPUT_FILE,
    dtype={"id": str}
)

paper_year = dict(zip(df["id"], df["year"]))
target_ids = set(paper_year)

citations_5y = Counter()
citations_same_year = Counter()

processed = 0
matched_edges = 0

with DATA_FILE.open("r", encoding="utf-8") as f:
    for line in f:
        processed += 1

        try:
            citing_paper = json.loads(line)
        except json.JSONDecodeError:
            continue

        citing_year = citing_paper.get("year")
        citing_id = citing_paper.get("id")

        if not isinstance(citing_year, int):
            continue

        references = citing_paper.get("references") or []

        if not isinstance(references, list):
            continue

        # Исключаем повторные ссылки внутри статьи
        for cited_id in set(references):

            if cited_id not in target_ids:
                continue

            # Исключаем самоцитирование статьи на себя
            if cited_id == citing_id:
                continue

            cited_year = paper_year[cited_id]
            delta = citing_year - cited_year

            if 1 <= delta <= 5:
                citations_5y[cited_id] += 1
                matched_edges += 1

            elif delta == 0:
                citations_same_year[cited_id] += 1

        if processed % 500_000 == 0:
            print(
                f"Обработано: {processed:,} | "
                f"Найдено цитирований за 5 лет: "
                f"{matched_edges:,}",
                flush=True
            )

df["citations_5y"] = (
    df["id"].map(citations_5y).fillna(0).astype(int)
)

df["citations_same_year"] = (
    df["id"].map(citations_same_year).fillna(0).astype(int)
)

# Топ-10% внутри каждого года публикации
df["citation_threshold"] = (
    df.groupby("year")["citations_5y"]
    .transform(lambda x: x.quantile(0.90))
)

df["high_impact"] = (
    df["citations_5y"] > df["citation_threshold"]
).astype(int)

df.to_csv(OUTPUT_FILE, index=False)

print("\nГОТОВО")
print("Обработано публикаций:", processed)
print("Найдено цитирований:", matched_edges)

print("\nЦитирования за 5 лет:")
print(df["citations_5y"].describe(
    percentiles=[0.5, 0.9, 0.95, 0.99]
))

print("\nПо годам:")
print(
    df.groupby("year").agg(
        papers=("id", "count"),
        mean_citations=("citations_5y", "mean"),
        median_citations=("citations_5y", "median"),
        impact_rate=("high_impact", "mean")
    )
)

print("\nСохранено:", OUTPUT_FILE.resolve())
