
import json
import csv
from pathlib import Path
from collections import Counter

DATA_FILE = Path("DBLP-Citation-network-V15.1.json")
OUTPUT_FILE = Path("ml_candidates.csv")
ML_TERMS = [
    "machine learning",
    "deep learning",
    "neural network",
    "neural networks",
    "reinforcement learning",
    "supervised learning",
    "unsupervised learning",
    "self-supervised learning",
    "representation learning",
    "transfer learning",
    "meta-learning",
    "federated learning",
    "gradient boosting",
    "random forest",
    "support vector machine",
    "graph neural network",
    "transformer",
    "generative adversarial network",
    "diffusion model",
]

FIELDS = [
    "id", "title", "abstract", "keywords",
    "year", "authors", "references",
    "venue", "doc_type", "n_citation"
]

stats = Counter()
years = Counter()

with DATA_FILE.open("r", encoding="utf-8") as source, \
     OUTPUT_FILE.open("w", encoding="utf-8", newline="") as output:
    writer = csv.DictWriter(output, fieldnames=FIELDS)
    writer.writeheader()
    for line in source:
        stats["processed"] += 1
        try:
            paper = json.loads(line)
        except json.JSONDecodeError:
            stats["invalid_json"] += 1
            continue
        year = paper.get("year")
        if not isinstance(year, int) or not 2015 <= year <= 2018:
            continue
        title = paper.get("title") or ""
        abstract = paper.get("abstract") or ""
        keywords = paper.get("keywords") or []
        if isinstance(keywords, str):
            keywords = [keywords]
        if not isinstance(keywords, list):
            keywords = []
        text = " ".join([
            title,
            abstract,
            " ".join(str(k) for k in keywords)
        ]).lower()
        if not any(term in text for term in ML_TERMS):
            continue
        stats["ml_candidates"] += 1
        years[year] += 1
        row = {}
        for field in FIELDS:
            value = paper.get(field)
            if isinstance(value, (list, dict)):
                value = json.dumps(value, ensure_ascii=False)
            row[field] = value
        writer.writerow(row)
        if stats["processed"] % 100000 == 0:
            print(
                "Обработано:", stats["processed"],
                "| ML-кандидатов:", stats["ml_candidates"],
                flush=True
            )

print("\nГОТОВО")
print("Всего обработано:", stats["processed"])
print("ML-кандидатов:", stats["ml_candidates"])
print("Ошибок JSON:", stats["invalid_json"])
print("По годам:", dict(sorted(years.items())))
print("Файл:", OUTPUT_FILE.resolve())
