
import json
from pathlib import Path

DATA_FILE = Path("DBLP-Citation-network-V15.1.json")

print("Файл существует:", DATA_FILE.exists())

if DATA_FILE.exists():
    print(
        "Размер:",
        round(DATA_FILE.stat().st_size / 1024**3, 2),
        "ГБ"
    )

    with DATA_FILE.open("r", encoding="utf-8") as f:
        for i in range(3):
            line = f.readline()
            if not line:
                break

            print(f"\n--- Строка {i + 1} ---")
            print(line[:2000])

            # Проверяем, является ли строка
            # отдельной JSON-записью
            try:
                record = json.loads(line.strip().rstrip(","))
                print("Тип:", type(record).__name__)

                if isinstance(record, dict):
                    print("Поля:", list(record.keys()))
            except json.JSONDecodeError:
                print("Это не отдельная JSON-запись")
