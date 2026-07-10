import csv
import ast
from collections import Counter
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    path = (
        root
        / "data"
        / "processed"
        / "unified"
        / "DeBERTa"
        / "restaurants_train_unified_wordpiece.csv"
    )

    counter: Counter[int] = Counter()
    total = 0

    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels_str = row.get("bio_labels")
            if not labels_str:
                continue
            try:
                labels = ast.literal_eval(labels_str)
            except Exception:
                continue
            counter.update(labels)
            total += len(labels)

    print("File:", path)
    print("Total tokens:", total)
    print("Label counts (id -> count):")
    for k in sorted(counter):
        print(f"  {k}: {counter[k]}")

    print("\nLabel frequencies (id -> ratio):")
    for k in sorted(counter):
        freq = counter[k] / total if total > 0 else 0.0
        print(f"  {k}: {freq:.6f}")


if __name__ == "__main__":
    main()
