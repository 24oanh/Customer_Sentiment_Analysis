"""
Chuyển restaurants_train_shared_fewer.json → CSV tokenized wordpiece (DeBERTa).

Output: data/processed/unified/DeBERTa/restaurants_train_shared_fewer.csv
Cùng format với restaurants_train_unified_wordpiece.csv (có cột bio_labels).
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.preprocess_unified import (
    sentence_to_bio_wordpiece, LABEL2ID, ID2LABEL,
)


def main(
    pretrained_model: str = "microsoft/deberta-v3-base",
) -> None:
    from transformers import AutoTokenizer

    in_path = ROOT / "data/processed/unified/shared/restaurants_train_shared_fewer.json"
    out_path = ROOT / "data/processed/unified/DeBERTa/restaurants_train_shared_fewer.csv"

    tokenizer = AutoTokenizer.from_pretrained(pretrained_model)
    print(f"Tokenizer: {pretrained_model}")

    with in_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Loaded {len(data):,} records from {in_path.name}")

    rows = []
    for idx, rec in enumerate(data, start=1):
        tokens, bio_labels = sentence_to_bio_wordpiece(
            rec["sentence"], rec.get("aspects") or [], tokenizer
        )
        rows.append({
            "sentence_id": rec.get("sentence_id", ""),
            "sample_id":   f"res_train_{idx:04d}",
            "sentence":    rec["sentence"],
            "tokens":      json.dumps(tokens),
            "bio_labels":  json.dumps(bio_labels),
        })

    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")

    label_counts = {name: 0 for name in LABEL2ID}
    n_asp = 0
    for r in df["bio_labels"]:
        labels = json.loads(r)
        has_asp = False
        for lab in labels:
            label_counts[ID2LABEL[lab]] += 1
            if lab != 0:
                has_asp = True
        if has_asp:
            n_asp += 1

    print(f"\nWrote {len(df):,} rows to {out_path}")
    print(f"  Co aspect: {n_asp:,} / {len(df):,}")
    print(f"  Label counts:")
    for name, cnt in label_counts.items():
        print(f"    {name:8s}: {cnt:>10,}")


if __name__ == "__main__":
    main()
