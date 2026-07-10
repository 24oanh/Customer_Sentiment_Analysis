"""Check the actual BiLSTM CSV training data for punctuation tokens labeled as aspect."""
import pandas as pd
import json
from pathlib import Path

for model_dir in ["Bi-LSTM", "DeBERTa"]:
    for split in ["train", "val", "test"]:
        tok_type = "word" if model_dir == "Bi-LSTM" else "wordpiece"
        path = Path(f"data/processed/unified/{model_dir}/restaurants_{split}_unified_{tok_type}.csv")
        if not path.exists():
            continue
        df = pd.read_csv(path)
        punct_aspect_count = 0
        total_aspects = 0
        examples = []
        for _, row in df.iterrows():
            tokens = json.loads(row["tokens"])
            labels = json.loads(row["bio_labels"])
            for t, lab in zip(tokens, labels):
                if lab != 0:  # non-O label
                    total_aspects += 1
                    # Token is purely punctuation or has trailing punct
                    if len(t) > 1 and not t[-1].isalnum():
                        punct_aspect_count += 1
                        if len(examples) < 5:
                            examples.append(f"  token='{t}' label={lab}")
                    elif len(t) == 1 and not t.isalnum():
                        punct_aspect_count += 1
                        if len(examples) < 5:
                            examples.append(f"  token='{t}' label={lab}")
        print(f"[{model_dir}/{split}] Punct-as-aspect tokens: {punct_aspect_count}/{total_aspects}")
        for ex in examples:
            print(ex)
