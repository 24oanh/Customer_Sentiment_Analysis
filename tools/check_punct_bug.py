"""Quick script to verify the punctuation-in-aspect bug."""
import json
import re
from pathlib import Path

for split in ["train", "val", "test", "test16"]:
    path = Path(f"data/processed/unified/shared/restaurants_{split}_shared.json")
    if not path.exists():
        continue

    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)

    count = 0
    for rec in records:
        sentence = rec["sentence"]
        for asp in rec["aspects"]:
            a_start, a_end = asp["from"], asp["to"]
            # Check if whitespace token includes extra chars beyond aspect boundary
            for m in re.finditer(r"\S+", sentence):
                tok_start, tok_end = m.start(), m.end()
                # Token overlaps with aspect
                if tok_start < a_end and tok_end > a_start:
                    # Token extends beyond aspect boundary (has trailing punct)
                    if tok_end > a_end or tok_start < a_start:
                        aspect_text = sentence[a_start:a_end]
                        token_text = m.group()
                        # Only flag if extra chars are punctuation
                        extra = token_text.replace(aspect_text, "", 1)
                        if extra and not any(c.isalnum() for c in extra):
                            count += 1
                            if count <= 20:
                                print(f"  [{split}] aspect=\"{aspect_text}\" token=\"{token_text}\" | {sentence[:80]}")

    print(f"[{split}] Total punct-attached aspect tokens: {count} / {sum(len(r['aspects']) for r in records)} aspects")
    print()
