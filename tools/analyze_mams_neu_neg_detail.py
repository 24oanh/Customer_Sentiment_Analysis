"""Phan tich chi tiet cau MAMS neu_neg: phan phoi so aspect, ratio NEU:NEG."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cpol(recs):
    return Counter(a["polarity"] for r in recs for a in r["aspects"])


def _dedup_key(s):
    return s.strip().lower()


records = []
for split in ["train", "val", "test"]:
    p = ROOT / f"data/processed/MAMS/shared/restaurants_{split}_shared.json"
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    for r in data:
        pols = {a["polarity"] for a in r["aspects"]}
        if pols == {"neutral", "negative"}:
            records.append(r)

print(f"Tong cau MAMS neu_neg: {len(records)}")
print()

aspect_counts = Counter(len(r["aspects"]) for r in records)
print("Phan phoi so aspect/cau:")
for k in sorted(aspect_counts):
    print(f"  {k} aspects: {aspect_counts[k]:>4} cau ({100*aspect_counts[k]/len(records):.1f}%)")
print()

# Phan loai theo ratio NEU vs NEG
only_neu_neg_2 = [r for r in records if len(r["aspects"]) == 2]
only_neu_neg_3 = [r for r in records if len(r["aspects"]) == 3]

# NEU ratio
print("NEU-to-total ratio per record:")
ratios = []
for r in records:
    n = len(r["aspects"])
    neu = sum(1 for a in r["aspects"] if a["polarity"] == "neutral")
    ratios.append(neu / n)

ratio_bins = Counter(round(x, 1) for x in ratios)
for k in sorted(ratio_bins):
    label = f"NEU/{{'total'}}={k:.1f}"
    print(f"  {label}: {ratio_bins[k]:>4} cau")
print()

# Records co it NEG nhat (neu nhieu hon, neg it)
# Sap xep theo NEU desc, NEG asc
sorted_recs = sorted(records, key=lambda r: (
    -sum(1 for a in r["aspects"] if a["polarity"] == "neutral"),
     sum(1 for a in r["aspects"] if a["polarity"] == "negative")
))
top20 = sorted_recs[:20]
print("Top-20 record co nhieu NEU nhat va it NEG nhat:")
for r in top20:
    neu = sum(1 for a in r["aspects"] if a["polarity"] == "neutral")
    neg = sum(1 for a in r["aspects"] if a["polarity"] == "negative")
    print(f"  neu={neu} neg={neg}  |  {r['sentence'][:70]}")
print()

# So spans NEU/NEG neu lay top-N record theo thu tu NEU giam, NEG tang
for n_take in [80, 100, 120, 150]:
    subset = sorted_recs[:n_take]
    sp = cpol(subset)
    print(f"  Top-{n_take:3d} records -> NEU={sp['neutral']:>4}  NEG={sp['negative']:>4}  POS={sp['positive']}")
