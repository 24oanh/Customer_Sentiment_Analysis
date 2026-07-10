"""Phan tich phan phoi polarity va logic merge MAMS vao SemEval train."""
import json
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def count_polarity(records):
    return Counter(a["polarity"] for r in records for a in r["aspects"])


def count_sentences_by_aspect_type(records):
    neu_only = neg_only = neu_neg_only = pos_only = mixed = 0
    for r in records:
        pols = {a["polarity"] for a in r["aspects"]}
        if not pols:
            continue
        if pols == {"neutral"}:
            neu_only += 1
        elif pols == {"negative"}:
            neg_only += 1
        elif pols == {"neutral", "negative"}:
            neu_neg_only += 1
        elif pols == {"positive"}:
            pos_only += 1
        else:
            mixed += 1
    no_pos = neu_only + neg_only + neu_neg_only
    return neu_only, neg_only, neu_neg_only, pos_only, mixed, no_pos


def _dedup_key(s):
    return s.strip().lower()


def main():
    unified_path = PROJECT / "data/processed/unified/shared/restaurants_train_shared_pre_aug.json"
    with open(unified_path) as f:
        unified = json.load(f)

    up = count_polarity(unified)
    pos_u = up.get("positive", 0)
    neg_u = up.get("negative", 0)
    neu_u = up.get("neutral", 0)

    print("=== UNIFIED train (pre_aug) ===")
    print(f"Sentences: {len(unified)}")
    print(f"POS={pos_u} NEG={neg_u} NEU={neu_u}")
    if pos_u:
        print(f"Ratio vs POS: NEG/POS={neg_u/pos_u:.2f}  NEU/POS={neu_u/pos_u:.2f}")
    print()

    unified_keys = {_dedup_key(r["sentence"]) for r in unified}
    val_path = PROJECT / "data/processed/unified/shared/restaurants_val_shared.json"
    test_path = PROJECT / "data/processed/unified/shared/restaurants_test_shared.json"
    blacklist = set(unified_keys)
    if val_path.exists():
        with open(val_path) as f:
            for r in json.load(f):
                blacklist.add(_dedup_key(r["sentence"]))
    if test_path.exists():
        with open(test_path) as f:
            for r in json.load(f):
                blacklist.add(_dedup_key(r["sentence"]))
    print(f"Blacklist (unified train+val+test): {len(blacklist)} keys")
    print()

    neu_neg_records = []
    for split in ["train", "val", "test"]:
        path = PROJECT / f"data/processed/MAMS/shared/restaurants_{split}_shared.json"
        with open(path) as f:
            mams = json.load(f)
        mp = count_polarity(mams)
        neu_only, neg_only, neu_neg_only, pos_only, mixed, no_pos = count_sentences_by_aspect_type(mams)
        print(f"=== MAMS {split} ===")
        print(f"Sentences: {len(mams)} | POS={mp.get('positive',0)} NEG={mp.get('negative',0)} NEU={mp.get('neutral',0)}")
        print(f"  No-POS (chi neu/neg): {no_pos} (neu_only={neu_only}, neg_only={neg_only}, neu_neg={neu_neg_only})")
        print(f"  pos_only={pos_only}  mixed={mixed}")

        for r in mams:
            pols = {a["polarity"] for a in r["aspects"]}
            if pols == {"neutral", "negative"}:
                neu_neg_records.append(r)
        print()

    mams_pol = count_polarity(neu_neg_records)
    print("=== MAMS neu_neg ONLY (tong 3 split) ===")
    print(f"Sentences: {len(neu_neg_records)}")
    print(f"  NEU spans: {mams_pol.get('neutral',0)}  NEG spans: {mams_pol.get('negative',0)}")

    eligible = [r for r in neu_neg_records if _dedup_key(r["sentence"]) not in blacklist]
    print(f"\nSau khi loai trung blacklist: {len(eligible)} cau")
    if eligible:
        ep = count_polarity(eligible)
        print(f"  Them: NEU={ep.get('neutral',0)}  NEG={ep.get('negative',0)} spans (khong them POS)")

    print("\n=== Du doan sau merge ===")
    if eligible:
        ep = count_polarity(eligible)
        new_neu = neu_u + ep.get("neutral", 0)
        new_neg = neg_u + ep.get("negative", 0)
        print(f"  POS: {pos_u} (giu nguyen)")
        print(f"  NEG: {neg_u} -> {new_neg}  (x{new_neg/max(1,neg_u):.2f})")
        print(f"  NEU: {neu_u} -> {new_neu}  (x{new_neu/max(1,neu_u):.2f})")
        print(f"  Ratio moi vs POS: NEG/POS={new_neg/pos_u:.2f}  NEU/POS={new_neu/pos_u:.2f}")


if __name__ == "__main__":
    main()
