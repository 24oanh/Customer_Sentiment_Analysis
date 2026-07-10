"""
Them ~200 NEU spans tu MAMS (chi lay cau co ca neutral va negative, khong co POS)
vao SemEval train (pre_aug), tao file merged rieng.

Chien luoc:
  - Nguon: MAMS train+val+test, chi cau co pols == {neutral, negative}  (POS=0 tuyet doi)
  - Sap xep uu tien: NEU giam, NEG tang  (nhieu NEU, it NEG di kem)
  - Giu nguyen tat ca aspects trong cau (bao toan phan phoi aspect/cau)
  - Cap tai target_neu spans, NEG theo sau chi la tac dung phu nhe
  - POS: khong the xuat hien (MAMS neu_neg tuyet doi khong co POS)

Cach chay:
    python src/data/merge_mams_neu200.py
    python src/data/merge_mams_neu200.py --target_neu 200 --dry_run
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parents[2]

BASE_ORIG   = ROOT / "data/processed/unified/aug = merge/shared/restaurants_train_shared.json"
MAMS_SHARED = ROOT / "data/processed/MAMS/shared"
OUT_DIR     = ROOT / "data/processed/unified/shared"


def cpol(recs):
    return Counter(a["polarity"] for r in recs for a in r["aspects"])


def _dedup_key(s):
    return s.strip().lower()


def run(target_neu: int, dry_run: bool, seed: int):
    rng = random.Random(seed)

    with open(BASE_ORIG, encoding="utf-8") as f:
        orig_recs = json.load(f)

    op = cpol(orig_recs)
    print(f"[Goc] {len(orig_recs):,} records | POS={op['positive']} NEG={op['negative']} NEU={op['neutral']}")
    print(f"[Target] +{target_neu} NEU spans (NEG co the theo sau nhe, POS=0 tuyet doi)\n")

    # Build blacklist: tat ca sentence trong unified (train goc + val + test)
    blacklist = {_dedup_key(r["sentence"]) for r in orig_recs}
    for split in ["val", "test"]:
        p = ROOT / f"data/processed/unified/shared/restaurants_{split}_shared.json"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                for r in json.load(f):
                    blacklist.add(_dedup_key(r["sentence"]))
    print(f"[Blacklist] {len(blacklist):,} unique texts (unified train+val+test)")

    # Thu thap tat ca cau MAMS neu_neg tu ca 3 split
    all_neu_neg = []
    for split in ["train", "val", "test"]:
        p = MAMS_SHARED / f"restaurants_{split}_shared.json"
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        for r in data:
            pols = {a["polarity"] for a in r["aspects"]}
            if pols == {"neutral", "negative"}:
                r_tagged = {**r, "source": "mams"}
                all_neu_neg.append(r_tagged)

    # Loc blacklist
    eligible = [r for r in all_neu_neg if _dedup_key(r["sentence"]) not in blacklist]
    n_dup = len(all_neu_neg) - len(eligible)
    print(f"[MAMS pool] {len(all_neu_neg):,} neu_neg records, sau blacklist: {len(eligible):,} (loai {n_dup})")

    # Verify POS=0
    ep = cpol(eligible)
    assert ep.get("positive", 0) == 0, "ERROR: Pool co POS!"
    print(f"[Pool check] POS=0 (OK) | NEU={ep['neutral']} NEG={ep['negative']}")
    print()

    # Sap xep: nhieu NEU nhat, it NEG nhat → chon top truoc
    eligible_sorted = sorted(
        eligible,
        key=lambda r: (
            -sum(1 for a in r["aspects"] if a["polarity"] == "neutral"),
             sum(1 for a in r["aspects"] if a["polarity"] == "negative"),
        )
    )

    # Chon greedy den du target_neu spans
    taken = []
    n_neu = 0
    for r in eligible_sorted:
        if n_neu >= target_neu:
            break
        r_neu = sum(1 for a in r["aspects"] if a["polarity"] == "neutral")
        if r_neu == 0:
            continue
        taken.append(r)
        n_neu += r_neu

    tp = cpol(taken)
    n_neg_drag = tp.get("negative", 0)
    print(f"[Taken] {len(taken):,} records")
    print(f"  NEU={tp['neutral']}  NEG={n_neg_drag}  POS={tp.get('positive',0)}")
    print(f"  NEG/NEU ratio trong phan them: {n_neg_drag/max(1,tp['neutral']):.2f}")

    # Aspect-per-sentence distribution cho taken
    aspect_dist = Counter(len(r["aspects"]) for r in taken)
    print(f"  Phan phoi aspect/cau: { {k: aspect_dist[k] for k in sorted(aspect_dist)} }")
    print()

    merged = orig_recs + taken
    rng.shuffle(merged)

    mp = cpol(merged)
    print(f"[Merged] {len(merged):,} records")
    print(f"  POS={mp['positive']}  NEG={mp['negative']}  NEU={mp['neutral']}")
    print(f"  Delta vs goc: DPOS={mp['positive']-op['positive']:+d}  DNEG={mp['negative']-op['negative']:+d}  DNEU={mp['neutral']-op['neutral']:+d}")
    pos_u = mp.get("positive", 0)
    if pos_u:
        print(f"  Ratio vs POS: NEG/POS={mp['negative']/pos_u:.2f}  NEU/POS={mp['neutral']/pos_u:.2f}")

    out_path = OUT_DIR / f"restaurants_train_shared_mams_neu{target_neu}.json"

    if dry_run:
        print(f"\n[dry_run] Se ghi: {out_path}")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)
    print(f"\n[Saved] {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Them ~200 NEU spans tu MAMS vao SemEval train (POS=0, NEG nhe)"
    )
    parser.add_argument("--target_neu", type=int, default=200)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.target_neu, args.dry_run, args.seed)
