"""
Trich BT aug records tu file train da aug, them spans cho tung polarity:
  - NEG : uu tien BT thuan NEG (khong co NEU/POS), cap +target_neg spans
  - POS : lay BT co POS, STRIP het NEU, cap +target_pos spans
  - NEU : chi lay BT THUAN NEU (khong co POS/NEG), sample theo phan phoi
          so aspect/cau cua goc (1-asp/2-asp/...) de khong lam lech cau truc

Ghi file merged rieng (khong ghi de file goc)

Cach chay:
    python src/data/extract_bt_selective.py
    python src/data/extract_bt_selective.py --target_pos 150 --target_neg 150 --dry_run
    python src/data/extract_bt_selective.py --target_pos 150 --target_neg 150 --target_neu 200
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parents[2]

# File gốc (SemEval train trước BT-augment / các bước aug khác)
BASE_ORIG = ROOT / "data/processed/unified/shared/restaurants_train_shared.json"

# File chứa BT aug (sau fix tokenise) dùng làm nguồn lấy mẫu
BT_SRC = ROOT / "data/processed/unified/fix tokenise for biltms/shared/restaurants_train_shared.json"

# Nơi ghi file merged riêng (không đè lên file gốc)
OUT_DIR = ROOT / "data/processed/unified/shared"


def cpol(recs):
    return Counter(a["polarity"] for r in recs for a in r["aspects"])


def sid(r):
    return str(r.get("sentence_id", ""))


def run(target_pos: int, target_neg: int, dry_run: bool, seed: int):
    rng = random.Random(seed)

    # Gốc: luôn đọc từ BASE_ORIG (SemEval train trước BT-augment)
    with open(BASE_ORIG, encoding="utf-8") as f:
        orig_recs = json.load(f)

    # BT pool: chỉ lấy các câu _bt từ file đã BT-aug
    with open(BT_SRC, encoding="utf-8") as f:
        bt_data = json.load(f)
    bt_recs = [r for r in bt_data if "_bt" in sid(r)]

    op = cpol(orig_recs)
    print(f"[Goc] {len(orig_recs):,} records | POS={op['positive']} NEG={op['negative']} NEU={op['neutral']}")
    print(f"[BT pool] {len(bt_recs):,} records")
    print(f"[Target] +{target_pos} POS spans, +{target_neg} NEG spans  (bo NEU)\n")

    # ── Pool NEG: uu tien thuan NEG (khong co POS, khong co NEU) ─────────
    pool_neg_pure = [
        r for r in bt_recs
        if {a["polarity"] for a in r["aspects"]} == {"negative"}
    ]
    # fallback: co NEG + POS nhung khong co NEU
    pool_neg_nonneu = [
        r for r in bt_recs
        if any(a["polarity"] == "negative" for a in r["aspects"])
        and not any(a["polarity"] == "neutral" for a in r["aspects"])
        and r not in pool_neg_pure
    ]
    rng.shuffle(pool_neg_pure)
    rng.shuffle(pool_neg_nonneu)
    pool_neg = pool_neg_pure + pool_neg_nonneu

    # ── Pool POS: co POS (neu co NEU thi strip NEU, chi giu POS/NEG aspects) ─
    pool_pos_raw = [
        r for r in bt_recs
        if any(a["polarity"] == "positive" for a in r["aspects"])
    ]
    rng.shuffle(pool_pos_raw)

    # ── Chon NEG records ──────────────────────────────────────────────────
    neg_taken = []
    n_neg = 0
    for r in pool_neg:
        if n_neg >= target_neg:
            break
        n_add = sum(1 for a in r["aspects"] if a["polarity"] == "negative")
        if n_neg + n_add <= target_neg:
            neg_taken.append(r)
            n_neg += n_add
        elif n_neg < target_neg:
            # Lay du, cap aspects NEG
            kept = []
            for a in r["aspects"]:
                if a["polarity"] == "negative" and n_neg < target_neg:
                    kept.append(a)
                    n_neg += 1
            if kept:
                neg_taken.append({**r, "aspects": kept})

    nneg_pol = cpol(neg_taken)
    print(f"[NEG taken] {len(neg_taken):,} records | POS={nneg_pol['positive']} NEG={nneg_pol['negative']} NEU={nneg_pol['neutral']}")

    # ── Chon POS records (strip NEU) ──────────────────────────────────────
    neg_taken_ids = {sid(r) for r in neg_taken}
    pos_taken = []
    n_pos = 0
    for r in pool_pos_raw:
        if sid(r) in neg_taken_ids:
            continue
        if n_pos >= target_pos:
            break
        # Strip NEU aspects
        stripped = [a for a in r["aspects"] if a["polarity"] != "neutral"]
        pos_spans = sum(1 for a in stripped if a["polarity"] == "positive")
        if not stripped or pos_spans == 0:
            continue
        if n_pos + pos_spans <= target_pos:
            pos_taken.append({**r, "aspects": stripped})
            n_pos += pos_spans
        elif n_pos < target_pos:
            # Cap
            capped = []
            for a in stripped:
                if a["polarity"] == "positive" and n_pos < target_pos:
                    capped.append(a)
                    n_pos += 1
                elif a["polarity"] != "positive":
                    capped.append(a)
            if capped:
                pos_taken.append({**r, "aspects": capped})

    npos_pol = cpol(pos_taken)
    print(f"[POS taken] {len(pos_taken):,} records | POS={npos_pol['positive']} NEG={npos_pol['negative']} NEU={npos_pol['neutral']} (NEU da strip)")
    print()

    merged = orig_recs + neg_taken + pos_taken
    rng.shuffle(merged)

    mp = cpol(merged)
    print(f"[Merged] {len(merged):,} records")
    print(f"  POS={mp['positive']}  NEG={mp['negative']}  NEU={mp['neutral']}")
    print(f"  Delta vs goc: DPOS={mp['positive']-op['positive']:+d}  DNEG={mp['negative']-op['negative']:+d}  DNEU={mp['neutral']-op['neutral']:+d}")
    pos_u = mp.get("positive", 0)
    if pos_u:
        print(f"  Ratio vs POS: NEG/POS={mp['negative']/pos_u:.2f}  NEU/POS={mp['neutral']/pos_u:.2f}")

    out_path = OUT_DIR / f"restaurants_train_shared_bt_pos{target_pos}_neg{target_neg}.json"

    if dry_run:
        print(f"\n[dry_run] Se ghi: {out_path}")
        return

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)
    print(f"\n[Saved] {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Trich BT records them POS/NEG, strip NEU, tao file merged rieng"
    )
    parser.add_argument("--target_pos", type=int, default=150)
    parser.add_argument("--target_neg", type=int, default=150)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.target_pos, args.target_neg, args.dry_run, args.seed)
