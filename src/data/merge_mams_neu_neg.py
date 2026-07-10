"""
Merge MAMS neu_neg vào SemEval train để cải thiện mất cân bằng NEU/NEG.

Chiến lược: CHỈ lấy từ MAMS những câu có CẢ neutral VÀ negative aspects,
KHÔNG có positive. Như vậy POS không tăng, chỉ tăng NEU và NEG.

Cách chạy:
    python src/data/merge_mams_neu_neg.py
    python src/data/merge_mams_neu_neg.py --max_ratio 1.2
    python src/data/merge_mams_neu_neg.py --dry_run

Input : data/processed/unified/shared/restaurants_train_shared_pre_aug.json
        (hoặc restaurants_train_shared.json nếu pre_aug không tồn tại)
Output: ghi đè restaurants_train_shared.json
Backup: restaurants_train_shared_pre_mams.json (nếu chưa có)
"""

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

SEED = 42
_project_root = Path(__file__).resolve().parents[2]
_unified_out = Path("data/processed/unified/fix tokenise for biltms")
SHARED_DIR = _project_root / _unified_out / "shared"
MAMS_SHARED = _project_root / "data/processed/MAMS/shared/"


def _dedup_key(s: str) -> str:
    return s.strip().lower()


def count_polarity(records: list) -> Counter:
    return Counter(a["polarity"] for r in records for a in r["aspects"])


def merge_mams_neu_neg(
    max_ratio: float | None = None,
    dry_run: bool = False,
) -> None:
    """
    Gộp câu MAMS neu_neg (chỉ neu+neg, không pos) vào train.

    max_ratio: Nếu set (vd 1.2), giới hạn NEG/NEU không vượt POS * max_ratio.
               None = không giới hạn, lấy tất cả eligible.
    """
    train_path = SHARED_DIR / "restaurants_train_shared_pre_aug.json"
    pre_aug_path = SHARED_DIR / "restaurants_train_shared_pre_aug_.json"
    pre_mams_path = SHARED_DIR / "restaurants_train_shared_pre_mams.json"

    load_path = pre_aug_path if pre_aug_path.exists() else train_path
    if not load_path.exists():
        print(f"[ERROR] Không tìm thấy {load_path}")
        return

    with open(load_path, encoding="utf-8") as f:
        train_data = json.load(f)

    blacklist = {_dedup_key(r["sentence"]) for r in train_data}
    val_path = SHARED_DIR / "restaurants_val_shared.json"
    test_path = SHARED_DIR / "restaurants_test_shared.json"
    for p in [val_path, test_path]:
        if p.exists():
            with open(p, encoding="utf-8") as f:
                for r in json.load(f):
                    blacklist.add(_dedup_key(r["sentence"]))

    neu_neg_records = []
    for split in ["train", "val", "test"]:
        path = MAMS_SHARED / f"restaurants_{split}_shared.json"
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            mams = json.load(f)
        for r in mams:
            pols = {a["polarity"] for a in r["aspects"]}
            if pols == {"neutral", "negative"}:
                r_copy = {**r, "source": "mams"}
                neu_neg_records.append(r_copy)

    eligible = [r for r in neu_neg_records if _dedup_key(r["sentence"]) not in blacklist]
    print(f"[Merge] MAMS neu_neg eligible: {len(eligible):,} câu")

    if max_ratio is not None and max_ratio > 0:
        cur_pol = count_polarity(train_data)
        pos_count = cur_pol.get("positive", 0)
        cap = int(pos_count * max_ratio) if pos_count else 999999
        cur_neg = cur_pol.get("negative", 0)
        cur_neu = cur_pol.get("neutral", 0)
        rng = random.Random(SEED)
        rng.shuffle(eligible)
        taken = []
        n_neg, n_neu = cur_neg, cur_neu
        for r in eligible:
            r_neg = sum(1 for a in r["aspects"] if a["polarity"] == "negative")
            r_neu = sum(1 for a in r["aspects"] if a["polarity"] == "neutral")
            if n_neg + r_neg <= cap and n_neu + r_neu <= cap:
                taken.append(r)
                n_neg += r_neg
                n_neu += r_neu
        eligible = taken
        print(f"[Merge] max_ratio={max_ratio} -> cap NEG/NEU<={cap} -> lay {len(eligible):,} cau")

    merged = train_data + eligible
    random.seed(SEED)
    random.shuffle(merged)

    new_pol = count_polarity(merged)
    print(f"\n[After] {len(merged):,} sentences")
    print(f"  POS: {new_pol.get('positive',0):,}  NEG: {new_pol.get('negative',0):,}  NEU: {new_pol.get('neutral',0):,}")
    pos_u = new_pol.get("positive", 0)
    if pos_u:
        print(f"  Ratio vs POS: NEG/POS={new_pol.get('negative',0)/pos_u:.2f}  NEU/POS={new_pol.get('neutral',0)/pos_u:.2f}")

    if dry_run:
        print("\n[dry_run] Không ghi file.")
        return

    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    if not pre_mams_path.exists():
        shutil.copy(load_path, pre_mams_path)
        print(f"\n[Backup] {pre_mams_path}")

    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)
    print(f"[Saved]  {train_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Merge MAMS neu_neg vào SemEval train (không tăng POS)"
    )
    parser.add_argument(
        "--max_ratio",
        type=float,
        default=None,
        help="Gioi han NEG/NEU <= POS * max_ratio (vd 1.2). None = lay tat ca",
    )
    parser.add_argument("--dry_run", action="store_true", help="Khong ghi file")
    args = parser.parse_args()
    merge_mams_neu_neg(max_ratio=args.max_ratio, dry_run=args.dry_run)
