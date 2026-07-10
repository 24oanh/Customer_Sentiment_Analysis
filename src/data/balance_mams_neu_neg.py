"""
Cân bằng NEU = NEG = POS trong train bằng cách thêm câu từ MAMS.

Chiến lược:
  - Nguồn gốc: restaurants_train_shared_pre_mams.json
  - Thêm từ MAMS (train+val+test): chỉ câu KHÔNG có bất kỳ positive aspect nào
    → đảm bảo POS không bao giờ tăng
  - Mục tiêu: NEG = NEU = POS (balanced)
  - Anti-leakage: blacklist unified val + test (SemEval 2014)
  - Selection: random shuffle → lấy phân phối tự nhiên của pool
    (pool MAMS no-POS không có câu 1-aspect — MAMS là multi-aspect dataset,
     tất cả câu eligible đều 2+ aspect; không thể giữ tỉ lệ 1-aspect của base)

Cách chạy:
    python src/data/balance_mams_neu_neg.py
    python src/data/balance_mams_neu_neg.py --dry_run

Output: data/processed/unified/shared/restaurants_train_shared_balanced.json
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
SHARED_DIR = ROOT / "data/processed/unified/shared"
MAMS_SHARED = ROOT / "data/processed/MAMS/shared"


def _dedup_key(s: str) -> str:
    return s.strip().lower()


def _count_pol(records: list) -> Counter:
    return Counter(a["polarity"] for r in records for a in r["aspects"])


def _aspect_dist(records: list) -> Counter:
    return Counter(len(r["aspects"]) for r in records)


def _print_pol(label: str, pol: Counter) -> None:
    total = sum(pol.values())
    if total == 0:
        print(f"  [{label}] no aspects")
        return
    pos = pol.get("positive", 0)
    neg = pol.get("negative", 0)
    neu = pol.get("neutral", 0)
    print(f"  [{label}] POS={pos} NEG={neg} NEU={neu} TOTAL={total}")
    if pos:
        print(f"           NEG/POS={neg/pos:.2f}  NEU/POS={neu/pos:.2f}")


def balance(dry_run: bool = False) -> None:
    base_path = SHARED_DIR / "restaurants_train_shared_pre_mams.json"
    if not base_path.exists():
        print(f"[ERROR] Không tìm thấy {base_path}")
        return

    with open(base_path, encoding="utf-8") as f:
        base_data = json.load(f)

    base_pol = _count_pol(base_data)
    pos_target = base_pol.get("positive", 0)
    cur_neg = base_pol.get("negative", 0)
    cur_neu = base_pol.get("neutral", 0)

    neg_deficit = pos_target - cur_neg
    neu_deficit = pos_target - cur_neu

    print("=" * 65)
    print("BALANCE MAMS NEU/NEG — mục tiêu: NEU = NEG = POS")
    print(f"Input : {base_path}")
    print("=" * 65)
    print(f"\n[Base] {len(base_data):,} sentences")
    _print_pol("base", base_pol)
    print(f"\n  Target POS={pos_target}")
    print(f"  NEG cần thêm: {neg_deficit}  |  NEU cần thêm: {neu_deficit}")

    # Blacklist: tất cả texts trong base + unified val + unified test
    blacklist: set[str] = {_dedup_key(r["sentence"]) for r in base_data}
    for split in ["val", "test"]:
        p = SHARED_DIR / f"restaurants_{split}_shared.json"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                for r in json.load(f):
                    blacklist.add(_dedup_key(r["sentence"]))
    print(f"\n  Blacklist: {len(blacklist):,} unique texts (base + val + test)")

    # Thu thập eligible từ MAMS (train+val+test): chỉ câu KHÔNG có POS
    all_no_pos: list[dict] = []
    for split in ["train", "val", "test"]:
        p = MAMS_SHARED / f"restaurants_{split}_shared.json"
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            mams = json.load(f)
        for r in mams:
            pols = {a["polarity"] for a in r["aspects"]}
            if "positive" not in pols and pols:
                all_no_pos.append({**r, "source": "mams"})

    eligible = [r for r in all_no_pos if _dedup_key(r["sentence"]) not in blacklist]
    dup_removed = len(all_no_pos) - len(eligible)
    ep = _count_pol(eligible)
    pool_asp_dist = Counter(len(r["aspects"]) for r in eligible)

    print(f"\n[MAMS pool — no POS] {len(all_no_pos):,} câu → sau blacklist: {len(eligible):,} (loại {dup_removed})")
    _print_pol("eligible pool", ep)
    print(f"  Pool aspect dist: { {k: pool_asp_dist[k] for k in sorted(pool_asp_dist)} }")

    has_1asp = any(len(r["aspects"]) == 1 for r in eligible)
    if not has_1asp:
        print("  [NOTE] Pool không có câu 1-aspect (MAMS là multi-aspect dataset).")
        print("         Phân phối 1-aspect của base không thể được giữ nguyên.")

    if neg_deficit <= 0 and neu_deficit <= 0:
        print("\n[INFO] Đã cân bằng, không cần thêm gì.")
        return

    # ── Selection: random shuffle → giữ phân phối tự nhiên của pool ──────────
    # Sort DESC (efficiency) sẽ over-select câu 3-5 aspect, lệch phân phối pool.
    # Random shuffle cho phân phối pool tự nhiên (2-asp ≈ 62%, 3-asp ≈ 29%, ...).
    rng = random.Random(SEED)
    pool = list(eligible)
    rng.shuffle(pool)

    taken: list[dict] = []
    n_neg = cur_neg
    n_neu = cur_neu

    for r in pool:
        if n_neg >= pos_target and n_neu >= pos_target:
            break

        r_neg = sum(1 for a in r["aspects"] if a["polarity"] == "negative")
        r_neu = sum(1 for a in r["aspects"] if a["polarity"] == "neutral")

        if n_neg < pos_target or n_neu < pos_target:
            taken.append(r)
            n_neg += r_neg
            n_neu += r_neu

    taken_pol = _count_pol(taken)
    taken_asp_dist = Counter(len(r["aspects"]) for r in taken)
    print(f"\n[Selected] {len(taken):,} câu từ MAMS")
    _print_pol("added", taken_pol)
    print(f"  Selected aspect dist: { {k: taken_asp_dist[k] for k in sorted(taken_asp_dist)} }")

    merged = base_data + taken
    rng2 = random.Random(SEED)
    rng2.shuffle(merged)

    final_pol = _count_pol(merged)
    print(f"\n[Balanced result] {len(merged):,} sentences")
    _print_pol("final", final_pol)

    # Kiểm tra phân phối aspect/câu
    base_dist  = _aspect_dist(base_data)
    final_dist = _aspect_dist(merged)
    print(f"\n  Phân phối aspects/câu:")
    print(f"    {'#asp':>4}  {'base':>6}  {'final':>6}")
    all_keys = sorted(set(base_dist.keys()) | set(final_dist.keys()))
    for k in all_keys:
        print(f"    {k:>4}  {base_dist.get(k,0):>6}  {final_dist.get(k,0):>6}")

    if dry_run:
        print("\n[dry_run] Không ghi file.")
        return

    out_path = SHARED_DIR / "restaurants_train_shared_balanced.json"
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)
    print(f"\n[Saved] {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Cân bằng train: NEU = NEG = POS bằng cách thêm câu MAMS không có POS"
    )
    parser.add_argument("--dry_run", action="store_true", help="Không ghi file, chỉ in thống kê")
    args = parser.parse_args()
    balance(dry_run=args.dry_run)
