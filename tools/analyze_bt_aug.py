import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "data/processed/unified/fix tokenise for biltms/shared/restaurants_train_shared.json"

with open(PATH, encoding="utf-8") as f:
    data = json.load(f)


def cpol(recs):
    return Counter(a["polarity"] for r in recs for a in r["aspects"])


def sid(r):
    return str(r.get("sentence_id", ""))


bt_recs   = [r for r in data if "_bt" in sid(r)]
aug_recs  = [r for r in data if "_aug" in sid(r) and "_bt" not in sid(r)]
orig_recs = [r for r in data if "_bt" not in sid(r) and "_aug" not in sid(r)]

tp = cpol(data)
bp = cpol(bt_recs)
ap = cpol(aug_recs)
op = cpol(orig_recs)

print(f"Total:         {len(data)}")
print(f"BT aug:        {len(bt_recs)}")
print(f"Synonym aug:   {len(aug_recs)}")
print(f"Original:      {len(orig_recs)}")
print()
print(f"Overall  -> POS={tp['positive']} NEG={tp['negative']} NEU={tp['neutral']}")
print(f"BT only  -> POS={bp['positive']} NEG={bp['negative']} NEU={bp['neutral']}")
print(f"SYN only -> POS={ap['positive']} NEG={ap['negative']} NEU={ap['neutral']}")
print(f"Orig     -> POS={op['positive']} NEG={op['negative']} NEU={op['neutral']}")
print()

# Phan loai BT theo polarity chinh
bt_pos_dominant = [r for r in bt_recs if any(a["polarity"] == "positive" for a in r["aspects"])]
bt_neg_dominant = [r for r in bt_recs if any(a["polarity"] == "negative" for a in r["aspects"])]
bt_neu_dominant = [r for r in bt_recs if any(a["polarity"] == "neutral"  for a in r["aspects"])]
bt_pure_pos = [r for r in bt_recs if {a["polarity"] for a in r["aspects"]} == {"positive"}]
bt_pure_neg = [r for r in bt_recs if {a["polarity"] for a in r["aspects"]} == {"negative"}]
bt_pure_neu = [r for r in bt_recs if {a["polarity"] for a in r["aspects"]} == {"neutral"}]

print("=== BT records breakdown ===")
print(f"  Co it nhat 1 POS: {len(bt_pos_dominant)}")
print(f"  Co it nhat 1 NEG: {len(bt_neg_dominant)}")
print(f"  Co it nhat 1 NEU: {len(bt_neu_dominant)}")
print(f"  Thuan POS (khong co NEG/NEU): {len(bt_pure_pos)}")
print(f"  Thuan NEG (khong co POS/NEU): {len(bt_pure_neg)}")
print(f"  Thuan NEU (khong co POS/NEG): {len(bt_pure_neu)}")
print()

# Dem spans neu trong bt co pos va/hoac neg
bt_has_pos_or_neg = [r for r in bt_recs
                     if any(a["polarity"] in ("positive","negative") for a in r["aspects"])]
bp2 = cpol(bt_has_pos_or_neg)
print(f"BT co it nhat 1 POS hoac NEG: {len(bt_has_pos_or_neg)} recs")
print(f"  -> POS spans={bp2['positive']}  NEG spans={bp2['negative']}  NEU spans(keo theo)={bp2['neutral']}")
print()
print("Sample BT sentence_ids:", [sid(r) for r in bt_recs[:6]])
