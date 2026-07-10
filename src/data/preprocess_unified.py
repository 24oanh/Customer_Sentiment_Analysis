"""
BƯỚC 1 — Tạo file SHARED (chung cho TẤT CẢ models).

Dataset hỗ trợ:
  - semeval (mặc định): Gộp SemEval 2014 + 2016 Restaurants
  - mams: MAMS-ATSA (đã có sẵn train/val/test splits)
  - merged: Gộp SemEval 2014 + MAMS-ATSA (ưu tiên SemEval khi trùng)
  - pooled: Gộp TẤT CẢ (train+val+test) của SemEval 2014 + MAMS → chia lại 9/1/1

SemEval pipeline 9 bước:
  1. Chia val từ 2014 train (stratified 85/15)
  2. Lọc train_2014 và val_2014 chống test (tránh leakage), build blacklist
  3. Parse 2016 train — lọc explicit aspects (bỏ NULL)
  4. Dedup 2016 với 2014 train
  5. Lọc blacklist trên 2016_new
  6. Lọc câu có NEU/NEG từ 2016_clean
  7. Gộp train_2014 + 2016_neu_neg, dedup nội bộ, shuffle -> final_train
  8. (Augmentation — chạy riêng bằng augment_neu.py)
  9. Sanity check (train/val/test overlap, duplicate nội bộ)

Cách chạy:
    python src/data/preprocess_unified.py step1
    python src/data/preprocess_unified.py step1 --dataset mams
    python src/data/preprocess_unified.py step1 --dataset pooled

Output (data/processed/unified/shared/):
    restaurants_train_shared.json
    restaurants_val_shared.json
    restaurants_test_shared.json
    restaurants_test16_shared.json   (chỉ semeval)

────────────────────────────────────────────────

BƯỚC 2 — Tokenize theo model (word / wordpiece), tạo BIO CSV.

Đọc file shared JSON ở Bước 1, tokenize, align BIO labels, lưu CSV.

Cách chạy:
    python src/data/preprocess_unified.py step2 --tokenizer_type word
    python src/data/preprocess_unified.py step2 --tokenizer_type wordpiece
    python src/data/preprocess_unified.py step2 --dataset mams --tokenizer_type wordpiece

Output (data/processed/unified/):
    restaurants_{split}_unified_{tokenizer_type}.csv

────────────────────────────────────────────────

Chạy cả 2 bước liên tiếp:
    python src/data/preprocess_unified.py all
    python src/data/preprocess_unified.py all --tokenizer_type word
    python src/data/preprocess_unified.py all --tokenizer_type wordpiece
    python src/data/preprocess_unified.py all --dataset mams

Labels: O(0), B-POS(1), I-POS(2), B-NEG(3), I-NEG(4), B-NEU(5), I-NEU(6)
"""

import argparse
import json
import os
import random
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pandas as pd

# Đảm bảo import được package src khi chạy script trực tiếp
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.tokenize_utils import tokenize_words_punct_separate
from sklearn.model_selection import train_test_split

# ──────────────────────────────────────────────────────────────────────────────
# Label scheme
# ──────────────────────────────────────────────────────────────────────────────

LABEL2ID = {
    "O":     0,
    "B-POS": 1, "I-POS": 2,
    "B-NEG": 3, "I-NEG": 4,
    "B-NEU": 5, "I-NEU": 6,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
NUM_LABELS = len(LABEL2ID)

VALID_POLARITIES = {"positive", "negative", "neutral"}
POLARITY_SUFFIX = {"positive": "POS", "negative": "NEG", "neutral": "NEU"}

VAL_RATIO = 0.15   # 85/15 split để giữ nhiều train hơn
MERGED_VAL_RATIO = 0.20  # 80/20 split cho merged pipeline
SEED      = 42

_project_root = os.environ.get("PROJECT_ROOT", ".")
_unified_out  = os.environ.get("UNIFIED_OUT_DIR", "data/processed/unified")

RAW_DIR    = Path(_project_root) / "data/raw"
OUTPUT_DIR = Path(_unified_out)          # gốc unified (chứa shared/ + các subdir model)
SHARED_DIR = OUTPUT_DIR / "shared"

# SemEval-2014
TRAIN_XML_2014 = RAW_DIR / "2014" / "Restaurants_Train_v2.xml"
TEST_XML_2014  = RAW_DIR / "2014" / "ABSA_Gold_TestData_Restaurants_Test_Gold.txt"

# SemEval-2016 (superset of 2015 — không cần 2015 riêng)
TRAIN_XML_2016 = RAW_DIR / "2016" / "ABSA16_Restaurants_Train_SB1_v2.xml"
TEST_XML_2016  = RAW_DIR / "2016" / "ABSA16_Restaurants_Test.xml"

# MAMS-ATSA (đã có sẵn 3 splits)
MAMS_DIR       = RAW_DIR / "MAMS-ATSA"
MAMS_TRAIN_XML = MAMS_DIR / "train.xml"
MAMS_VAL_XML   = MAMS_DIR / "val.xml"
MAMS_TEST_XML  = MAMS_DIR / "test.xml"
MAMS_SHARED_DIR = OUTPUT_DIR / "MAMS" / "shared"


# ══════════════════════════════════════════════════════════════════════════════
# BƯỚC 1 — Parse XML → Split → Lưu JSON (SHARED, không tokenize)
# ══════════════════════════════════════════════════════════════════════════════

def parse_xml_2014(xml_path: Path) -> list[dict]:
    """
    Parse file XML SemEval 2014 → list sentence records.

    Mỗi record: {sentence_id, sentence (original case), aspects: [{from, to, polarity}]}
    Bỏ conflict, giữ positive/negative/neutral.
    Câu không có aspect → aspects=[] (negative example).
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    records = []
    for sentence in root.findall("sentence"):
        sent_id  = sentence.get("id", "")
        raw_text = (sentence.findtext("text") or "").strip()
        lower_for_align = raw_text.lower()

        aspects = []
        aspect_terms_el = sentence.find("aspectTerms")
        if aspect_terms_el is not None:
            for at in aspect_terms_el.findall("aspectTerm"):
                polarity = (at.get("polarity") or "").strip()
                if polarity not in VALID_POLARITIES:
                    continue

                from_raw = at.get("from")
                to_raw   = at.get("to")
                if from_raw is None or to_raw is None:
                    continue

                from_char = int(from_raw)
                to_char   = int(to_raw)
                lower_term = (at.get("term") or "").strip().lower()

                if lower_for_align[from_char:to_char] == lower_term:
                    adjusted_from, adjusted_to = from_char, to_char
                else:
                    idx = lower_for_align.find(lower_term, max(0, from_char - 5))
                    if idx == -1:
                        continue
                    adjusted_from = idx
                    adjusted_to   = idx + len(lower_term)

                aspects.append({
                    "from":     adjusted_from,
                    "to":       adjusted_to,
                    "polarity": polarity,
                })

        records.append({
            "sentence_id": sent_id,
            "sentence":    raw_text,
            "aspects":     aspects,
        })

    return records


def parse_xml_2016(xml_path: Path) -> list[dict]:
    """
    Parse file XML SemEval 2015/2016 → list sentence records.

    Cấu trúc: <Reviews> → <Review> → <sentences> → <sentence> → <Opinions> → <Opinion>
    Bỏ implicit aspects (target="NULL", from==to==0).
    Giữ positive/negative/neutral.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    records = []
    for review in root.findall("Review"):
        sents_el = review.find("sentences")
        if sents_el is None:
            continue
        for sentence in sents_el.findall("sentence"):
            sent_id  = sentence.get("id", "")
            raw_text = (sentence.findtext("text") or "").strip()
            lower_for_align = raw_text.lower()

            aspects = []
            opinions_el = sentence.find("Opinions")
            if opinions_el is not None:
                for op in opinions_el.findall("Opinion"):
                    target   = (op.get("target") or "").strip()
                    polarity = (op.get("polarity") or "").strip()

                    if target == "NULL":
                        continue
                    if polarity not in VALID_POLARITIES:
                        continue

                    from_raw = op.get("from")
                    to_raw   = op.get("to")
                    if from_raw is None or to_raw is None:
                        continue

                    from_char = int(from_raw)
                    to_char   = int(to_raw)

                    if from_char == to_char:
                        continue

                    lower_term = target.lower()

                    if lower_for_align[from_char:to_char] == lower_term:
                        adjusted_from, adjusted_to = from_char, to_char
                    else:
                        idx = lower_for_align.find(lower_term, max(0, from_char - 5))
                        if idx == -1:
                            continue
                        adjusted_from = idx
                        adjusted_to   = idx + len(lower_term)

                    aspects.append({
                        "from":     adjusted_from,
                        "to":       adjusted_to,
                        "polarity": polarity,
                    })

            records.append({
                "sentence_id": sent_id,
                "sentence":    raw_text,
                "aspects":     aspects,
            })

    return records


def _dedup_key(sentence: str) -> str:
    """Normalize text for case-insensitive dedup."""
    return sentence.strip().lower()


def _polarity_label(aspects: list[dict]) -> str:
    """Trả về nhãn stratify dựa trên polarity mix của câu."""
    pols = {a["polarity"] for a in aspects}
    if not pols:
        return "no_aspect"
    if "negative" in pols:
        return "has_neg"
    if "neutral" in pols:
        return "has_neu"
    return "pos_only"


def _save_json(recs: list[dict], path: Path, label: str) -> None:
    """Ghi list[dict] ra JSON và in thống kê."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(recs, f, ensure_ascii=False, indent=2)
    n_asp = sum(len(r["aspects"]) for r in recs)
    pol_counter = Counter(a["polarity"] for r in recs for a in r["aspects"])
    print(f"  [{label}] {len(recs):,} sentences, {n_asp:,} aspects -> {path}")
    if pol_counter:
        print(f"         POS={pol_counter.get('positive',0)}  "
              f"NEG={pol_counter.get('negative',0)}  "
              f"NEU={pol_counter.get('neutral',0)}")


def run_step1(only_2014: bool = False):
    """
    BƯỚC 1: Pipeline 9 bước — Gộp 2014 + 2016 → shared JSON.

    Output đảm bảo CẢ 2 MODEL dùng CÙNG tập sentences + aspects.
    Nếu only_2014=True: bỏ qua bước 3-7, chỉ dùng SemEval 2014.
    """
    SHARED_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("BƯỚC 1 — Gộp SemEval 2014 + 2016 → shared data")
    print(f"Input : {RAW_DIR}")
    print(f"Output: {SHARED_DIR}")
    print("=" * 70)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Bước 1 — Chia val từ 2014 train (stratified)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"\n[Bước 1/9] Parse 2014 train: {TRAIN_XML_2014.name}")
    all_2014 = parse_xml_2014(TRAIN_XML_2014)
    print(f"  → {len(all_2014):,} câu, "
          f"{sum(len(r['aspects']) for r in all_2014):,} aspects (bỏ conflict)")

    strat_labels = [_polarity_label(r["aspects"]) for r in all_2014]
    train_2014, val_2014 = train_test_split(
        all_2014,
        test_size=VAL_RATIO,
        stratify=strat_labels,
        random_state=SEED,
    )
    print(f"  → train_2014: {len(train_2014):,} câu | val_2014: {len(val_2014):,} câu")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Bước 2 — Build blacklist (val + test_2014 + test_2016)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"\n[Bước 2/9] Parse test sets & build blacklist")
    test_2014 = parse_xml_2014(TEST_XML_2014)
    test_2016 = parse_xml_2016(TEST_XML_2016)
    print(f"  test_2014: {len(test_2014):,} câu")
    print(f"  test_2016: {len(test_2016):,} câu")

    # Lọc train_2014 và val_2014: loại câu trùng test (tránh train/val-test leakage)
    test_keys_all = {_dedup_key(r["sentence"]) for r in test_2014} | {_dedup_key(r["sentence"]) for r in test_2016}
    n_before_train = len(train_2014)
    train_2014 = [r for r in train_2014 if _dedup_key(r["sentence"]) not in test_keys_all]
    if n_before_train - len(train_2014):
        print(f"  → Loại {n_before_train - len(train_2014)} câu train_2014 trùng test → còn {len(train_2014):,} câu")
    n_before_val = len(val_2014)
    val_2014 = [r for r in val_2014 if _dedup_key(r["sentence"]) not in test_keys_all]
    if n_before_val - len(val_2014):
        print(f"  → Loại {n_before_val - len(val_2014)} câu val_2014 trùng test → còn {len(val_2014):,} câu")

    # Rebuild blacklist sau khi filter val
    blacklist = ({_dedup_key(r["sentence"]) for r in val_2014}
                 | {_dedup_key(r["sentence"]) for r in test_2014}
                 | {_dedup_key(r["sentence"]) for r in test_2016})
    print(f"  → blacklist: {len(blacklist):,} unique texts")

    if not only_2014:
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # Bước 3 — Parse 2016 train, lọc explicit aspects (bỏ NULL)
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        print(f"\n[Bước 3/9] Parse 2016 train: {TRAIN_XML_2016.name}")
        all_2016 = parse_xml_2016(TRAIN_XML_2016)
        n_2016_asp = sum(len(r["aspects"]) for r in all_2016)
        n_2016_with_asp = sum(1 for r in all_2016 if r["aspects"])
        print(f"  → {len(all_2016):,} câu, {n_2016_asp:,} explicit aspects "
              f"({n_2016_with_asp:,} câu có aspect)")

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # Bước 4 — Dedup 2016 với 2014 train (theo text.lower())
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        print(f"\n[Bước 4/9] Dedup 2016 với train_2014")
        train_2014_keys = {_dedup_key(r["sentence"]) for r in train_2014}
        recs_2016_new = [r for r in all_2016 if _dedup_key(r["sentence"]) not in train_2014_keys]
        n_dup = len(all_2016) - len(recs_2016_new)
        print(f"  → Loại {n_dup:,} câu trùng → 2016_new: {len(recs_2016_new):,} câu")

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # Bước 5 — Lọc blacklist trên 2016_new
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        print(f"\n[Bước 5/9] Lọc blacklist trên 2016_new")
        recs_2016_clean = [r for r in recs_2016_new if _dedup_key(r["sentence"]) not in blacklist]
        n_bl = len(recs_2016_new) - len(recs_2016_clean)
        print(f"  → Loại {n_bl:,} câu trùng val/test → 2016_clean: {len(recs_2016_clean):,} câu")

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # Bước 6 — Lọc câu có NEU/NEG từ 2016_clean
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        print(f"\n[Bước 6/9] Lọc câu có ít nhất 1 aspect NEU hoặc NEG")
        recs_2016_neu_neg = [
            r for r in recs_2016_clean
            if any(a["polarity"] in ("negative", "neutral") for a in r["aspects"])
        ]
        n_2016_asp_final = sum(len(r["aspects"]) for r in recs_2016_neu_neg)
        pol_2016 = Counter(a["polarity"] for r in recs_2016_neu_neg for a in r["aspects"])
        print(f"  → 2016_neu_neg: {len(recs_2016_neu_neg):,} câu, {n_2016_asp_final:,} aspects")
        print(f"    POS={pol_2016.get('positive',0)}  "
              f"NEG={pol_2016.get('negative',0)}  "
              f"NEU={pol_2016.get('neutral',0)}")

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # Bước 7 — Gộp train cuối: train_2014 + 2016_neu_neg, shuffle
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        print(f"\n[Bước 7/9] Gộp train_2014 + 2016_neu_neg → final_train")

        # Tag source cho traceability
        for r in train_2014:
            r["source"] = "2014"
        for r in recs_2016_neu_neg:
            r["source"] = "2016"

        final_train = train_2014 + recs_2016_neu_neg
        random.seed(SEED)
        random.shuffle(final_train)

        # Dedup nội bộ theo text (giữ bản đầu tiên, case-insensitive)
        seen = set()
        deduped = []
        for r in final_train:
            key = _dedup_key(r["sentence"])
            if key not in seen:
                seen.add(key)
                deduped.append(r)
        n_dedup = len(final_train) - len(deduped)
        if n_dedup:
            print(f"  → Loại {n_dedup} câu trùng text nội bộ → còn {len(deduped):,} câu")
        final_train = deduped

        n_from_14 = sum(1 for r in final_train if r["source"] == "2014")
        n_from_16 = sum(1 for r in final_train if r["source"] == "2016")
        print(f"  → final_train: {len(final_train):,} câu "
              f"(2014: {n_from_14:,} + 2016: {n_from_16:,})")
    else:
        # ── only_2014 mode: chỉ dùng SemEval 2014 ──────────────────────────
        print(f"\n[Bước 3-7] BỎ QUA — chế độ --only-2014, chỉ dùng SemEval 2014")
        for r in train_2014:
            r["source"] = "2014"
        final_train = train_2014
        random.seed(SEED)
        random.shuffle(final_train)
        seen = set()
        deduped = []
        for r in final_train:
            key = _dedup_key(r["sentence"])
            if key not in seen:
                seen.add(key)
                deduped.append(r)
        n_dedup = len(final_train) - len(deduped)
        if n_dedup:
            print(f"  → Loại {n_dedup} câu trùng text nội bộ → còn {len(deduped):,} câu")
        final_train = deduped
        print(f"  → final_train: {len(final_train):,} câu (chỉ 2014)")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Bước 8 — (Augmentation chạy riêng bằng augment_neu.py)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"\n[Bước 8/9] Augmentation → chạy riêng: python src/data/augment_neu.py")
    print(f"           Merge MAMS neu_neg (tranh tang POS): python src/data/merge_mams_neu_neg.py")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Bước 9 — Sanity check
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"\n[Bước 9/9] Sanity check")

    # Check train ∩ val = 0 (case-insensitive)
    train_keys  = {_dedup_key(r["sentence"]) for r in final_train}
    val_keys    = {_dedup_key(r["sentence"]) for r in val_2014}
    test14_keys = {_dedup_key(r["sentence"]) for r in test_2014}
    test16_keys = {_dedup_key(r["sentence"]) for r in test_2016}

    leak_val  = train_keys & val_keys
    leak_t14  = train_keys & test14_keys
    leak_t16  = train_keys & test16_keys

    ok = True
    if leak_val:
        print(f"    train ∩ val = {len(leak_val)} câu — CÓ VẤN ĐỀ!")
        ok = False
    else:
        print(f"   train ∩ val = 0")

    if leak_t14:
        print(f"    train ∩ test_2014 = {len(leak_t14)} câu — CÓ VẤN ĐỀ!")
        ok = False
    else:
        print(f"   train ∩ test_2014 = 0")

    if leak_t16:
        print(f"    train ∩ test_2016 = {len(leak_t16)} câu — CÓ VẤN ĐỀ!")
        ok = False
    else:
        print(f"   train ∩ test_2016 = 0")

    leak_val_t14 = val_keys & test14_keys
    leak_val_t16 = val_keys & test16_keys
    leak_t14_t16 = test14_keys & test16_keys
    if leak_val_t14:
        print(f"    val ∩ test_2014 = {len(leak_val_t14)} câu — CÓ VẤN ĐỀ!")
        ok = False
    else:
        print(f"   val ∩ test_2014 = 0")
    if leak_val_t16:
        print(f"    val ∩ test_2016 = {len(leak_val_t16)} câu — CÓ VẤN ĐỀ!")
        ok = False
    else:
        print(f"   val ∩ test_2016 = 0")
    if leak_t14_t16:
        print(f"    test_2014 ∩ test_2016 = {len(leak_t14_t16)} câu — CÓ VẤN ĐỀ!")
        ok = False
    else:
        print(f"   test_2014 ∩ test_2016 = 0")

    train_unique = len({_dedup_key(r["sentence"]) for r in final_train})
    if train_unique < len(final_train):
        print(f"    train có {len(final_train) - train_unique} câu trùng text nội bộ — CÓ VẤN ĐỀ!")
        ok = False
    else:
        print(f"   train không có duplicate text nội bộ")

    # Polarity distribution
    final_pol = Counter(a["polarity"] for r in final_train for a in r["aspects"])
    total_asp = sum(final_pol.values())
    print(f"\n  Phân bố final_train ({total_asp:,} aspects):")
    for p in ["positive", "negative", "neutral"]:
        c = final_pol.get(p, 0)
        print(f"    {p:>10}: {c:>5} ({c/total_asp*100:.1f}%)")

    if not ok:
        print("\n[FAIL] Sanity check THẤT BẠI — kiểm tra lại pipeline!")
        return

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Lưu JSON
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"\n{'─'*60}")
    print("Lưu JSON →")
    _save_json(final_train, SHARED_DIR / "restaurants_train_shared.json", "train")
    _save_json(val_2014,    SHARED_DIR / "restaurants_val_shared.json",   "val")
    _save_json(test_2014,   SHARED_DIR / "restaurants_test_shared.json",  "test")
    _save_json(test_2016,   SHARED_DIR / "restaurants_test16_shared.json", "test16")

    total = len(final_train) + len(val_2014) + len(test_2014) + len(test_2016)
    print(f"\n✓ Bước 1 hoàn thành. {total:,} câu đã lưu vào {SHARED_DIR}/")
    print("  → train/val/test dùng cho training/evaluation chính (benchmark 2014)")
    print("  → test16 dùng để đánh giá khả năng tổng quát hóa")
    print("  → Chạy augment_neu.py nếu cần tăng cường NEU/NEG.")


# ══════════════════════════════════════════════════════════════════════════════
# BƯỚC 1 SE_MAMS_ALL — Giữ val/test SemEval 2014, train = SemEval + toàn bộ MAMS
# ══════════════════════════════════════════════════════════════════════════════

def run_step1_se_mams_all():
    """
    Chiến lược split mới:
      - Test  : SemEval 2014 test — giữ nguyên (benchmark gốc)
      - Val   : 20% stratified từ SemEval 2014 train (chỉ SemEval, không MAMS)
      - Train : 80% SemEval 2014 train + TOÀN BỘ MAMS (train + val + test)
                → khác merged (merged chỉ dùng MAMS train+val, bỏ MAMS test)

    Anti-leakage:
      - Loại câu MAMS nào trùng SemEval test (blacklist)
      - Loại câu MAMS nào trùng SemEval val (val là chuẩn SemEval, không đổi)
      - Ưu tiên SemEval khi text trùng nhau giữa SemEval train và MAMS

    Pipeline 5 bước:
      1. Parse raw XML
      2. Split SemEval 2014 train → 80/20 (stratified, seed=42)
      3. Anti-leakage: loại MAMS trùng SemEval test + SemEval val
      4. Gộp train + dedup nội bộ + đảm bảo train ∩ val = Ø
      5. Sanity check + lưu JSON
    """
    SHARED_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("SE_MAMS_ALL -- SemEval 2014 val/test + train=(SemEval + ALL MAMS)")
    print("  val   = SemEval 2014 only (20% stratified)")
    print("  test  = SemEval 2014 test only")
    print("  train = 80% SemEval 2014 + MAMS train + MAMS val + MAMS test")
    print(f"Output: {SHARED_DIR}")
    print("=" * 70)

    # ---- 1. Parse raw XML ------------------------------------------------
    print(f"\n[1/5] Parse raw XML")

    all_2014_train = parse_xml_2014(TRAIN_XML_2014)
    test_2014      = parse_xml_2014(TEST_XML_2014)
    mams_train     = parse_xml_2014(MAMS_TRAIN_XML)
    mams_val       = parse_xml_2014(MAMS_VAL_XML)
    mams_test      = parse_xml_2014(MAMS_TEST_XML)

    for r in all_2014_train: r["source"] = "2014"
    for r in test_2014:      r["source"] = "2014"
    for r in mams_train:     r["source"] = "mams"
    for r in mams_val:       r["source"] = "mams"
    for r in mams_test:      r["source"] = "mams"

    for label, recs in [
        ("SemEval2014 train", all_2014_train),
        ("SemEval2014 test",  test_2014),
        ("MAMS train",        mams_train),
        ("MAMS val",          mams_val),
        ("MAMS test",         mams_test),
    ]:
        n_asp = sum(len(r["aspects"]) for r in recs)
        print(f"  {label:20s}: {len(recs):>5,} sentences, {n_asp:>5,} aspects")

    # ---- 2. Split SemEval 2014 train → 80/20 (stratified) ---------------
    print(f"\n[2/5] Split SemEval 2014 train → 80/20 (stratified, seed={SEED})")

    strat_labels = [_polarity_label(r["aspects"]) for r in all_2014_train]
    train_se, val_se = train_test_split(
        all_2014_train,
        test_size=MERGED_VAL_RATIO,
        stratify=strat_labels,
        random_state=SEED,
    )
    print(f"  train_se: {len(train_se):,} | val_se: {len(val_se):,}")

    # ---- 3. Anti-leakage ------------------------------------------------
    # Blacklist gồm: SemEval test + SemEval val (val là chuẩn, không đổi)
    print(f"\n[3/5] Anti-leakage: loại MAMS trùng SemEval test hoặc SemEval val")

    se_fixed_keys = (
        {_dedup_key(r["sentence"]) for r in test_2014}
        | {_dedup_key(r["sentence"]) for r in val_se}
    )
    # Cũng loại câu MAMS trùng SemEval train (ưu tiên SemEval)
    se_train_keys = {_dedup_key(r["sentence"]) for r in train_se}
    blacklist_mams = se_fixed_keys | se_train_keys

    print(f"  blacklist (SemEval test+val+train): {len(blacklist_mams):,} unique texts")

    all_mams = mams_train + mams_val + mams_test
    n_before = len(all_mams)
    all_mams = [r for r in all_mams if _dedup_key(r["sentence"]) not in blacklist_mams]
    print(f"  MAMS (train+val+test): {n_before:,} → loại {n_before - len(all_mams):,} "
          f"trùng SemEval → còn {len(all_mams):,}")

    # ---- 4. Gộp train + dedup nội bộ ------------------------------------
    print(f"\n[4/5] Gộp train + dedup nội bộ")

    final_train = train_se + all_mams
    random.seed(SEED)
    random.shuffle(final_train)

    # Loại trùng nội bộ (giữ bản đầu tiên)
    seen: set = set()
    deduped = []
    for r in final_train:
        k = _dedup_key(r["sentence"])
        if k not in seen:
            seen.add(k)
            deduped.append(r)
    n_dedup = len(final_train) - len(deduped)
    if n_dedup:
        print(f"  Loại {n_dedup} câu trùng nội bộ → còn {len(deduped):,}")
    final_train = deduped

    final_val        = val_se
    final_test_2014  = list(test_2014)

    n_se  = sum(1 for r in final_train if r.get("source") == "2014")
    n_mams = sum(1 for r in final_train if r.get("source") == "mams")
    print(f"  final_train: {len(final_train):,} (SemEval: {n_se:,} + MAMS: {n_mams:,})")
    print(f"  final_val  : {len(final_val):,}  (SemEval only)")
    print(f"  final_test : {len(final_test_2014):,}  (SemEval only)")

    # ---- 5. Sanity check + lưu JSON ------------------------------------
    print(f"\n[5/5] Sanity check")

    train_keys = {_dedup_key(r["sentence"]) for r in final_train}
    val_keys   = {_dedup_key(r["sentence"]) for r in final_val}
    test_keys  = {_dedup_key(r["sentence"]) for r in final_test_2014}

    ok = True
    for pair_name, set_a, set_b in [
        ("train & val",  train_keys, val_keys),
        ("train & test", train_keys, test_keys),
        ("val   & test", val_keys,   test_keys),
    ]:
        overlap = set_a & set_b
        if overlap:
            print(f"  {pair_name} = {len(overlap)} sentences -- LEAK!")
            ok = False
        else:
            print(f"  {pair_name} = 0")

    for split_name, recs in [
        ("train", final_train), ("val", final_val), ("test", final_test_2014)
    ]:
        unique = len({_dedup_key(r["sentence"]) for r in recs})
        if unique < len(recs):
            print(f"  {split_name} internal duplicates: {len(recs) - unique} -- ISSUE!")
            ok = False
        else:
            print(f"  {split_name} no internal duplicates")

    for split_name, recs in [
        ("train", final_train), ("val", final_val), ("test", final_test_2014)
    ]:
        pol = Counter(a["polarity"] for r in recs for a in r["aspects"])
        total = sum(pol.values())
        if total:
            print(f"\n  {split_name} polarity ({total:,} aspects):")
            for p in ["positive", "negative", "neutral"]:
                c = pol.get(p, 0)
                print(f"    {p:>10}: {c:>5} ({c / total * 100:.1f}%)")

    if not ok:
        print("\n[FAIL] Sanity check FAILED!")
        return

    print(f"\n{'-' * 60}")
    print("Save JSON ->")
    _save_json(final_train,     SHARED_DIR / "restaurants_train_shared.json",  "train")
    _save_json(final_val,       SHARED_DIR / "restaurants_val_shared.json",    "val")
    _save_json(final_test_2014, SHARED_DIR / "restaurants_test_shared.json",   "test")

    total = len(final_train) + len(final_val) + len(final_test_2014)
    print(f"\nSE_MAMS_ALL done. {total:,} sentences saved to {SHARED_DIR}/")
    print(f"  train={len(final_train):,} | val={len(final_val):,} | test={len(final_test_2014):,}")
    print("  → val/test = SemEval 2014 chuẩn benchmark")
    print("  → train tận dụng toàn bộ MAMS (train+val+test)")


# ══════════════════════════════════════════════════════════════════════════════
# BƯỚC 1 MAMS — Parse MAMS-ATSA XML → Shared JSON (dùng splits có sẵn)
# ══════════════════════════════════════════════════════════════════════════════

def run_step1_mams():
    """
    BƯỚC 1 MAMS: Dùng trực tiếp 3 splits có sẵn của MAMS-ATSA.

    Không cần chia val hay dedup với dataset khác vì MAMS-ATSA
    đã được curate sẵn với train/val/test không overlap.
    Lọc conflict (chỉ giữ positive/negative/neutral).
    """
    MAMS_SHARED_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("BƯỚC 1 MAMS — Parse MAMS-ATSA → shared data")
    print(f"Input : {MAMS_DIR}")
    print(f"Output: {MAMS_SHARED_DIR}")
    print("=" * 70)

    print(f"\n[1/4] Parse MAMS train: {MAMS_TRAIN_XML.name}")
    mams_train = parse_xml_2014(MAMS_TRAIN_XML)
    print(f"  → {len(mams_train):,} câu, "
          f"{sum(len(r['aspects']) for r in mams_train):,} aspects (bỏ conflict)")

    print(f"\n[2/4] Parse MAMS val: {MAMS_VAL_XML.name}")
    mams_val = parse_xml_2014(MAMS_VAL_XML)
    print(f"  → {len(mams_val):,} câu, "
          f"{sum(len(r['aspects']) for r in mams_val):,} aspects (bỏ conflict)")

    print(f"\n[3/4] Parse MAMS test: {MAMS_TEST_XML.name}")
    mams_test = parse_xml_2014(MAMS_TEST_XML)
    print(f"  → {len(mams_test):,} câu, "
          f"{sum(len(r['aspects']) for r in mams_test):,} aspects (bỏ conflict)")

    # Tag source
    for r in mams_train:
        r["source"] = "mams"
    for r in mams_val:
        r["source"] = "mams"
    for r in mams_test:
        r["source"] = "mams"

    print(f"\n[4/4] Sanity check")

    train_keys = {_dedup_key(r["sentence"]) for r in mams_train}
    val_keys   = {_dedup_key(r["sentence"]) for r in mams_val}
    test_keys  = {_dedup_key(r["sentence"]) for r in mams_test}

    ok = True
    for pair_name, set_a, set_b in [
        ("train ∩ val",  train_keys, val_keys),
        ("train ∩ test", train_keys, test_keys),
        ("val ∩ test",   val_keys,   test_keys),
    ]:
        overlap = set_a & set_b
        if overlap:
            print(f"  {pair_name} = {len(overlap)} câu — CÓ VẤN ĐỀ!")
            ok = False
        else:
            print(f"  {pair_name} = 0")

    # Polarity distribution
    for split_name, recs in [("train", mams_train), ("val", mams_val), ("test", mams_test)]:
        pol = Counter(a["polarity"] for r in recs for a in r["aspects"])
        total = sum(pol.values())
        if total:
            print(f"\n  Phân bố {split_name} ({total:,} aspects):")
            for p in ["positive", "negative", "neutral"]:
                c = pol.get(p, 0)
                print(f"    {p:>10}: {c:>5} ({c/total*100:.1f}%)")

    if not ok:
        print("\n[FAIL] Sanity check THẤT BẠI — kiểm tra lại data!")
        return

    print(f"\n{'─'*60}")
    print("Lưu JSON →")
    _save_json(mams_train, MAMS_SHARED_DIR / "restaurants_train_shared.json", "train")
    _save_json(mams_val,   MAMS_SHARED_DIR / "restaurants_val_shared.json",   "val")
    _save_json(mams_test,  MAMS_SHARED_DIR / "restaurants_test_shared.json",  "test")

    total = len(mams_train) + len(mams_val) + len(mams_test)
    print(f"\n✓ Bước 1 MAMS hoàn thành. {total:,} câu đã lưu vào {MAMS_SHARED_DIR}/")
    print("  → Chạy step2 --dataset mams để tokenize.")


# ══════════════════════════════════════════════════════════════════════════════
# BƯỚC 1 MERGED — Gộp SemEval 2014 + MAMS-ATSA → Unified Shared JSON
# ══════════════════════════════════════════════════════════════════════════════

def run_step1_merged():
    """
    Gop SemEval 2014 + MAMS-ATSA -> unified shared JSON.

    Quy tac:
      - Val   : chi SemEval 2014 (20% stratified tu train)
      - Train : 80% SemEval 2014 + MAMS train + MAMS val (gop chung)
      - Test  : 2 file rieng biet — KHONG gop chung
                  restaurants_test_shared.json      (SemEval 2014)
                  restaurants_test_mams_shared.json (MAMS)
      - SemEval uu tien khi trung text voi MAMS
      - Chong overlap: train/val khong co cau trung test hoac trung nhau

    Pipeline 6 buoc:
      1. Parse raw XML (SemEval 2014 train/test, MAMS train/val/test)
      2. Chia SemEval 2014 train -> 80/20 (stratified)
      3. Anti-leakage train/val vs ca 2 tap test
      4. Loai MAMS overlap voi SemEval (uu tien SemEval)
      5. Gop train, dedup noi bo, dam bao train & val = 0
      6. Sanity check + luu JSON
    """
    SHARED_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("MERGED -- SemEval 2014 + MAMS-ATSA -> unified shared data")
    print("  val  = SemEval 2014 only (20% stratified)")
    print("  train = 80% SemEval + MAMS train + MAMS val")
    print("  test  = 2 separate files (SemEval / MAMS)")
    print(f"Output: {SHARED_DIR}")
    print("=" * 70)

    # ---- 1. Parse raw XML ------------------------------------------------
    print(f"\n[1/6] Parse raw XML")

    all_2014_train = parse_xml_2014(TRAIN_XML_2014)
    test_2014 = parse_xml_2014(TEST_XML_2014)
    mams_train = parse_xml_2014(MAMS_TRAIN_XML)
    mams_val = parse_xml_2014(MAMS_VAL_XML)
    mams_test = parse_xml_2014(MAMS_TEST_XML)

    for label, recs in [
        ("SemEval2014 train", all_2014_train),
        ("SemEval2014 test",  test_2014),
        ("MAMS train",        mams_train),
        ("MAMS val",          mams_val),
        ("MAMS test",         mams_test),
    ]:
        n_asp = sum(len(r["aspects"]) for r in recs)
        print(f"  {label:20s}: {len(recs):>5,} sentences, {n_asp:>5,} aspects")

    for r in all_2014_train:
        r["source"] = "2014"
    for r in test_2014:
        r["source"] = "2014"
    for r in mams_train:
        r["source"] = "mams"
    for r in mams_val:
        r["source"] = "mams"
    for r in mams_test:
        r["source"] = "mams"

    # ---- 2. Split SemEval 2014 train -> 80/20 (stratified) ---------------
    print(f"\n[2/6] Split SemEval 2014 train -> 80/20 (stratified, seed={SEED})")

    strat_labels = [_polarity_label(r["aspects"]) for r in all_2014_train]
    train_se, val_se = train_test_split(
        all_2014_train,
        test_size=MERGED_VAL_RATIO,
        stratify=strat_labels,
        random_state=SEED,
    )
    print(f"  train_se: {len(train_se):,} | val_se: {len(val_se):,}")

    # ---- 3. Anti-leakage: loai train/val trung voi bat ky tap test nao ---
    print(f"\n[3/6] Anti-leakage: remove train/val overlap with both test sets")

    # Blacklist = tat ca text trong ca SemEval test va MAMS test
    test_blacklist = (
        {_dedup_key(r["sentence"]) for r in test_2014}
        | {_dedup_key(r["sentence"]) for r in mams_test}
    )
    print(f"  test blacklist (SemEval+MAMS): {len(test_blacklist):,} unique texts")

    for split_label, split_data in [
        ("train_se",   train_se),
        ("val_se",     val_se),
        ("mams_train", mams_train),
        ("mams_val",   mams_val),
    ]:
        n_before = len(split_data)
        split_data[:] = [r for r in split_data if _dedup_key(r["sentence"]) not in test_blacklist]
        n_removed = n_before - len(split_data)
        if n_removed:
            print(f"  {split_label}: removed {n_removed} test-overlap -> {len(split_data):,} left")

    # ---- 4. Loai MAMS overlap voi SemEval train+val (uu tien SemEval) ----
    print(f"\n[4/6] Remove MAMS overlap with SemEval (SemEval priority)")

    se_keys = (
        {_dedup_key(r["sentence"]) for r in train_se}
        | {_dedup_key(r["sentence"]) for r in val_se}
    )

    for split_label, split_data in [
        ("mams_train", mams_train),
        ("mams_val",   mams_val),
    ]:
        n_before = len(split_data)
        split_data[:] = [r for r in split_data if _dedup_key(r["sentence"]) not in se_keys]
        n_removed = n_before - len(split_data)
        if n_removed:
            print(f"  {split_label}: removed {n_removed} SemEval-overlap -> {len(split_data):,} left")

    # ---- 5. Gop train, dam bao train & val = 0, dedup noi bo -------------
    print(f"\n[5/6] Merge train + dedup")

    # Train = SemEval train + MAMS train + MAMS val
    final_train = train_se + mams_train + mams_val
    final_val = val_se          # chi SemEval 2014

    random.seed(SEED)
    random.shuffle(final_train)

    # Loai cac cau trong train trung val (val la chuan, khong doi)
    val_keys = {_dedup_key(r["sentence"]) for r in final_val}
    n_before = len(final_train)
    final_train = [r for r in final_train if _dedup_key(r["sentence"]) not in val_keys]
    n_removed_tv = n_before - len(final_train)
    if n_removed_tv:
        print(f"  train: removed {n_removed_tv} overlap with val")

    # Dedup noi bo tung split
    def _dedup_list(recs: list) -> list:
        seen: set = set()
        out = []
        for r in recs:
            k = _dedup_key(r["sentence"])
            if k not in seen:
                seen.add(k)
                out.append(r)
        return out

    final_train = _dedup_list(final_train)
    final_val   = _dedup_list(final_val)
    final_test_2014 = _dedup_list(test_2014)

    # Loai MAMS test trung SemEval test (SemEval uu tien)
    test2014_keys = {_dedup_key(r["sentence"]) for r in final_test_2014}
    n_before_mt = len(mams_test)
    mams_test = [r for r in mams_test if _dedup_key(r["sentence"]) not in test2014_keys]
    n_removed_mt = n_before_mt - len(mams_test)
    if n_removed_mt:
        print(f"  test_mams: removed {n_removed_mt} overlap with test_2014")
    final_test_mams = _dedup_list(mams_test)

    # Source breakdown
    for split_name, recs in [
        ("train",      final_train),
        ("val",        final_val),
        ("test_2014",  final_test_2014),
        ("test_mams",  final_test_mams),
    ]:
        n_2014_s = sum(1 for r in recs if r.get("source") == "2014")
        n_mams_s = sum(1 for r in recs if r.get("source") == "mams")
        print(f"  {split_name:<12}: {len(recs):>6,} sentences "
              f"(2014: {n_2014_s:,} + MAMS: {n_mams_s:,})")

    # ---- 6. Sanity check + save JSON -------------------------------------
    print(f"\n[6/6] Sanity check")

    train_keys_set  = {_dedup_key(r["sentence"]) for r in final_train}
    val_keys_set    = {_dedup_key(r["sentence"]) for r in final_val}
    test14_keys_set = {_dedup_key(r["sentence"]) for r in final_test_2014}
    testm_keys_set  = {_dedup_key(r["sentence"]) for r in final_test_mams}

    ok = True
    for pair_name, set_a, set_b in [
        ("train & val",       train_keys_set, val_keys_set),
        ("train & test_2014", train_keys_set, test14_keys_set),
        ("train & test_mams", train_keys_set, testm_keys_set),
        ("val   & test_2014", val_keys_set,   test14_keys_set),
        ("val   & test_mams", val_keys_set,   testm_keys_set),
        ("test_2014 & test_mams", test14_keys_set, testm_keys_set),
    ]:
        overlap = set_a & set_b
        if overlap:
            print(f"  {pair_name} = {len(overlap)} sentences -- LEAK!")
            ok = False
        else:
            print(f"  {pair_name} = 0")

    for split_name, recs in [
        ("train", final_train), ("val", final_val),
        ("test_2014", final_test_2014), ("test_mams", final_test_mams),
    ]:
        unique_count = len({_dedup_key(r["sentence"]) for r in recs})
        if unique_count < len(recs):
            print(f"  {split_name} internal duplicates: {len(recs) - unique_count} -- ISSUE!")
            ok = False
        else:
            print(f"  {split_name} no internal duplicates")

    for split_name, recs in [
        ("train", final_train), ("val", final_val),
        ("test_2014", final_test_2014), ("test_mams", final_test_mams),
    ]:
        pol = Counter(a["polarity"] for r in recs for a in r["aspects"])
        total = sum(pol.values())
        if total:
            print(f"\n  {split_name} polarity ({total:,} aspects):")
            for p in ["positive", "negative", "neutral"]:
                c = pol.get(p, 0)
                print(f"    {p:>10}: {c:>5} ({c / total * 100:.1f}%)")

    if not ok:
        print("\n[FAIL] Sanity check FAILED!")
        return

    print(f"\n{'-' * 60}")
    print("Save JSON ->")
    _save_json(final_train,      SHARED_DIR / "restaurants_train_shared.json",      "train")
    _save_json(final_val,        SHARED_DIR / "restaurants_val_shared.json",        "val")
    _save_json(final_test_2014,  SHARED_DIR / "restaurants_test_shared.json",       "test_2014")
    _save_json(final_test_mams,  SHARED_DIR / "restaurants_test_mams_shared.json",  "test_mams")

    total = len(final_train) + len(final_val) + len(final_test_2014) + len(final_test_mams)
    print(f"\nMERGED done. {total:,} sentences saved to {SHARED_DIR}/")


# ══════════════════════════════════════════════════════════════════════════════
# BƯỚC 1 POOLED — Gộp TẤT CẢ dữ liệu SemEval 2014 + MAMS → chia lại 9/1/1
# ══════════════════════════════════════════════════════════════════════════════

def run_step1_pooled():
    """
    Gộp TẤT CẢ splits (train + val + test) của SemEval 2014 + MAMS-ATSA,
    sau đó chia lại theo tỉ lệ 9:1:1 (train:val:test) có stratified.

    Pipeline:
      1. Parse tất cả raw XML (SemEval 2014 train+test, MAMS train+val+test)
      2. Gán source, gộp thành 1 pool duy nhất
      3. Dedup theo text (case-insensitive), giữ bản đầu tiên
      4. Stratified split: 9/11 train | 1/11 val | 1/11 test
      5. Sanity check + lưu JSON
    """
    SHARED_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("POOLED -- ALL splits (SemEval 2014 + MAMS) -> re-split 9/1/1")
    print(f"Output: {SHARED_DIR}")
    print("=" * 70)

    # ---- 1. Parse all raw XML --------------------------------------------
    print(f"\n[1/5] Parse raw XML")

    se2014_train = parse_xml_2014(TRAIN_XML_2014)
    se2014_test  = parse_xml_2014(TEST_XML_2014)
    mams_train   = parse_xml_2014(MAMS_TRAIN_XML)
    mams_val     = parse_xml_2014(MAMS_VAL_XML)
    mams_test    = parse_xml_2014(MAMS_TEST_XML)

    for label, recs in [
        ("SemEval2014 train", se2014_train),
        ("SemEval2014 test",  se2014_test),
        ("MAMS train",        mams_train),
        ("MAMS val",          mams_val),
        ("MAMS test",         mams_test),
    ]:
        n_asp = sum(len(r["aspects"]) for r in recs)
        print(f"  {label:20s}: {len(recs):>5,} sentences, {n_asp:>5,} aspects")

    for r in se2014_train:
        r["source"] = "2014"
    for r in se2014_test:
        r["source"] = "2014"
    for r in mams_train:
        r["source"] = "mams"
    for r in mams_val:
        r["source"] = "mams"
    for r in mams_test:
        r["source"] = "mams"

    # ---- 2. Merge into 1 pool --------------------------------------------
    print(f"\n[2/5] Merge all into 1 pool")
    pool = se2014_train + se2014_test + mams_train + mams_val + mams_test
    print(f"  Pool raw: {len(pool):,} sentences")

    # ---- 3. Dedup by text (case-insensitive) ----------------------------
    print(f"\n[3/5] Dedup by text (case-insensitive)")
    seen: set = set()
    deduped = []
    for r in pool:
        key = _dedup_key(r["sentence"])
        if key not in seen:
            seen.add(key)
            deduped.append(r)

    n_removed = len(pool) - len(deduped)
    if n_removed:
        print(f"  Removed {n_removed:,} duplicates -> {len(deduped):,} sentences")
    else:
        print(f"  No duplicates -> {len(deduped):,} sentences")

    random.seed(SEED)
    random.shuffle(deduped)

    # ---- 4. Stratified split 9/11 : 1/11 : 1/11 -------------------------
    print(f"\n[4/5] Stratified split 9:1:1 (train/val/test)")

    strat_labels = [_polarity_label(r["aspects"]) for r in deduped]

    # Bước 4a: tách 9/11 train vs 2/11 temp (val+test)
    # test_size = 2/11
    train_pool, temp_pool, _, temp_strat = train_test_split(
        deduped,
        strat_labels,
        test_size=2 / 11,
        stratify=strat_labels,
        random_state=SEED,
    )

    # Bước 4b: chia đều temp thành val và test (1:1)
    final_val, final_test = train_test_split(
        temp_pool,
        test_size=0.5,
        stratify=temp_strat,
        random_state=SEED,
    )

    final_train = train_pool

    for split_name, recs in [
        ("train", final_train), ("val", final_val), ("test", final_test)
    ]:
        n_2014_s = sum(1 for r in recs if r.get("source") == "2014")
        n_mams_s = sum(1 for r in recs if r.get("source") == "mams")
        n_asp = sum(len(r["aspects"]) for r in recs)
        print(f"  {split_name:<6}: {len(recs):>5,} sentences, {n_asp:>5,} aspects "
              f"(2014: {n_2014_s:,} | MAMS: {n_mams_s:,})")

    total = len(final_train) + len(final_val) + len(final_test)
    pct_train = len(final_train) / total * 100
    pct_val   = len(final_val)   / total * 100
    pct_test  = len(final_test)  / total * 100
    print(f"\n  Actual ratio: train={pct_train:.1f}%  val={pct_val:.1f}%  test={pct_test:.1f}%")

    # ---- 5. Sanity check + save JSON ------------------------------------
    print(f"\n[5/5] Sanity check")

    train_keys = {_dedup_key(r["sentence"]) for r in final_train}
    val_keys   = {_dedup_key(r["sentence"]) for r in final_val}
    test_keys  = {_dedup_key(r["sentence"]) for r in final_test}

    ok = True
    for pair_name, set_a, set_b in [
        ("train & val",  train_keys, val_keys),
        ("train & test", train_keys, test_keys),
        ("val   & test", val_keys,   test_keys),
    ]:
        overlap = set_a & set_b
        if overlap:
            print(f"  {pair_name} = {len(overlap)} sentences -- LEAK!")
            ok = False
        else:
            print(f"  {pair_name} = 0")

    for split_name, recs in [("train", final_train), ("val", final_val), ("test", final_test)]:
        unique_count = len({_dedup_key(r["sentence"]) for r in recs})
        if unique_count < len(recs):
            print(f"  {split_name} internal duplicates: {len(recs) - unique_count} -- ISSUE!")
            ok = False
        else:
            print(f"  {split_name} no internal duplicates")

    for split_name, recs in [("train", final_train), ("val", final_val), ("test", final_test)]:
        pol = Counter(a["polarity"] for r in recs for a in r["aspects"])
        total_asp = sum(pol.values())
        if total_asp:
            print(f"\n  {split_name} polarity ({total_asp:,} aspects):")
            for p in ["positive", "negative", "neutral"]:
                c = pol.get(p, 0)
                print(f"    {p:>10}: {c:>5} ({c / total_asp * 100:.1f}%)")

    if not ok:
        print("\n[FAIL] Sanity check FAILED!")
        return

    print(f"\n{'-' * 60}")
    print("Save JSON ->")
    _save_json(final_train, SHARED_DIR / "restaurants_train_shared.json", "train")
    _save_json(final_val,   SHARED_DIR / "restaurants_val_shared.json",   "val")
    _save_json(final_test,  SHARED_DIR / "restaurants_test_shared.json",  "test")

    total_saved = len(final_train) + len(final_val) + len(final_test)
    print(f"\nPOOLED done. {total_saved:,} sentences saved to {SHARED_DIR}/")
    print(f"  train={len(final_train):,} | val={len(final_val):,} | test={len(final_test):,}")


# ══════════════════════════════════════════════════════════════════════════════
# BƯỚC 2 — Đọc shared JSON → Tokenize → BIO align → Lưu CSV
# ══════════════════════════════════════════════════════════════════════════════

def sentence_to_bio_wordpiece(
    sentence: str, aspects: list[dict], tokenizer
) -> tuple[list[str], list[int]]:
    """
    Tạo BIO labels trên subword tokens (content only, không có [CLS]/[SEP]).
    UnifiedTransformerDataset sẽ thêm [CLS]/[SEP] khi build input_ids.
    """
    encoding = tokenizer(
        sentence,
        return_offsets_mapping=True,
        add_special_tokens=False,
    )
    offsets   = encoding["offset_mapping"]
    token_ids = encoding["input_ids"]

    aspect_ranges = sorted(
        [(asp["from"], asp["to"], asp["polarity"]) for asp in aspects],
        key=lambda x: x[0],
    )

    def find_aspect(char_start: int, char_end: int):
        for a_start, a_end, pol in aspect_ranges:
            if char_start < a_end and char_end > a_start:
                return a_start, pol
        return None

    tokens:     list[str] = []
    bio_labels: list[int] = []

    for i in range(len(offsets)):
        c_start, c_end = offsets[i]
        token_str = tokenizer.convert_ids_to_tokens(token_ids[i])
        tokens.append(token_str)

        if c_start == c_end:
            bio_labels.append(LABEL2ID["O"])
            continue

        result = find_aspect(c_start, c_end)
        if result is not None:
            a_start, pol = result
            suffix = POLARITY_SUFFIX[pol]
            # B nếu aspect_start nằm trong span của token này
            # (xử lý cả trường hợp c_start==a_start lẫn SentencePiece
            #  có leading-space làm c_start < a_start)
            if c_start <= a_start < c_end:
                bio_labels.append(LABEL2ID[f"B-{suffix}"])
            else:
                bio_labels.append(LABEL2ID[f"I-{suffix}"])
        else:
            bio_labels.append(LABEL2ID["O"])

    return tokens, bio_labels


def sentence_to_bio_word(
    sentence: str, aspects: list[dict]
) -> tuple[list[str], list[int]]:
    """Tạo BIO labels trên word-level tokens, dấu câu tách riêng (tránh aspect dính dấu câu)."""
    token_spans = tokenize_words_punct_separate(sentence)

    aspect_ranges = sorted(
        [(asp["from"], asp["to"], asp["polarity"]) for asp in aspects],
        key=lambda x: x[0],
    )

    def find_aspect(char_start: int, char_end: int):
        # Overlap check: bắt aspect kể cả khi word boundary
        # không khớp chính xác với aspect boundary
        for a_start, a_end, pol in aspect_ranges:
            if char_start < a_end and char_end > a_start:
                return a_start, pol
        return None

    tokens:     list[str] = []
    bio_labels: list[int] = []

    for word, c_start, c_end in token_spans:
        tokens.append(word)

        result = find_aspect(c_start, c_end)
        if result is not None:
            a_start, pol = result
            suffix = POLARITY_SUFFIX[pol]
            # B nếu word bắt đầu tại hoặc trước aspect_start
            if c_start <= a_start:
                bio_labels.append(LABEL2ID[f"B-{suffix}"])
            else:
                bio_labels.append(LABEL2ID[f"I-{suffix}"])
        else:
            bio_labels.append(LABEL2ID["O"])

    return tokens, bio_labels


def run_step2(
    tokenizer_type: str = "wordpiece",
    pretrained_model: str = "microsoft/deberta-v3-base",
    model_dir_name: str = "DeBERTa",
    shared_dir: Path = None,
    base_out_dir: Path = None,
):
    """
    BƯỚC 2: Đọc shared JSON → tokenize theo model → lưu CSV.

    Đọc CHÍNH XÁC cùng file JSON từ Bước 1 → đảm bảo 2 model dùng cùng data.
    shared_dir: thư mục chứa *_shared.json (mặc định SHARED_DIR)
    base_out_dir: thư mục gốc chứa DeBERTa/Bi-LSTM subdir (mặc định OUTPUT_DIR)
    """
    if shared_dir is None:
        shared_dir = SHARED_DIR
    if base_out_dir is None:
        base_out_dir = OUTPUT_DIR

    base_out_dir.mkdir(parents=True, exist_ok=True)
    model_out_dir = base_out_dir / model_dir_name
    model_out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"BƯỚC 2 — Tokenize + BIO alignment (tokenizer={tokenizer_type})")
    print(f"Input : {shared_dir}")
    print(f"Output: {model_out_dir}")
    print(f"Labels: {list(LABEL2ID.keys())}")
    print("=" * 60)

    tokenizer = None
    if tokenizer_type == "wordpiece":
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(pretrained_model)
        print(f"Loaded tokenizer: {pretrained_model}")

    splits = ["train", "val", "test"]
    # Thêm test16 nếu file tồn tại
    if (shared_dir / "restaurants_test16_shared.json").exists():
        splits.append("test16")

    for split_name in splits:
        json_path = shared_dir / f"restaurants_{split_name}_shared.json"
        if not json_path.exists():
            print(f"  [ERROR] Không tìm thấy {json_path}")
            print(f"  → Chạy step1 trước!")
            return

        with open(json_path, "r", encoding="utf-8") as f:
            records = json.load(f)

        # Tokenize + BIO align
        rows = []
        for idx, rec in enumerate(records, start=1):
            if tokenizer_type == "wordpiece":
                tokens, bio_labels = sentence_to_bio_wordpiece(
                    rec["sentence"], rec["aspects"], tokenizer
                )
            else:
                tokens, bio_labels = sentence_to_bio_word(
                    rec["sentence"], rec["aspects"]
                )

            rows.append({
                "sentence_id": rec["sentence_id"],
                "sample_id":   f"res_{split_name}_{idx:04d}",
                "sentence":    rec["sentence"],
                "tokens":      json.dumps(tokens),
                "bio_labels":  json.dumps(bio_labels),
            })

        df = pd.DataFrame(rows)
        out_path = model_out_dir / f"restaurants_{split_name}_unified_{tokenizer_type}.csv"
        df.to_csv(out_path, index=False, encoding="utf-8")

        # Thống kê
        label_counts = {name: 0 for name in LABEL2ID}
        n_asp = 0
        for r in df["bio_labels"]:
            labels = json.loads(r)
            has = False
            for lab in labels:
                label_counts[ID2LABEL[lab]] += 1
                if lab != 0:
                    has = True
            if has:
                n_asp += 1

        print(f"\n  [{split_name}] {len(df):,} câu ({n_asp:,} có aspect) → {out_path}")
        for name, count in label_counts.items():
            if count > 0:
                print(f"    {name:6s}: {count:,}")

    print(f"\n✓ Bước 2 hoàn thành ({tokenizer_type}).")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Preprocess SemEval 2014+2016 / MAMS-ATSA cho Unified Sequence Labeling"
    )
    parser.add_argument(
        "step",
        choices=["step1", "step2", "all"],
        help="step1: tạo shared JSON | step2: tokenize → CSV | all: cả 2",
    )
    parser.add_argument(
        "--dataset",
        choices=["semeval", "mams", "merged", "pooled", "se_mams_all"],
        default="semeval",
        help=(
            "Dataset: "
            "'semeval' (2014+2016) | "
            "'mams' (MAMS-ATSA) | "
            "'merged' (SemEval train+MAMS train+val, val/test=SemEval) | "
            "'pooled' (all splits 2014+MAMS, chia 9/1/1) | "
            "'se_mams_all' (val/test=SemEval 2014, train=SemEval+ALL MAMS train+val+test)"
        ),
    )
    parser.add_argument(
        "--tokenizer_type",
        choices=["word", "wordpiece"],
        default="wordpiece",
        help="Loại tokenizer cho step2: 'word' (BiLSTM) hoặc 'wordpiece' (DeBERTa)",
    )
    parser.add_argument(
        "--pretrained_model",
        default="microsoft/deberta-v3-base",
        help="Model HuggingFace cho subword tokenizer (mặc định: DeBERTa-v3-base)",
    )
    parser.add_argument(
        "--model_dir_name",
        default="DeBERTa",
        help="Tên thư mục con để lưu CSV (vd: 'DeBERTa', 'Bi-LSTM')",
    )
    parser.add_argument(
        "--only-2014",
        action="store_true",
        default=False,
        help="Chỉ dùng SemEval 2014, bỏ qua gộp 2016 (steps 3-7) — chỉ áp dụng khi --dataset semeval",
    )
    args = parser.parse_args()

    is_mams        = (args.dataset == "mams")
    is_merged      = (args.dataset == "merged")
    is_pooled      = (args.dataset == "pooled")
    is_se_mams_all = (args.dataset == "se_mams_all")

    if args.step in ("step1", "all"):
        if is_pooled:
            run_step1_pooled()
        elif is_merged:
            run_step1_merged()
        elif is_se_mams_all:
            run_step1_se_mams_all()
        elif is_mams:
            run_step1_mams()
        else:
            run_step1(only_2014=args.only_2014)

    if args.step in ("step2", "all"):
        shared = MAMS_SHARED_DIR if is_mams else SHARED_DIR
        base_out = OUTPUT_DIR / "MAMS" if is_mams else OUTPUT_DIR
        run_step2(
            tokenizer_type=args.tokenizer_type,
            pretrained_model=args.pretrained_model,
            model_dir_name=args.model_dir_name,
            shared_dir=shared,
            base_out_dir=base_out,
        )


if __name__ == "__main__":
    main()
