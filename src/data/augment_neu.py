"""
Augmentation: tăng cường NEU samples trong train set (shared JSON level).

Chiến lược chính : Back-Translation (EN → FR → EN) dùng Helsinki-NLP/MarianMT.
Fallback          : Synonym Replacement (NLTK WordNet) khi BT thất bại align.

Pipeline:
  1. Lấy tất cả records có ít nhất 1 neutral aspect.
  2. Dịch câu EN → FR (Helsinki-NLP/opus-mt-en-fr) rồi FR → EN theo batch.
  3. Re-align aspect spans trong câu mới bằng substring search (exact → relative pos).
     - Thành công → tạo BT record.
     - Thất bại   → fallback synonym replacement, hoặc drop nếu --no_fallback.
  4. Shuffle + merge, ghi lại shared JSON.

Re-alignment:
  - aspect_text = orig_sentence[from:to]  (vd "food", "service", "staff")
  - Tìm aspect_text (case-insensitive) trong câu BT.
  - Nhiều match → chọn vị trí có relative position gần nhất với gốc.
  - Không tìm được → fallback / drop.

Cach chay:
    python src/data/augment_neu.py                          # auto-balance voi POS, BT+fallback
    python src/data/augment_neu.py --polarity neg           # aug NEG, auto-balance
    python src/data/augment_neu.py --target_ratio 2.0       # ratio co dinh (tat auto-balance)
    python src/data/augment_neu.py --no_auto_balance        # dung ratio mac dinh (NEU=2.18, NEG=2.26)
    python src/data/augment_neu.py --lang de                # dung tieng Duc thay Phap
    python src/data/augment_neu.py --no_fallback            # chi BT, drop neu fail
    python src/data/augment_neu.py --method synonym         # chi Synonym Replacement (khong can GPU/model)
    python src/data/augment_neu.py --method both            # BT + Synonym combined (da dang nhat)
    python src/data/augment_neu.py --dry_run                # chay thu, khong ghi file

Input/Output (mac dinh local):
  Input : data/processed/unified/shared/restaurants_train_shared.json
  Output: ghi de file tren
  Backup: restaurants_train_shared_pre_aug.json cung thu muc

Kaggle (env):
  AUG_INPUT_JSON  : duong dan file JSON nguon (dataset, read-only)
  AUG_OUTPUT_DIR  : thu muc ghi ket qua (working); tao restaurants_train_shared.json + backup

Sau khi chạy, tạo lại CSV:
    python src/data/preprocess_unified.py step2 \\
        --tokenizer_type wordpiece \\
        --pretrained_model microsoft/deberta-v3-base \\
        --model_dir_name DeBERTa

    python src/data/preprocess_unified.py step2 \\
        --tokenizer_type word --model_dir_name Bi-LSTM
"""

import argparse
import json
import os
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

_project_root = os.environ.get("PROJECT_ROOT", ".")
_unified_out  = os.environ.get("UNIFIED_OUT_DIR", "data/processed/unified")

SHARED_DIR = Path(_project_root) / _unified_out / "shared"
TRAIN_JSON = SHARED_DIR / "restaurants_train_shared.json"

# Kaggle: input tu dataset (read-only), output o working
_aug_input = os.environ.get("AUG_INPUT_JSON")
_aug_output_dir = os.environ.get("AUG_OUTPUT_DIR")
SOURCE_JSON = Path(_aug_input) if _aug_input else TRAIN_JSON
WORKING_JSON = (Path(_aug_output_dir) / "restaurants_train_shared.json") if _aug_output_dir else TRAIN_JSON

# ─────────────────────────────────────────────────────────────────────────────
# Supported pivot languages → MarianMT model names
# ─────────────────────────────────────────────────────────────────────────────

MARIAN_MODELS: dict[str, tuple[str, str]] = {
    "fr": ("Helsinki-NLP/opus-mt-en-fr", "Helsinki-NLP/opus-mt-fr-en"),
    "de": ("Helsinki-NLP/opus-mt-en-de", "Helsinki-NLP/opus-mt-de-en"),
    "es": ("Helsinki-NLP/opus-mt-en-es", "Helsinki-NLP/opus-mt-es-en"),
    "zh": ("Helsinki-NLP/opus-mt-en-zh", "Helsinki-NLP/opus-mt-zh-en"),
    "ru": ("Helsinki-NLP/opus-mt-en-ru", "Helsinki-NLP/opus-mt-ru-en"),
}

# ─────────────────────────────────────────────────────────────────────────────
# Stop words — dùng cho synonym replacement fallback
# ─────────────────────────────────────────────────────────────────────────────

STOP_WORDS = {
    "a", "an", "the", "is", "was", "are", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare",
    "i", "me", "my", "we", "our", "you", "your", "he", "his", "she", "her",
    "it", "its", "they", "their", "this", "that", "these", "those",
    "and", "but", "or", "nor", "for", "yet", "so", "if", "as", "at",
    "by", "to", "in", "of", "on", "with", "from", "up", "out", "not",
    "no", "very", "just", "also", "than", "then", "there", "here",
    "i've", "i'm", "i'll", "i'd", "it's", "we've", "we're", "they're",
    "wasn't", "isn't", "aren't", "weren't", "don't", "didn't", "doesn't",
}


# ══════════════════════════════════════════════════════════════════════════════
#  Back-Translation Engine (MarianMT)
# ══════════════════════════════════════════════════════════════════════════════

class BackTranslator:
    """Helsinki-NLP MarianMT back-translator: EN → pivot → EN."""

    def __init__(self, lang: str = "fr", device: str | None = None):
        import torch
        from transformers import MarianMTModel, MarianTokenizer

        if lang not in MARIAN_MODELS:
            raise ValueError(
                f"Unsupported pivot language '{lang}'. "
                f"Choose from: {list(MARIAN_MODELS.keys())}"
            )

        self.lang = lang
        fwd_name, bwd_name = MARIAN_MODELS[lang]

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  [BT] Loading MarianMT models (pivot={lang}, device={self.device}) ...")

        self.tok_fwd   = MarianTokenizer.from_pretrained(fwd_name)
        self.model_fwd = MarianMTModel.from_pretrained(fwd_name).to(self.device).eval()

        self.tok_bwd   = MarianTokenizer.from_pretrained(bwd_name)
        self.model_bwd = MarianMTModel.from_pretrained(bwd_name).to(self.device).eval()

        self._torch = torch
        self._torch = torch
        print(f"  [BT] Models loaded ✓")

    # ── internal batch translate ────────────────────────────────────────────
    def _translate_batch(
        self,
        texts: list[str],
        tokenizer,
        model,
        batch_size: int = 32,
    ) -> list[str]:
        """Translate a list of texts in mini-batches."""
        results: list[str] = []
        with self._torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                encoded = tokenizer(
                    batch, return_tensors="pt", padding=True, truncation=True,
                    max_length=512,
                ).to(self.device)
                gen_ids = model.generate(**encoded, num_beams=4, max_length=512)
                decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
                results.extend(decoded)
        return results

    # ── public API ──────────────────────────────────────────────────────────
    def back_translate(
        self, sentences: list[str], batch_size: int = 32
    ) -> list[str]:
        """EN → pivot → EN for a list of sentences."""
        pivoted = self._translate_batch(
            sentences, self.tok_fwd, self.model_fwd, batch_size
        )
        back = self._translate_batch(
            pivoted, self.tok_bwd, self.model_bwd, batch_size
        )
        return back


# ══════════════════════════════════════════════════════════════════════════════
#  Aspect Re-alignment
# ══════════════════════════════════════════════════════════════════════════════

def _realign_aspects(
    orig_sentence: str,
    bt_sentence: str,
    aspects: list[dict],
) -> list[dict] | None:
    """
    Tìm lại vị trí aspect_text trong câu BT.

    Returns:
        list[dict] mới với from/to đã cập nhật, hoặc None nếu bất kỳ
        aspect nào không tìm được.
    """
    new_aspects: list[dict] = []
    orig_len = len(orig_sentence) or 1  # tránh div-by-zero

    for asp in aspects:
        aspect_text = orig_sentence[asp["from"]:asp["to"]]
        if not aspect_text:
            return None  # aspect rỗng → bỏ

        # Tìm tất cả vị trí match (case-insensitive) trong câu BT
        pattern = re.escape(aspect_text)
        matches = list(re.finditer(pattern, bt_sentence, flags=re.IGNORECASE))

        if not matches:
            return None  # không align được → toàn bộ record fail

        # Chọn match có relative position gần nhất
        orig_rel = asp["from"] / orig_len
        bt_len   = len(bt_sentence) or 1

        best_match = min(
            matches,
            key=lambda m: abs(m.start() / bt_len - orig_rel),
        )

        new_aspects.append({
            "from":     best_match.start(),
            "to":       best_match.end(),
            "polarity": asp["polarity"],
        })

    # Kiem tra overlapping spans: 2 aspects khac nhau map vao cung vi tri
    for i in range(len(new_aspects)):
        for j in range(i + 1, len(new_aspects)):
            a, b = new_aspects[i], new_aspects[j]
            if a["from"] < b["to"] and b["from"] < a["to"]:
                return None

    return new_aspects


# ══════════════════════════════════════════════════════════════════════════════
#  NLTK WordNet helpers (fallback)
# ══════════════════════════════════════════════════════════════════════════════

def _ensure_nltk():
    """Download wordnet + omw-1.4 nếu chưa có."""
    import sys, types

    # Stub nltk.collocations nếu chưa tồn tại — tránh ImportError khi
    # nltk.text cố import BigramCollocationFinder trên một số Python versions.
    if "nltk.collocations" not in sys.modules:
        stub = types.ModuleType("nltk.collocations")
        stub.BigramCollocationFinder = None
        stub.TrigramCollocationFinder = None
        sys.modules["nltk.collocations"] = stub

    import nltk.data
    import nltk.downloader

    for resource, resource_type in [
        ("wordnet",  "corpora"),
        ("omw-1.4",  "corpora"),
    ]:
        try:
            nltk.data.find(f"{resource_type}/{resource}")
        except LookupError:
            print(f"  [NLTK] Downloading {resource} ...")
            nltk.downloader.download(resource, quiet=True)


_synonym_cache: dict[str, list[str]] = {}
_wordnet = None


def _load_wordnet():
    global _wordnet
    if _wordnet is not None:
        return _wordnet

    import sys, types
    if "nltk.collocations" not in sys.modules:
        sys.modules["nltk.collocations"] = types.ModuleType("nltk.collocations")

    from nltk.corpus import wordnet
    _wordnet = wordnet
    return _wordnet


def get_synonyms(word: str) -> list[str]:
    wordnet = _load_wordnet()
    syns: set[str] = set()
    for synset in wordnet.synsets(word):
        for lemma in synset.lemmas():
            name = lemma.name().replace("_", " ").lower()
            if " " not in name and name != word and name.isalpha():
                syns.add(name)
    return list(syns)


def get_synonym(word: str, rng: random.Random) -> str | None:
    if word not in _synonym_cache:
        _synonym_cache[word] = get_synonyms(word)
    syns = _synonym_cache[word]
    return rng.choice(syns) if syns else None


# ─────────────────────────────────────────────────────────────────────────────
# Fallback: augment bằng synonym replacement
# ─────────────────────────────────────────────────────────────────────────────

def augment_record_synonym(
    record: dict,
    aug_rate: float,
    rng: random.Random,
    aug_id: int,
) -> dict | None:
    """
    Tạo 1 augmented bản sao bằng synonym replacement (fallback khi BT fail).
    """
    sentence = record["sentence"]
    aspects  = record["aspects"]

    word_spans = [
        (m.group(), m.start(), m.end())
        for m in re.finditer(r"\S+", sentence)
    ]

    replacements: list[tuple[int, int]] = []
    new_parts:    list[str]             = []
    prev_end = 0

    for word, ws, we in word_spans:
        new_parts.append(sentence[prev_end:ws])

        in_aspect = any(ws < asp["to"] and we > asp["from"] for asp in aspects)

        replaced = False
        if (
            not in_aspect
            and word.lower() not in STOP_WORDS
            and word.isalpha()
            and len(word) > 2
            and rng.random() < aug_rate
        ):
            synonym = get_synonym(word.lower(), rng)
            if synonym and synonym != word.lower():
                delta = len(synonym) - len(word)
                replacements.append((we, delta))
                new_parts.append(synonym)
                replaced = True

        if not replaced:
            new_parts.append(word)

        prev_end = we

    new_parts.append(sentence[prev_end:])
    new_sentence = "".join(new_parts)

    if not replacements:
        return None

    new_aspects = []
    for asp in aspects:
        cum_delta = sum(d for pos, d in replacements if pos <= asp["from"])
        new_aspects.append({
            "from":     asp["from"] + cum_delta,
            "to":       asp["to"]   + cum_delta,
            "polarity": asp["polarity"],
        })

    return {
        "sentence_id": f"{record['sentence_id']}_aug{aug_id}",
        "sentence":    new_sentence,
        "aspects":     new_aspects,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Stats helpers
# ─────────────────────────────────────────────────────────────────────────────

def count_spans_by_polarity(records: list[dict]) -> Counter:
    return Counter(a["polarity"] for r in records for a in r["aspects"])


def count_neu_spans(records: list[dict]) -> int:
    return sum(1 for r in records for a in r["aspects"] if a["polarity"] == "neutral")


def count_spans_for_polarity(records: list[dict], polarity: str) -> int:
    return sum(1 for r in records for a in r["aspects"] if a["polarity"] == polarity)


# Polarity name → JSON polarity value mapping
POLARITY_MAP = {
    "neu": "neutral",
    "neg": "negative",
    "pos": "positive",
}


def suggest_class_weights(
    records: list[dict],
    max_weight: float = 10.0,
    label_order: list[str] | None = None,
) -> dict[str, float]:
    """
    Ước lượng số BIO tokens (O / B-X / I-X) từ span character offsets
    và tính class weights theo công thức:
        w_c = n_total / (n_classes * n_c),  cap max_weight

    Labels (mặc định):  O  B-POS  I-POS  B-NEG  I-NEG  B-NEU  I-NEU

    Returns dict label → weight, và in gợi ý cập nhật YAML.
    """
    if label_order is None:
        label_order = ["O", "B-POS", "I-POS", "B-NEG", "I-NEG", "B-NEU", "I-NEU"]

    pol_to_bio = {
        "positive": ("B-POS", "I-POS"),
        "negative": ("B-NEG", "I-NEG"),
        "neutral":  ("B-NEU", "I-NEU"),
    }

    counts: dict[str, int] = {label: 0 for label in label_order}

    for rec in records:
        sentence = rec["sentence"]
        total_tokens = len(sentence.split())

        aspect_tokens = 0
        for asp in rec.get("aspects", []):
            pol   = asp["polarity"]
            span  = sentence[asp["from"]:asp["to"]]
            n_tok = max(1, len(span.split()))

            b_label, i_label = pol_to_bio.get(pol, (None, None))
            if b_label is None:
                continue

            counts[b_label] += 1
            counts[i_label] += max(0, n_tok - 1)
            aspect_tokens   += n_tok

        counts["O"] += max(0, total_tokens - aspect_tokens)

    n_classes = len(label_order)
    n_total   = sum(counts.values())

    weights: dict[str, float] = {}
    for label in label_order:
        n_c = counts[label]
        if n_c == 0:
            weights[label] = max_weight
        else:
            weights[label] = min(max_weight, n_total / (n_classes * n_c))

    print("\n[Class Weights] Ước lượng từ distribution sau aug:")
    print(f"  {'Label':8s} {'Count':>10s}   {'Weight':>6s}")
    print(f"  {'-'*30}")
    for label in label_order:
        print(f"  {label:8s} {counts[label]:>10,}   {weights[label]:>6.2f}")

    w_list = [round(weights[l], 2) for l in label_order]
    print(f"\n  → Cập nhật trong YAML config:")
    print(f"    # thứ tự: {' '.join(label_order)}")
    print(f"    class_weights: {w_list}")
    print("  (Lưu ý: use_focal_loss=true → weights đóng vai trò auxiliary,")
    print("   nếu NEG/NEU vẫn còn yếu hãy giữ class_weights như cũ hoặc tăng focal_gamma.)")

    return weights


def analyze_sentence_types(before: list[dict], after: list[dict] | None = None):
    """
    Phân tích thành phần câu theo cấu trúc aspect:

      Type A — 1 aspect (bất kỳ polarity)
      Type B — nhiều aspects, cùng 1 sắc thái   (pure-multi)
      Type C — nhiều aspects, nhiều sắc thái     (mixed-multi)

    Với mỗi type, in:
      - Số câu tuyệt đối + tỷ lệ % trong toàn bộ dataset
      - Nếu `after` được cung cấp: hiển thị Ratio Before→After

    Giúp phát hiện bias: nếu Type A tăng đột biến sau aug →
    model sẽ thiên về câu "dễ" (1 aspect), kém trên multi-aspect.
    """
    def _classify(records):
        counts = {"A": 0, "B": 0, "C": 0}
        a_pol: Counter = Counter()
        for r in records:
            aspects = r.get("aspects", [])
            if not aspects:
                continue
            n = len(aspects)
            pols = {a["polarity"] for a in aspects}
            if n == 1:
                counts["A"] += 1
                a_pol[aspects[0]["polarity"]] += 1
            elif len(pols) == 1:
                counts["B"] += 1
            else:
                counts["C"] += 1
        return counts, a_pol

    def _pct(n, total):
        return f"{100*n/total:.1f}%" if total else "—"

    b_counts, b_a_pol = _classify(before)
    b_total = sum(b_counts.values())

    if after is not None:
        a_counts, a_a_pol = _classify(after)
        a_total = sum(a_counts.values())
    else:
        a_counts = a_a_pol = None
        a_total = None

    TYPE_LABELS = {
        "A": "1 aspect            ",
        "B": "multi, 1 sắc thái   ",
        "C": "multi, mixed sắc thái",
    }

    print("\n[Sentence-type distribution]")
    if after is not None:
        print(f"  {'Type':<26s} {'Before':>8s} {'Pct':>6s}   {'After':>8s} {'Pct':>6s}  {'Ratio':>6s}")
        print(f"  {'-'*68}")
        for t, lbl in TYPE_LABELS.items():
            bc = b_counts[t]
            ac = a_counts[t]
            ratio = f"{ac/bc:.2f}×" if bc else "—"
            print(f"  {lbl} {bc:>8,} {_pct(bc,b_total):>6s}   {ac:>8,} {_pct(ac,a_total):>6s}  {ratio:>6s}")
        print(f"  {'Total':<26s} {b_total:>8,} {'100%':>6s}   {a_total:>8,} {'100%':>6s}")
    else:
        print(f"  {'Type':<26s} {'Count':>8s} {'Pct':>6s}")
        print(f"  {'-'*42}")
        for t, lbl in TYPE_LABELS.items():
            bc = b_counts[t]
            print(f"  {lbl} {bc:>8,} {_pct(bc,b_total):>6s}")
        print(f"  {'Total':<26s} {b_total:>8,} {'100%':>6s}")

    # Breakdown Type A theo polarity (dùng after nếu có)
    pol_src = a_a_pol if (after is not None and a_a_pol) else b_a_pol
    pol_total = sum(pol_src.values())
    print(f"\n  Type A — breakdown by polarity (after={'yes' if after else 'no'}):")
    for pol in ["positive", "negative", "neutral"]:
        cnt = pol_src.get(pol, 0)
        print(f"    {pol:10s}: {cnt:>5,}  ({_pct(cnt, pol_total)})")

    # Bias warning
    if after is not None:
        b_pct_A = b_counts["A"] / b_total if b_total else 0
        a_pct_A = a_counts["A"] / a_total if a_total else 0
        drift = a_pct_A - b_pct_A
        print(f"\n  [Bias check] Type-A drift: {b_pct_A*100:.1f}% → {a_pct_A*100:.1f}%", end="")
        if drift > 0.05:
            print(f"  ⚠  +{drift*100:.1f}pp")
            print("    Aug tập trung quá vào câu 1-aspect → model có thể")
            print("    kém hơn trên multi-aspect sentences.")
        elif drift < -0.02:
            print(f"  ⚠  {drift*100:.1f}pp — kiểm tra lại nguồn aug.")
        else:
            print(f"  ✓  ({drift*100:+.1f}pp — OK)")


# ─────────────────────────────────────────────────────────────────────────────
# Spot check
# ─────────────────────────────────────────────────────────────────────────────

def _spot_check(records: list[dict], n: int = 5):
    print(f"\n[Spot check — {n} augmented records]")
    for rec in records[:n]:
        print(f"\n  id      : {rec['sentence_id']}")
        print(f"  sentence: {rec['sentence']}")
        ok = True
        for asp in rec["aspects"]:
            span_text = rec["sentence"][asp["from"]:asp["to"]]
            status    = "✓" if span_text else "✗ EMPTY"
            print(f"    [{asp['polarity']:8s}] [{asp['from']:3d}:{asp['to']:3d}] "
                  f"'{span_text}' {status}")
            if not span_text:
                ok = False
        if not ok:
            print("    *** OFFSET ERROR ***")


# ══════════════════════════════════════════════════════════════════════════════
#  Main augmentation pipeline
# ══════════════════════════════════════════════════════════════════════════════

def augment_polarity(
    polarity: str = "neu",
    target_ratio: float | None = None,
    aug_rate: float = 0.3,
    seed: int = 42,
    dry_run: bool = False,
    lang: str = "fr",
    no_fallback: bool = False,
    batch_size: int = 32,
    method: str = "bt",
    auto_balance: bool = True,
    bt_ratio: float = 0.7,
    cross_contamination_factor: float = 1.15,
):
    """
    Generic augmentation pipeline for any polarity (neu / neg).

    Parameters
    ----------
    polarity : str
        Target polarity to augment: "neu" or "neg".
    target_ratio : float | None
        Multiply the original span count by this factor.
        None = auto-calculate (xem auto_balance).
    auto_balance : bool
        Khi True và target_ratio=None: tự tính target_ratio = POS_baseline / polarity_baseline
        để cân bằng polarity mục tiêu với POS. Mặc định True.
    bt_ratio : float
        Tỷ lệ BT vs SYN trong method="both" (0.0-1.0). Mặc định 0.7 (70% BT, 30% SYN).
        Mỗi record: luôn thử BT trước. SYN chỉ thử thêm với xác suất (1 - bt_ratio),
        hoặc luôn thử khi BT fail (fallback).
    cross_contamination_factor : float
        Hệ số bù cross-contamination (>= 1.0). Mặc định 1.15 (+15%).
        Khi auto_balance: target = POS_current * factor / polarity_baseline.
        POS_current (thay vì POS_baseline) giúp NEG chạy sau bắt kịp POS đã phồng
        từ cross-contamination của lần aug NEU. Factor 1.15 overshoot nhẹ để bù
        thêm cross-contamination sẽ xảy ra trong chính lần aug này.
    method : str
        "bt" = Back-Translation (default), "synonym" = Synonym Replacement only,
        "both" = BT + Synonym (mỗi source record sinh 2 variants → đa dạng nhất).
    """
    polarity_key = polarity.lower()
    if polarity_key not in POLARITY_MAP:
        raise ValueError(
            f"Unsupported polarity '{polarity_key}'. "
            f"Choose from: {list(POLARITY_MAP.keys())}"
        )
    polarity_value = POLARITY_MAP[polarity_key]   # e.g. "neutral", "negative"
    polarity_label = polarity_key.upper()          # e.g. "NEU", "NEG"

    rng = random.Random(seed)

    method = method.lower()
    if method not in ("bt", "synonym", "both"):
        raise ValueError(f"Unsupported method '{method}'. Choose 'bt', 'synonym', or 'both'.")

    method_label = {
        "bt": "Back-Translation (MarianMT)",
        "synonym": "Synonym Replacement (WordNet)",
        "both": "BT + Synonym (combined)",
    }[method]
    print("=" * 60)
    print(f"{polarity_label} Augmentation — {method_label}")
    print(f"  polarity     : {polarity_label} ({polarity_value})")
    print(f"  method       : {method}")
    if method in ("bt", "both"):
        print(f"  pivot lang   : {lang}")
    ratio_str = f"×{target_ratio}" if target_ratio is not None else "auto (can bang voi POS)"
    print(f"  target_ratio : {ratio_str}")
    print(f"  auto_balance : {auto_balance}")
    if auto_balance and target_ratio is None:
        print(f"  ccf          : {cross_contamination_factor}  "
              f"(+{(cross_contamination_factor - 1)*100:.0f}% overshoot bu cross-contamination)")
    if method != "bt" or not no_fallback:
        print(f"  aug_rate     : {aug_rate}  (synonym replace rate)")
    if method in ("bt", "both"):
        print(f"  no_fallback  : {no_fallback}")
        print(f"  batch_size   : {batch_size}")
    if method == "both":
        print(f"  bt_ratio     : {bt_ratio}  (BT {bt_ratio*100:.0f}% / SYN {(1-bt_ratio)*100:.0f}%)")
    print(f"  seed         : {seed}")
    print(f"  dry_run      : {dry_run}")
    print("=" * 60)

    # ── Load ──────────────────────────────────────────────────────────────────
    if WORKING_JSON.exists():
        load_path = WORKING_JSON
    elif SOURCE_JSON.exists():
        load_path = SOURCE_JSON
    else:
        print(f"[ERROR] Không tìm thấy input: {SOURCE_JSON}")
        if _aug_output_dir:
            print(f"  (WORKING cũng trống: {WORKING_JSON})")
        print("  → Chạy step1 hoặc gắn Kaggle dataset chứa restaurants_train_shared.json")
        return

    with open(load_path, encoding="utf-8") as f:
        train_data: list[dict] = json.load(f)

    orig_pol = count_spans_by_polarity(train_data)
    backup_path = WORKING_JSON.parent / "restaurants_train_shared_pre_aug.json"

    if backup_path.exists():
        with open(backup_path, encoding="utf-8") as f:
            baseline_data: list[dict] = json.load(f)
        baseline_pol = count_spans_by_polarity(baseline_data)
        print("[INFO] Dùng pre-aug baseline để tính target (tránh over-augment)")
    else:
        baseline_pol = orig_pol

    orig_total      = len(train_data)
    baseline_spans  = baseline_pol.get(polarity_value, 0)   # so spans GOC
    cur_tgt_spans   = orig_pol.get(polarity_value, 0)        # so spans HIEN TAI

    # Auto-balance: target = POS_current * ccf / polarity_baseline
    # Dung POS_current (thay vi baseline) de bat kip cross-contamination tu lan aug truoc.
    # Nhan them cross_contamination_factor de bu cross-contamination se xay ra lan nay.
    if target_ratio is None:
        if auto_balance:
            pos_current = orig_pol.get("positive", 0)
            pos_baseline_val = baseline_pol.get("positive", 0)
            ccf = max(1.0, cross_contamination_factor)
            pos_target = int(pos_current * ccf)
            if baseline_spans > 0 and pos_target > baseline_spans:
                target_ratio = pos_target / baseline_spans
                print(f"\n  [auto_balance] POS_current={pos_current:,}  "
                      f"POS_baseline={pos_baseline_val:,}  ccf={ccf}")
                print(f"  [auto_balance] target_ratio = POS_target({pos_target:,}) / "
                      f"{polarity_label}_baseline({baseline_spans:,}) = {target_ratio:.2f}")
            else:
                target_ratio = 1.0
                print(f"\n  [auto_balance] POS_target({pos_target:,}) "
                      f"<= {polarity_label}({baseline_spans:,}), khong can aug")
        else:
            _defaults = {"neu": 2.18, "neg": 2.26}
            target_ratio = _defaults.get(polarity_key, 2.0)
            print(f"\n  [fixed] target_ratio = {target_ratio}")

    target_spans    = int(baseline_spans * target_ratio)
    need_new        = max(0, target_spans - cur_tgt_spans)

    print(f"\n[Before] {orig_total:,} sentences")
    print(f"  POS spans: {orig_pol.get('positive', 0):,}")
    print(f"  NEG spans: {orig_pol.get('negative', 0):,}")
    print(f"  NEU spans: {orig_pol.get('neutral', 0):,}")
    print(f"  {polarity_label} spans: baseline={baseline_spans:,}, "
          f"current={cur_tgt_spans:,}, target={target_spans:,} (need +{need_new:,})")

    if need_new == 0:
        print(f"\n[INFO] Đã đủ {polarity_label} samples. Không cần augment.")
        return

    # Chi dung cau GOC (khong phai aug) lam nguon BT — tranh aug cua aug
    _aug_markers = ("_aug", "_bt")
    src_records = [
        r for r in train_data
        if r["aspects"]
        and any(a["polarity"] == polarity_value for a in r["aspects"])
        and not any(m in str(r.get("sentence_id", "")) for m in _aug_markers)
    ]
    print(f"\n[Source] {len(src_records):,} {polarity_label}-containing records")

    # ── Khởi tạo engine ───────────────────────────────────────────────────────
    bt = None
    if method in ("bt", "both"):
        bt = BackTranslator(lang=lang)
        _ensure_nltk()  # both luôn cần NLTK; bt cần nếu fallback
    else:
        # synonym-only → luôn cần NLTK
        _ensure_nltk()

    # ── Sinh augmented records (nhiều pass) ───────────────────────────────────
    aug_data:    list[dict] = []
    spot_sample: list[dict] = []
    aug_id       = 0
    added_spans  = 0   # chỉ đếm target-polarity spans
    max_passes   = 30
    bt_success   = 0
    bt_fail      = 0
    fb_success   = 0
    fb_fail      = 0
    syn_success  = 0
    syn_fail     = 0

    if method == "synonym":
        # ═══════════════════════════════════════════════════════════════════
        #  Synonym-only augmentation loop
        # ═══════════════════════════════════════════════════════════════════
        for pass_num in range(max_passes):
            if added_spans >= need_new:
                break

            rng.shuffle(src_records)

            for rec in src_records:
                if added_spans >= need_new:
                    break

                aug_id += 1
                syn_rec = augment_record_synonym(
                    rec, aug_rate=aug_rate, rng=rng, aug_id=aug_id,
                )
                if syn_rec is not None:
                    tgt_in = sum(
                        1 for a in syn_rec["aspects"]
                        if a["polarity"] == polarity_value
                    )
                    if tgt_in == 0:
                        syn_fail += 1
                        continue
                    aug_data.append(syn_rec)
                    added_spans += tgt_in
                    syn_success += 1
                    if len(spot_sample) < 5:
                        spot_sample.append(syn_rec)
                else:
                    syn_fail += 1

            print(
                f"  pass {pass_num + 1:2d}: "
                f"+{added_spans:,} {polarity_label} spans so far  "
                f"(SYN ok={syn_success}, SYN fail={syn_fail})"
            )

        print(f"\n[Generated] {len(aug_data):,} augmented records "
              f"(+{added_spans:,} {polarity_label} spans)")
        print(f"  SYN success: {syn_success:,}")
        print(f"  SYN fail   : {syn_fail:,}")

    elif method == "both":
        # ═══════════════════════════════════════════════════════════════════
        #  BT + Synonym combined (bt_ratio controls mix):
        #  - Luon thu BT truoc
        #  - BT thanh cong: them SYN voi xac suat (1 - bt_ratio)
        #  - BT that bai:   luon thu SYN fallback
        # ═══════════════════════════════════════════════════════════════════
        for pass_num in range(max_passes):
            if added_spans >= need_new:
                break

            rng.shuffle(src_records)

            sentences    = [r["sentence"] for r in src_records]
            bt_sentences = bt.back_translate(sentences, batch_size=batch_size)

            for rec, bt_sent in zip(src_records, bt_sentences):
                if added_spans >= need_new:
                    break

                aug_id += 1
                bt_ok = False
                if bt_sent.strip() != rec["sentence"].strip():
                    new_aspects = _realign_aspects(
                        rec["sentence"], bt_sent, rec["aspects"]
                    )
                    if new_aspects is not None:
                        tgt_in = sum(
                            1 for a in new_aspects
                            if a["polarity"] == polarity_value
                        )
                        if tgt_in > 0:
                            aug_data.append({
                                "sentence_id": f"{rec['sentence_id']}_bt{aug_id}",
                                "sentence":    bt_sent,
                                "aspects":     new_aspects,
                            })
                            added_spans += tgt_in
                            bt_success += 1
                            bt_ok = True
                            if len(spot_sample) < 5:
                                spot_sample.append(aug_data[-1])
                        else:
                            bt_fail += 1
                    else:
                        bt_fail += 1
                else:
                    bt_fail += 1

                if added_spans >= need_new:
                    break

                # SYN: luon thu khi BT fail, hoac voi xac suat (1-bt_ratio) khi BT ok
                try_syn = (not bt_ok) or (rng.random() >= bt_ratio)
                if try_syn:
                    aug_id += 1
                    syn_rec = augment_record_synonym(
                        rec, aug_rate=aug_rate, rng=rng, aug_id=aug_id,
                    )
                    if syn_rec is not None:
                        tgt_in = sum(
                            1 for a in syn_rec["aspects"]
                            if a["polarity"] == polarity_value
                        )
                        if tgt_in > 0:
                            aug_data.append(syn_rec)
                            added_spans += tgt_in
                            syn_success += 1
                            if len(spot_sample) < 5:
                                spot_sample.append(syn_rec)
                        else:
                            syn_fail += 1
                    else:
                        syn_fail += 1

            print(
                f"  pass {pass_num + 1:2d}: "
                f"+{added_spans:,} {polarity_label} spans so far  "
                f"(BT ok={bt_success}, BT fail={bt_fail}, "
                f"SYN ok={syn_success}, SYN fail={syn_fail})"
            )

        print(f"\n[Generated] {len(aug_data):,} augmented records "
              f"(+{added_spans:,} {polarity_label} spans)")
        print(f"  BT  success: {bt_success:,}")
        print(f"  BT  fail   : {bt_fail:,}")
        print(f"  SYN success: {syn_success:,}")
        print(f"  SYN fail   : {syn_fail:,}")

    else:
        # ═══════════════════════════════════════════════════════════════════
        #  Multi-pivot BT loop: xoay pivot language moi vong (fr→de→es→zh→ru)
        #  de tranh dedup do BT deterministic (cung cau + cung pivot = cung output)
        # ═══════════════════════════════════════════════════════════════════
        import torch as _torch

        pivot_langs = list(MARIAN_MODELS.keys())
        if lang in pivot_langs:
            pivot_langs.remove(lang)
            pivot_langs.insert(0, lang)

        seen_bt_texts: set[str] = set()

        for pivot_idx, pivot_lang in enumerate(pivot_langs):
            if added_spans >= need_new:
                break

            if pivot_idx > 0:
                del bt
                if _torch.cuda.is_available():
                    _torch.cuda.empty_cache()
                bt = BackTranslator(lang=pivot_lang)

            rng.shuffle(src_records)

            sentences    = [r["sentence"] for r in src_records]
            bt_sentences = bt.back_translate(sentences, batch_size=batch_size)

            pivot_ok = 0
            pivot_dup = 0

            for rec, bt_sent in zip(src_records, bt_sentences):
                if added_spans >= need_new:
                    break

                aug_id += 1

                if bt_sent.strip() == rec["sentence"].strip():
                    bt_fail += 1
                    if not no_fallback:
                        fb_rec = augment_record_synonym(
                            rec, aug_rate=aug_rate, rng=rng, aug_id=aug_id,
                        )
                        if fb_rec is not None:
                            tgt_in = sum(
                                1 for a in fb_rec["aspects"]
                                if a["polarity"] == polarity_value
                            )
                            if tgt_in == 0:
                                fb_fail += 1
                                continue
                            aug_data.append(fb_rec)
                            added_spans += tgt_in
                            fb_success += 1
                            if len(spot_sample) < 5:
                                spot_sample.append(fb_rec)
                        else:
                            fb_fail += 1
                    continue

                if bt_sent in seen_bt_texts:
                    pivot_dup += 1
                    bt_fail += 1
                    continue
                seen_bt_texts.add(bt_sent)

                new_aspects = _realign_aspects(
                    rec["sentence"], bt_sent, rec["aspects"]
                )

                if new_aspects is not None:
                    tgt_in = sum(
                        1 for a in new_aspects
                        if a["polarity"] == polarity_value
                    )
                    if tgt_in == 0:
                        bt_fail += 1
                        continue
                    aug_rec = {
                        "sentence_id": f"{rec['sentence_id']}_bt{pivot_lang}{aug_id}",
                        "sentence":    bt_sent,
                        "aspects":     new_aspects,
                    }
                    aug_data.append(aug_rec)
                    added_spans += tgt_in
                    bt_success += 1
                    pivot_ok += 1

                    if len(spot_sample) < 5:
                        spot_sample.append(aug_rec)
                else:
                    bt_fail += 1
                    if not no_fallback:
                        fb_rec = augment_record_synonym(
                            rec, aug_rate=aug_rate, rng=rng, aug_id=aug_id,
                        )
                        if fb_rec is not None:
                            tgt_in = sum(
                                1 for a in fb_rec["aspects"]
                                if a["polarity"] == polarity_value
                            )
                            if tgt_in == 0:
                                fb_fail += 1
                                continue
                            aug_data.append(fb_rec)
                            added_spans += tgt_in
                            fb_success += 1
                            if len(spot_sample) < 5:
                                spot_sample.append(fb_rec)
                        else:
                            fb_fail += 1

            print(
                f"  pivot {pivot_lang:2s} ({pivot_idx+1}/{len(pivot_langs)}): "
                f"+{added_spans:,} {polarity_label} spans so far  "
                f"(ok={pivot_ok}, dup={pivot_dup}, "
                f"BT ok={bt_success}, BT fail={bt_fail}, "
                f"FB ok={fb_success}, FB fail={fb_fail})"
            )

        print(f"\n[Generated] {len(aug_data):,} augmented records "
              f"(+{added_spans:,} {polarity_label} spans)")
        print(f"  BT success : {bt_success:,}")
        print(f"  BT fail    : {bt_fail:,}")
        if not no_fallback:
            print(f"  FB success : {fb_success:,}")
            print(f"  FB fail    : {fb_fail:,}")

    # ── Dedup augmented records ────────────────────────────────────────────────
    existing_texts = {r["sentence"] for r in train_data}
    deduped_aug: list[dict] = []
    for rec in aug_data:
        if rec["sentence"] not in existing_texts:
            existing_texts.add(rec["sentence"])
            deduped_aug.append(rec)
    n_dedup = len(aug_data) - len(deduped_aug)
    if n_dedup:
        added_spans = sum(
            1 for r in deduped_aug for a in r["aspects"]
            if a["polarity"] == polarity_value
        )
        print(f"\n[Dedup] Loai {n_dedup:,} augmented records trung text"
              f" → con {len(deduped_aug):,} records, +{added_spans:,} {polarity_label} spans")
    aug_data = deduped_aug

    # ── Cross-contamination report ─────────────────────────────────────────────
    aug_pol = count_spans_by_polarity(aug_data)
    cross = {p: aug_pol.get(p, 0) for p in ["positive", "negative", "neutral"]
             if p != polarity_value and aug_pol.get(p, 0) > 0}
    if cross:
        print(f"\n[Cross-contamination] Aug records cung them:")
        for p, v in cross.items():
            print(f"  +{v:,} {p[:3].upper()} spans")

    # ── Merge + shuffle ────────────────────────────────────────────────────────
    merged = train_data + aug_data
    rng.shuffle(merged)

    new_pol = count_spans_by_polarity(merged)
    print(f"\n[After]  {len(merged):,} sentences total")
    for pol_name in ["positive", "negative", "neutral"]:
        base_cnt = baseline_pol.get(pol_name, 0)
        new_cnt  = new_pol.get(pol_name, 0)
        ratio_s  = f"  (\u00d7{new_cnt / base_cnt:.2f} vs baseline)" if base_cnt else ""
        label_s  = pol_name[:3].upper()
        print(f"  {label_s} spans: {new_cnt:,}{ratio_s}")

    # Spot check
    _spot_check(spot_sample)

    if dry_run:
        print("\n[dry_run=True] Không ghi file.")
        return

    # ── Backup ────────────────────────────────────────────────────────────────
    WORKING_JSON.parent.mkdir(parents=True, exist_ok=True)
    if not backup_path.exists():
        shutil.copy(SOURCE_JSON, backup_path)
        print(f"\n[Backup] {backup_path}")
    else:
        print(f"\n[Backup] Đã tồn tại: {backup_path} (không overwrite)")

    # ── Ghi ───────────────────────────────────────────────────────────────────
    with open(WORKING_JSON, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)
    print(f"[Saved]  {WORKING_JSON}")
    print("\n  Để rollback về bản gốc:")
    print(f"    copy {backup_path} {WORKING_JSON}")

    # ── Gợi ý class_weights mới ────────────────────────────────────────────────
    suggest_class_weights(merged)

    # ── Phân tích cấu trúc câu trước/sau aug ───────────────────────────────────
    analyze_sentence_types(train_data, merged)


# ─────────────────────────────────────────────────────────────────────────────
# Backward-compatible wrappers + CLI
# ─────────────────────────────────────────────────────────────────────────────

def augment_neu(**kwargs):
    """Augment neutral samples (wrapper quanh augment_polarity)."""
    return augment_polarity(polarity="neu", **kwargs)


def augment_neg(**kwargs):
    """Augment negative samples (wrapper quanh augment_polarity)."""
    return augment_polarity(polarity="neg", **kwargs)


def augment_neu_synonym(**kwargs):
    """Augment neutral samples bang Synonym Replacement only."""
    return augment_polarity(polarity="neu", method="synonym", **kwargs)


def augment_neg_synonym(**kwargs):
    """Augment negative samples bang Synonym Replacement only."""
    return augment_polarity(polarity="neg", method="synonym", **kwargs)


def augment_neu_both(**kwargs):
    """Augment neutral samples bang BT + Synonym combined."""
    return augment_polarity(polarity="neu", method="both", **kwargs)


def augment_neg_both(**kwargs):
    """Augment negative samples bang BT + Synonym combined."""
    return augment_polarity(polarity="neg", method="both", **kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Augment NEU / NEG samples trong train set bằng "
            "Back-Translation (MarianMT) + Synonym fallback"
        ),
    )
    parser.add_argument(
        "--polarity", type=str, default="neu",
        choices=list(POLARITY_MAP.keys()),
        help="Polarity cần augment: neu hoặc neg (mặc định: neu)",
    )
    parser.add_argument(
        "--target_ratio", type=float, default=None,
        help="Ty le tang spans so voi ban dau. Mac dinh: auto-balance voi POS",
    )
    parser.add_argument(
        "--no_auto_balance", action="store_true", default=False,
        help="Tat auto_balance, dung target_ratio co dinh (NEU=2.18, NEG=2.26)",
    )
    parser.add_argument(
        "--aug_rate", type=float, default=0.3,
        help="Xác suất thay thế mỗi eligible word (fallback synonym, mặc định 0.3)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--lang", type=str, default="fr",
        choices=list(MARIAN_MODELS.keys()),
        help="Pivot language cho back-translation (mặc định: fr)",
    )
    parser.add_argument(
        "--method", type=str, default="bt",
        choices=["bt", "synonym", "both"],
        help="Phương pháp augment: bt (Back-Translation), synonym (Synonym only), both (BT + Synonym combined)",
    )
    parser.add_argument(
        "--no_fallback", action="store_true",
        help="Chỉ dùng BT, drop record nếu re-align thất bại (không synonym fallback)",
    )
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help="Batch size cho MarianMT translation (mặc định 32)",
    )
    parser.add_argument(
        "--bt_ratio", type=float, default=0.7,
        help="Ty le BT/SYN khi method=both (0-1). Mac dinh 0.7 = 70%% BT, 30%% SYN",
    )
    parser.add_argument(
        "--ccf", type=float, default=1.15,
        help="Cross-contamination factor (>= 1.0). Mac dinh 1.15 = +15%% overshoot",
    )
    parser.add_argument(
        "--dry_run", action="store_true",
        help="Chạy thử, in spot check, KHÔNG ghi file",
    )
    parser.add_argument(
        "--analyze", action="store_true",
        help="Chỉ phân tích distribution file hiện tại, không aug không ghi file",
    )
    args = parser.parse_args()

    if args.analyze:
        analyze_path = WORKING_JSON if WORKING_JSON.exists() else SOURCE_JSON
        if not analyze_path.exists():
            print(f"[ERROR] Không tìm thấy {analyze_path}")
            sys.exit(1)
        backup_path = WORKING_JSON.parent / "restaurants_train_shared_pre_aug.json"
        with open(analyze_path, encoding="utf-8") as f:
            cur_data = json.load(f)
        before_data = None
        if backup_path.exists():
            with open(backup_path, encoding="utf-8") as f:
                before_data = json.load(f)
            print(f"Comparing: baseline ({len(before_data):,}) → current ({len(cur_data):,})")
        else:
            print(f"File: {analyze_path}  ({len(cur_data):,} records, no backup found)")
        analyze_sentence_types(before_data or cur_data, cur_data if before_data else None)
        suggest_class_weights(cur_data)
        sys.exit(0)

    auto_balance = not args.no_auto_balance
    target_ratio = args.target_ratio
    if target_ratio is not None:
        auto_balance = False

    augment_polarity(
        polarity=args.polarity,
        target_ratio=target_ratio,
        aug_rate=args.aug_rate,
        seed=args.seed,
        dry_run=args.dry_run,
        lang=args.lang,
        no_fallback=args.no_fallback,
        batch_size=args.batch_size,
        method=args.method,
        auto_balance=auto_balance,
        bt_ratio=args.bt_ratio,
        cross_contamination_factor=args.ccf,
    )