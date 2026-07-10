"""
CRF Baseline cho Unified Sequence Labeling (ABSA — 7-label BIO).

BASELINE TRUYỀN THỐNG — KHÔNG dùng deep learning.
- sklearn_crfsuite.CRF (Conditional Random Fields)
- Hand-crafted features: POS tags, context window, morphological features
- Train trên CPU, không cần GPU

Labels: O(0), B-POS(1), I-POS(2), B-NEG(3), I-NEG(4), B-NEU(5), I-NEU(6)

Cách dùng:
    from src.models.crf_baseline.crf_baseline import CRFBaseline

    model = CRFBaseline()
    model.fit(train_sents)
    predictions = model.predict(test_sents)
"""

import json
import re
import joblib
import nltk
import sklearn_crfsuite

from src.data.tokenize_utils import tokenize_words_punct_separate

# Download POS tagger nếu chưa có
try:
    nltk.data.find("taggers/averaged_perceptron_tagger_eng")
except LookupError:
    nltk.download("averaged_perceptron_tagger_eng", quiet=True)

# ──────────────────────────────────────────────────────────────────────────────
# Label mapping (giống unified_dataset.py)
# ──────────────────────────────────────────────────────────────────────────────

LABEL2ID = {
    "O": 0,
    "B-POS": 1, "I-POS": 2,
    "B-NEG": 3, "I-NEG": 4,
    "B-NEU": 5, "I-NEU": 6,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

POLARITY_MAP = {
    "positive": "POS",
    "negative": "NEG",
    "neutral":  "NEU",
}


# ──────────────────────────────────────────────────────────────────────────────
# Data loading (shared JSON → tokens + BIO labels)
# ──────────────────────────────────────────────────────────────────────────────

def _sentence_to_tokens_and_bio(entry: dict) -> tuple[list[str], list[str]]:
    """
    Chuyển 1 entry JSON → (tokens, bio_labels).

    entry = {
        "sentence": "The food was great.",
        "aspects": [{"from": 4, "to": 8, "polarity": "positive"}]
    }
    → tokens = ["The", "food", "was", "great", "."]
    → bio    = ["O",   "B-POS", "O", "O",     "O"]

    Tokenize bằng whitespace + tách dấu câu thành token riêng để aspect span (không gồm dấu câu) khớp đúng.
    """
    sentence = entry["sentence"]
    aspects = entry.get("aspects", [])

    token_spans = tokenize_words_punct_separate(sentence)
    tokens = [t[0] for t in token_spans]
    token_char_spans = [(t[1], t[2]) for t in token_spans]

    # Assign BIO labels
    bio = ["O"] * len(tokens)

    for aspect in aspects:
        a_start = aspect["from"]
        a_end = aspect["to"]
        polarity = POLARITY_MAP.get(aspect["polarity"], "NEU")

        first = True
        for i, (ts, te) in enumerate(token_char_spans):
            # Token overlaps with aspect span
            if ts < a_end and te > a_start:
                if first:
                    bio[i] = f"B-{polarity}"
                    first = False
                else:
                    bio[i] = f"I-{polarity}"

    return tokens, bio


def load_shared_json(json_path: str) -> list[tuple[list[str], list[str]]]:
    """
    Load shared JSON → list of (tokens, bio_labels).

    Returns:
        list of (tokens: list[str], bio: list[str])
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = []
    for entry in data:
        tokens, bio = _sentence_to_tokens_and_bio(entry)
        if tokens:  # skip empty sentences
            results.append((tokens, bio))

    return results


# ──────────────────────────────────────────────────────────────────────────────
# Feature extraction
# ──────────────────────────────────────────────────────────────────────────────

def _pos_tag_sentence(tokens: list[str]) -> list[str]:
    """POS tag 1 câu bằng NLTK."""
    tagged = nltk.pos_tag(tokens)
    return [tag for _, tag in tagged]


def _word_features(token: str, postag: str, position: int, sent_len: int) -> dict:
    """Features cho 1 token (không bao gồm context)."""
    feat = {
        "bias": 1.0,
        "word.lower": token.lower(),
        "word[-3:]": token[-3:],
        "word[-2:]": token[-2:],
        "word[:3]": token[:3],
        "word[:2]": token[:2],
        "word.isupper": token.isupper(),
        "word.istitle": token.istitle(),
        "word.isdigit": token.isdigit(),
        "word.isalpha": token.isalpha(),
        "word.length": len(token),
        "word.has_hyphen": "-" in token,
        "word.has_digit": bool(re.search(r"\d", token)),
        "postag": postag,
        "postag[:2]": postag[:2],
        "position_ratio": position / max(sent_len, 1),
    }

    # BOS / EOS flags
    if position == 0:
        feat["BOS"] = True
    if position == sent_len - 1:
        feat["EOS"] = True

    return feat


def extract_features(
    tokens: list[str],
    pos_tags: list[str] | None = None,
    context_window: int = 2,
) -> list[dict]:
    """
    Trích xuất hand-crafted features cho 1 câu.

    Args:
        tokens:         list token strings
        pos_tags:       list POS tags (nếu None → tự POS tag bằng NLTK)
        context_window: context window ±N (default ±2)

    Returns:
        list[dict] — features cho mỗi token
    """
    if pos_tags is None:
        pos_tags = _pos_tag_sentence(tokens)

    sent_len = len(tokens)
    features_list = []

    for i in range(sent_len):
        feat = _word_features(tokens[i], pos_tags[i], i, sent_len)

        # Context window features
        for offset in range(1, context_window + 1):
            # Previous tokens
            if i - offset >= 0:
                prev_feat = _word_features(
                    tokens[i - offset], pos_tags[i - offset],
                    i - offset, sent_len
                )
                for key, val in prev_feat.items():
                    if key != "bias":
                        feat[f"-{offset}:{key}"] = val
            else:
                feat[f"-{offset}:BOS_PAD"] = True

            # Next tokens
            if i + offset < sent_len:
                next_feat = _word_features(
                    tokens[i + offset], pos_tags[i + offset],
                    i + offset, sent_len
                )
                for key, val in next_feat.items():
                    if key != "bias":
                        feat[f"+{offset}:{key}"] = val
            else:
                feat[f"+{offset}:EOS_PAD"] = True

        features_list.append(feat)

    return features_list


# ──────────────────────────────────────────────────────────────────────────────
# CRF Baseline Model
# ──────────────────────────────────────────────────────────────────────────────

class CRFBaseline:
    """
    CRF Baseline cho Unified ABSA Sequence Labeling.

    Sử dụng sklearn_crfsuite.CRF — mô hình xác suất đồ thị truyền thống,
    KHÔNG phải deep learning.

    Features: POS tags, context window ±2, morphological features.
    """

    def __init__(
        self,
        c1: float = 0.1,
        c2: float = 0.1,
        max_iterations: int = 200,
        context_window: int = 2,
        algorithm: str = "lbfgs",
    ):
        """
        Args:
            c1:              L1 regularization coefficient
            c2:              L2 regularization coefficient
            max_iterations:  max iterations for training
            context_window:  context window ±N for feature extraction
            algorithm:       CRF training algorithm ('lbfgs', 'l2sgd', 'ap', 'pa', 'arow')
        """
        self.context_window = context_window
        self.crf = sklearn_crfsuite.CRF(
            algorithm=algorithm,
            c1=c1,
            c2=c2,
            max_iterations=max_iterations,
            all_possible_transitions=True,
        )

    def _prepare_data(
        self,
        data: list[tuple[list[str], list[str]]],
    ) -> tuple[list[list[dict]], list[list[str]]]:
        """
        Chuẩn bị data cho CRF: trích xuất features + labels.

        Args:
            data: list of (tokens, bio_labels)

        Returns:
            X: list[list[dict]]  — features cho mỗi câu
            y: list[list[str]]   — BIO labels cho mỗi câu
        """
        X, y = [], []
        for tokens, bio_labels in data:
            features = extract_features(
                tokens, context_window=self.context_window
            )
            X.append(features)
            y.append(bio_labels)
        return X, y

    def fit(
        self,
        train_data: list[tuple[list[str], list[str]]],
        verbose: bool = True,
    ):
        """
        Train CRF trên training data.

        Args:
            train_data: list of (tokens, bio_labels)
            verbose:    in thông tin training
        """
        if verbose:
            print(f"[CRF Baseline] Extracting features for {len(train_data)} sentences...")

        X_train, y_train = self._prepare_data(train_data)

        if verbose:
            # Thống kê labels
            from collections import Counter
            label_counts = Counter()
            for labels in y_train:
                label_counts.update(labels)
            print(f"[CRF Baseline] Label distribution:")
            for label in ["O", "B-POS", "I-POS", "B-NEG", "I-NEG", "B-NEU", "I-NEU"]:
                print(f"  {label:8s}: {label_counts.get(label, 0):>8,}")

            print(f"[CRF Baseline] Training CRF (c1={self.crf.c1}, c2={self.crf.c2}, "
                  f"max_iter={self.crf.max_iterations})...")

        self.crf.fit(X_train, y_train)

        if verbose:
            print(f"[CRF Baseline] Training complete.")

    def predict(
        self,
        data: list[tuple[list[str], list[str]]],
    ) -> list[list[str]]:
        """
        Predict BIO labels cho data.

        Args:
            data: list of (tokens, bio_labels) — bio_labels có thể rỗng

        Returns:
            list[list[str]] — predicted BIO labels
        """
        X, _ = self._prepare_data(data)
        return self.crf.predict(X)

    def predict_tokens(self, tokens: list[str]) -> list[str]:
        """Predict BIO labels cho 1 câu (chỉ cần tokens)."""
        features = extract_features(tokens, context_window=self.context_window)
        return self.crf.predict([features])[0]

    def save(self, path: str):
        """Lưu model ra file."""
        joblib.dump(self, path)
        print(f"[CRF Baseline] Model saved to {path}")

    @staticmethod
    def load(path: str) -> "CRFBaseline":
        """Load model từ file."""
        model = joblib.load(path)
        print(f"[CRF Baseline] Model loaded from {path}")
        return model
