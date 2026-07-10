"""
webapp/app.py — Flask app chính cho ABSA Demo (E2E)

Một model Transformer-CRF (DeBERTa-v3 + CRF) tự trích xuất:
  - danh sách aspect (span)
  - sentiment cho từng aspect (positive / negative / neutral)
Nhãn: O, B-POS, I-POS, B-NEG, I-NEG, B-NEU, I-NEU.
"""

import json
import os
import random
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

import torch
import torch.nn.functional as F
import yaml
from flask import Flask, jsonify, render_template, request
from transformers import AutoTokenizer

# ── Add project root to sys.path ────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.data.tokenize_utils import tokenize_words_punct_separate
from src.models.transformer_crf.model import TransformerCRF
from src.models.bilstm_attention.model_unified import BiLSTMUnifiedASC
from src.models.crf_baseline.crf_baseline import CRFBaseline
from src.data.unified_dataset import build_vocab_from_csv
from src.xai.lime_explainer import LIMEExplainer
from src.xai.attention_explainer import AttentionExplainer
from src.xai.crf_explainer import CRFTransitionExplainer
from src.xai.shap_explainer import SHAPExplainer

app = Flask(__name__)

# ── Ví dụ nhanh: bucket theo tiêu chí từ test set 2016 ─────────────────────
XML_2016_TEST = ROOT / "data" / "raw" / "2016" / "ABSA16_Restaurants_Test.xml"


def _category_key(cat: str) -> str | None:
    """FOOD#QUALITY, SERVICE#GENERAL ... -> food, service, restaurant, ambience, drinks."""
    if not cat:
        return None
    c = (cat or "").strip().upper()
    if c.startswith("FOOD"):
        return "food"
    if c.startswith("SERVICE"):
        return "service"
    if c.startswith("RESTAURANT"):
        return "restaurant"
    if c.startswith("AMBIENCE"):
        return "ambience"
    if c.startswith("DRINKS"):
        return "drinks"
    return None


def _load_example_buckets_2016() -> dict[str, list[str]]:
    """
    Parse ABSA16_Restaurants_Test.xml, nhóm câu theo:
    - Sắc thái: positive, negative, neutral, multi
    - Khía cạnh: food, service, restaurant, ambience, drinks
    - Khía cạnh + sắc thái: food_positive, food_negative, service_positive, ...
    """
    base_keys = ["positive", "negative", "neutral", "multi"]
    categories = ["food", "service", "restaurant", "ambience", "drinks"]
    buckets = {k: [] for k in base_keys}
    for c in categories:
        buckets[c] = []
        for pol in ["positive", "negative", "neutral"]:
            buckets[f"{c}_{pol}"] = []
    if not XML_2016_TEST.exists():
        return buckets
    try:
        tree = ET.parse(XML_2016_TEST)
        root = tree.getroot()
        for review in root.findall("Review"):
            sents_el = review.find("sentences")
            if sents_el is None:
                continue
            for sentence in sents_el.findall("sentence"):
                raw = (sentence.findtext("text") or "").strip()
                raw = raw.replace("&apos;", "'")
                if not raw or len(raw) < 2:
                    continue
                opinions_el = sentence.find("Opinions")
                has_pos = has_neg = has_neu = False
                count_non_null = 0
                cats_with_pol = set()
                if opinions_el is not None:
                    for op in opinions_el.findall("Opinion"):
                        target = (op.get("target") or "").strip()
                        polarity = (op.get("polarity") or "").strip().lower()
                        category = _category_key(op.get("category") or "")
                        if target and target != "NULL":
                            count_non_null += 1
                            if polarity == "positive":
                                has_pos = True
                            elif polarity == "negative":
                                has_neg = True
                            elif polarity == "neutral":
                                has_neu = True
                            if category:
                                cats_with_pol.add((category, polarity))
                if has_pos:
                    buckets["positive"].append(raw)
                if has_neg:
                    buckets["negative"].append(raw)
                if has_neu:
                    buckets["neutral"].append(raw)
                if count_non_null >= 2:
                    buckets["multi"].append(raw)
                cats_seen = set()
                for (cat, pol) in cats_with_pol:
                    if cat in buckets and cat not in cats_seen:
                        buckets[cat].append(raw)
                        cats_seen.add(cat)
                    key = f"{cat}_{pol}"
                    if key in buckets:
                        buckets[key].append(raw)
    except Exception:
        pass
    for k in list(buckets):
        buckets[k] = list(dict.fromkeys(buckets[k]))
    return buckets


EXAMPLE_BUCKETS = _load_example_buckets_2016()
# Chỉ 5 nút: Positive, Negative, Neutral, Multi-aspect, Multi-aspect-sentiment
if "multi" in EXAMPLE_BUCKETS:
    EXAMPLE_BUCKETS["multi_sentiment"] = EXAMPLE_BUCKETS["multi"]

EXAMPLE_BUTTON_LABELS = {
    "positive": "Positive",
    "negative": "Negative",
    "neutral": "Neutral",
    "multi": "Multi-aspect",
    "multi_sentiment": "Multi-aspect-sentiment",
}


def _example_buttons_with_data() -> list[dict]:
    """5 nút ví dụ: Positive, Negative, Neutral, Multi-aspect, Multi-aspect-sentiment."""
    order = ["positive", "negative", "neutral", "multi", "multi_sentiment"]
    out = []
    for c in order:
        if c in EXAMPLE_BUCKETS and EXAMPLE_BUCKETS[c]:
            out.append({"criteria": c, "label": EXAMPLE_BUTTON_LABELS.get(c, c)})
    return out


# ── Config + checkpoint (đọc từ configs/webapp.yaml) ────────────────────────
WEBAPP_CONFIG = ROOT / "configs" / "webapp.yaml"
with open(WEBAPP_CONFIG, "r", encoding="utf-8") as f:
    _webapp_cfg = yaml.safe_load(f)
CONFIG_PATH         = ROOT / _webapp_cfg["config_path"]
TRANSFORMER_CRF_CKPT = ROOT / _webapp_cfg["checkpoint_path"]
CRF_BASELINE_CKPT   = _webapp_cfg.get("crf_baseline_checkpoint_path")
BILSTM_CONFIG_PATH  = _webapp_cfg.get("bilstm_config_path")
BILSTM_CKPT         = _webapp_cfg.get("bilstm_checkpoint_path")
DEVICE              = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    _cfg = yaml.safe_load(f)
MP = _cfg["model_params"]
MAX_SEQ_LEN = _cfg["data"]["max_seq_len"]

ID2LABEL_STR = {0: "O", 1: "B-POS", 2: "I-POS", 3: "B-NEG", 4: "I-NEG", 5: "B-NEU", 6: "I-NEU"}
ID2BIO       = {0: "O", 1: "B-ASP", 2: "I-ASP", 3: "B-ASP", 4: "I-ASP", 5: "B-ASP", 6: "I-ASP"}
ID2POLARITY  = {0: None, 1: "positive", 2: "positive", 3: "negative", 4: "negative", 5: "neutral", 6: "neutral"}

# ── Load tokenizer + model (đúng config + checkpoint) ───────────────────────
PRETRAINED = MP["pretrained_model"]
print(f"[webapp] Loading tokenizer '{PRETRAINED}' ...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(PRETRAINED)

class_weights = MP.get("class_weights")
if isinstance(class_weights, str):
    class_weights = None

print(f"[webapp] Loading Transformer-CRF from {TRANSFORMER_CRF_CKPT.name} ...", flush=True)
deberta_crf = TransformerCRF(
    pretrained_model=PRETRAINED,
    num_labels=MP.get("num_labels", 7),
    dropout=MP.get("dropout", 0.2),
    hidden_dropout_prob=MP.get("hidden_dropout_prob", 0.2),
    use_attention=MP.get("use_attention", True),
    num_attention_heads=MP.get("num_attention_heads", 8),
    label_smoothing=MP.get("label_smoothing", 0.0),
    class_weights=class_weights,
    use_focal_loss=MP.get("use_focal_loss", False),
    focal_gamma=MP.get("focal_gamma", 2.0),
    auxiliary_loss_weight=MP.get("auxiliary_loss_weight"),
    emission_scale=MP.get("emission_scale", 1.0),
)
state_dict = torch.load(TRANSFORMER_CRF_CKPT, map_location=DEVICE)
has_buffer = hasattr(deberta_crf, "class_weight_tensor") and deberta_crf.class_weight_tensor is not None
if "class_weight_tensor" in state_dict and not has_buffer:
    state_dict.pop("class_weight_tensor")
deberta_crf.load_state_dict(state_dict, strict=True)
deberta_crf.to(DEVICE).eval()

crf_baseline_model = None
if CRF_BASELINE_CKPT:
    _crf_ckpt_path = ROOT / CRF_BASELINE_CKPT
    if _crf_ckpt_path.exists():
        print(f"[webapp] Loading CRF baseline from {_crf_ckpt_path.name} ...", flush=True)
        crf_baseline_model = CRFBaseline.load(str(_crf_ckpt_path))
    else:
        print(f"[webapp] CRF baseline checkpoint not found: {_crf_ckpt_path}", flush=True)

# ── Load BiLSTM + Attention + CRF ────────────────────────────────────────────
bilstm_model = None
bilstm_vocab = None
BILSTM_MAX_SEQ_LEN = 100
if BILSTM_CONFIG_PATH and BILSTM_CKPT:
    _bilstm_cfg_path = ROOT / BILSTM_CONFIG_PATH
    _bilstm_ckpt_path = ROOT / BILSTM_CKPT
    if _bilstm_cfg_path.exists() and _bilstm_ckpt_path.exists():
        with open(_bilstm_cfg_path, "r", encoding="utf-8") as f:
            _bilstm_cfg = yaml.safe_load(f)
        _bmp = _bilstm_cfg["model_params"]
        BILSTM_MAX_SEQ_LEN = _bilstm_cfg["data"]["max_seq_len"]
        # Build vocab từ train CSV (cần để map word → id); nếu config lưu path Kaggle/absolute không tồn tại thì dùng path trong project
        _train_csv = Path(_bilstm_cfg["data"]["train_path"])
        _val_csv   = Path(_bilstm_cfg["data"]["val_path"])
        if not _train_csv.is_absolute():
            _train_csv = ROOT / _train_csv
        if not _train_csv.exists():
            _train_csv = ROOT / "data" / "processed" / "unified" / "Bi-LSTM" / "restaurants_train_unified_word.csv"
        if not _val_csv.is_absolute():
            _val_csv = ROOT / _val_csv
        if not _val_csv.exists():
            _val_csv = ROOT / "data" / "processed" / "unified" / "Bi-LSTM" / "restaurants_val_unified_word.csv"
        print(f"[webapp] Building BiLSTM vocab from CSV ...", flush=True)
        bilstm_vocab = build_vocab_from_csv([str(_train_csv), str(_val_csv)])
        print(f"[webapp] BiLSTM vocab size: {len(bilstm_vocab):,}", flush=True)
        # Tạo model (không cần load GloVe — weights đã lưu trong checkpoint)
        _bilstm_cw = _bmp.get("class_weights")
        if isinstance(_bilstm_cw, str):
            _bilstm_cw = None
        bilstm_model = BiLSTMUnifiedASC(
            vocab_size=len(bilstm_vocab),
            embedding_dim=_bmp.get("embedding_dim", 300),
            hidden_size=_bmp.get("hidden_size", 256),
            num_layers=_bmp.get("num_layers", 2),
            bidirectional=_bmp.get("bidirectional", True),
            dropout=_bmp.get("dropout", 0.5),
            num_labels=_bmp.get("num_labels", 7),
            padding_idx=0,
            freeze_embedding=_bmp.get("freeze_embedding", True),
            use_attention=_bmp.get("use_attention", True),
            num_attention_heads=_bmp.get("num_attention_heads", 4),
            label_smoothing=_bmp.get("label_smoothing", 0.0),
            class_weights=_bilstm_cw,
            auxiliary_loss_weight=_bmp.get("auxiliary_loss_weight"),
        )
        bilstm_model.load_state_dict(
            torch.load(_bilstm_ckpt_path, map_location=DEVICE), strict=True
        )
        bilstm_model.to(DEVICE).eval()
        print(f"[webapp] BiLSTM+CRF loaded from {_bilstm_ckpt_path.name}", flush=True)
    else:
        print(f"[webapp] BiLSTM checkpoint or config not found, skipping.", flush=True)

print(f"[webapp] Models ready on {DEVICE}.", flush=True)

# ── Khởi tạo XAI Explainers ──────────────────────────────────────────────────
lime_explainer = LIMEExplainer(deberta_crf, tokenizer, DEVICE, MAX_SEQ_LEN, ID2LABEL_STR)
attention_explainer = AttentionExplainer(deberta_crf, tokenizer, DEVICE, MAX_SEQ_LEN, ID2LABEL_STR)
crf_transition_explainer = CRFTransitionExplainer(deberta_crf)
shap_explainer = SHAPExplainer(deberta_crf, tokenizer, DEVICE, MAX_SEQ_LEN, ID2LABEL_STR)
print("[webapp] XAI explainers initialized.", flush=True)


# ── Stage 1: DeBERTa+CRF — extract aspect spans + polarity ──────────────────

def _aspect_confidence(
    tok_em_indices: list,
    token_probs: list,
    raw_tags: list,
) -> float:
    """Max emission-softmax prob of predicted tag over tokens in the aspect span."""
    probs = [
        token_probs[i][raw_tags[i]]
        for i in tok_em_indices
        if 0 <= i < len(raw_tags) and i < len(token_probs)
    ]
    return round(max(probs), 4) if probs else 0.0


def _aspect_polarity_scores(
    tok_em_indices: list,
    token_probs: list,
) -> tuple[float, float, float]:
    """Trung binh xac suat POS/NEG/NEU tren cac token trong aspect (label 1+2, 3+4, 5+6)."""
    pos = neg = neu = 0.0
    n = 0
    for i in tok_em_indices:
        if i < 0 or i >= len(token_probs):
            continue
        p = token_probs[i]
        if len(p) < 7:
            continue
        pos += p[1] + p[2]
        neg += p[3] + p[4]
        neu += p[5] + p[6]
        n += 1
    if n == 0:
        return (0.0, 0.0, 0.0)
    return (
        round(pos / n, 4),
        round(neg / n, 4),
        round(neu / n, 4),
    )


def _tokenize_with_cls_sep(text: str) -> dict:
    """
    DebertaV2Tokenizer (slow) không tự thêm [CLS]/[SEP] dù add_special_tokens=True.
    Hàm này thêm thủ công giống UnifiedTransformerDataset trong training.
    """
    enc = tokenizer(
        text,
        return_offsets_mapping=True,
        add_special_tokens=False,
        truncation=True,
        max_length=MAX_SEQ_LEN - 2,
    )
    token_ids = enc["input_ids"]
    raw_offsets = enc["offset_mapping"]

    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id or 0

    input_ids = [cls_id] + token_ids + [sep_id]
    offsets = [(0, 0)] + raw_offsets + [(0, 0)]
    attn_mask = [1] * len(input_ids)

    pad_len = MAX_SEQ_LEN - len(input_ids)
    input_ids += [pad_id] * pad_len
    offsets += [(0, 0)] * pad_len
    attn_mask += [0] * pad_len

    return {
        "input_ids": torch.tensor([input_ids], dtype=torch.long),
        "attention_mask": torch.tensor([attn_mask], dtype=torch.long),
        "offsets": offsets,
    }


def extract_aspects(sentence: str):
    """
    Chạy Transformer-CRF (DeBERTa+CRF), trả về:
      tagged_words : list[{word, tag, tag_label, polarity}]
      aspects      : list[{text, confidence, polarity}]  — span + sentiment từ nhãn B-POS/B-NEG/B-NEU
      time_ms      : float
    """
    sentence_lower = sentence.lower()
    # Tách dấu câu thành token riêng — tránh aspect dính dấu câu
    word_spans = tokenize_words_punct_separate(sentence_lower)
    words = [w for w, _, _ in word_spans]

    encoding = _tokenize_with_cls_sep(sentence_lower)
    input_ids      = encoding["input_ids"].to(DEVICE)
    attention_mask = encoding["attention_mask"].to(DEVICE)
    offsets        = encoding["offsets"]

    t0 = time.time()
    with torch.no_grad():
        emissions            = deberta_crf._encode(input_ids, attention_mask)
        tok_em, tok_mask, _  = deberta_crf._build_token_tensors(emissions, attention_mask)
        raw_preds            = deberta_crf.crf.decode(tok_em, mask=tok_mask)
        token_probs          = F.softmax(tok_em[0], dim=-1).tolist()
    crf_ms = round((time.time() - t0) * 1000, 1)

    raw_tags = raw_preds[0]

    tagged_words       = []
    word_tok_em_indices = []
    for word, w_start, _ in word_spans:
        word_tag   = "O"
        raw_label = 0
        tok_em_idx = -1
        for ti, (c_start, c_end) in enumerate(offsets):
            if c_start == 0 and c_end == 0:
                continue
            # SentencePiece offset bao gồm leading space → dùng overlap thay vì exact match
            if c_start <= w_start < c_end:
                em_idx = ti - 1
                if 0 <= em_idx < len(raw_tags):
                    raw_label = raw_tags[em_idx]
                    word_tag  = ID2BIO.get(raw_label, "O")
                    tok_em_idx = em_idx
                break
        tag_label = ID2LABEL_STR.get(raw_label, "O")
        polarity  = ID2POLARITY.get(raw_label)
        tagged_words.append({"word": word, "tag": word_tag, "tag_label": tag_label, "polarity": polarity})
        word_tok_em_indices.append(tok_em_idx)

    aspects = []
    cur_words, cur_indices = [], []
    for item, tok_em_idx in zip(tagged_words, word_tok_em_indices):
        tag = item["tag"]
        if tag == "B-ASP":
            if cur_words:
                first_raw = raw_tags[cur_indices[0]] if cur_indices and cur_indices[0] >= 0 else 0
                sp, sn, sneu = _aspect_polarity_scores(cur_indices, token_probs)
                aspects.append({
                    "text":             " ".join(cur_words),
                    "confidence":       _aspect_confidence(cur_indices, token_probs, raw_tags),
                    "polarity":         ID2POLARITY.get(first_raw) or "neutral",
                    "score_positive":   sp,
                    "score_negative":  sn,
                    "score_neutral":   sneu,
                })
            cur_words   = [item["word"]]
            cur_indices = [tok_em_idx]
        elif tag == "I-ASP" and cur_words:
            cur_words.append(item["word"])
            cur_indices.append(tok_em_idx)
        else:
            if cur_words:
                first_raw = raw_tags[cur_indices[0]] if cur_indices and cur_indices[0] >= 0 else 0
                sp, sn, sneu = _aspect_polarity_scores(cur_indices, token_probs)
                aspects.append({
                    "text":             " ".join(cur_words),
                    "confidence":       _aspect_confidence(cur_indices, token_probs, raw_tags),
                    "polarity":         ID2POLARITY.get(first_raw) or "neutral",
                    "score_positive":   sp,
                    "score_negative":  sn,
                    "score_neutral":   sneu,
                })
                cur_words   = []
                cur_indices = []
    if cur_words:
        first_raw = raw_tags[cur_indices[0]] if cur_indices and cur_indices[0] >= 0 else 0
        sp, sn, sneu = _aspect_polarity_scores(cur_indices, token_probs)
        aspects.append({
            "text":             " ".join(cur_words),
            "confidence":       _aspect_confidence(cur_indices, token_probs, raw_tags),
            "polarity":         ID2POLARITY.get(first_raw) or "neutral",
            "score_positive":   sp,
            "score_negative":   sn,
            "score_neutral":    sneu,
        })

    return tagged_words, aspects, crf_ms


def _bio_to_polarity(label: str) -> str | None:
    """B-POS/I-POS -> positive, B-NEG/I-NEG -> negative, B-NEU/I-NEU -> neutral."""
    if not label or label == "O":
        return None
    if "POS" in label:
        return "positive"
    if "NEG" in label:
        return "negative"
    if "NEU" in label:
        return "neutral"
    return None


def _aspect_overlap(text_a: str, text_b: str) -> float:
    """Word-level Jaccard similarity. Boost if one text contains the other."""
    wa = set(text_a.lower().split())
    wb = set(text_b.lower().split())
    if not wa or not wb:
        return 0.0
    jaccard = len(wa & wb) / len(wa | wb)
    if text_a.lower() in text_b.lower() or text_b.lower() in text_a.lower():
        jaccard = max(jaccard, 0.8)
    return jaccard


def extract_aspects_crf_baseline(sentence: str) -> tuple[list[dict], float]:
    """
    Chạy CRF baseline (sklearn-crfsuite), trả về:
      aspects: list[{text, polarity}]
      time_ms: float
    Tokenize phải giống train: dấu câu tách riêng (tokenize_words_punct_separate).
    """
    if crf_baseline_model is None:
        return [], 0.0
    token_spans = tokenize_words_punct_separate(sentence)
    tokens = [t[0] for t in token_spans]
    if not tokens:
        return [], 0.0
    t0 = time.time()
    pred_bio = crf_baseline_model.predict_tokens(tokens)
    time_ms = round((time.time() - t0) * 1000, 1)
    aspects = []
    cur_words = []
    cur_polarity = None
    for tok, label in zip(tokens, pred_bio):
        pol = _bio_to_polarity(label)
        if label and label.startswith("B-"):
            if cur_words and cur_polarity is not None:
                aspects.append({"text": " ".join(cur_words), "polarity": cur_polarity})
            cur_words = [tok]
            cur_polarity = pol or "neutral"
        elif label and label.startswith("I-") and cur_words:
            cur_words.append(tok)
            if pol is not None:
                cur_polarity = pol
        else:
            if cur_words and cur_polarity is not None:
                aspects.append({"text": " ".join(cur_words), "polarity": cur_polarity})
            cur_words = []
            cur_polarity = None
    if cur_words and cur_polarity is not None:
        aspects.append({"text": " ".join(cur_words), "polarity": cur_polarity})
    return aspects, time_ms


def extract_aspects_bilstm(sentence: str) -> tuple[list[dict], list[dict], float]:
    """
    Chạy BiLSTM + Attention + CRF, trả về:
      tagged_words : list[{word, tag, tag_label, polarity}]
      aspects      : list[{text, confidence, polarity, score_positive, score_negative, score_neutral}]
      time_ms      : float
    """
    if bilstm_model is None or bilstm_vocab is None:
        return [], [], 0.0

    sentence_lower = sentence.lower()
    word_spans = tokenize_words_punct_separate(sentence_lower)
    words = [w for w, _, _ in word_spans]

    # word → id lookup (lowercase, OOV → 1)
    unk_id = bilstm_vocab.get("<UNK>", 1)
    pad_id = bilstm_vocab.get("<PAD>", 0)
    token_ids = [bilstm_vocab.get(w, unk_id) for w in words]

    # Truncate + pad to BILSTM_MAX_SEQ_LEN
    seq_len = min(len(token_ids), BILSTM_MAX_SEQ_LEN)
    token_ids = token_ids[:seq_len]
    attn_mask = [1] * seq_len
    pad_len = BILSTM_MAX_SEQ_LEN - seq_len
    token_ids += [pad_id] * pad_len
    attn_mask += [0] * pad_len

    input_ids_t = torch.tensor([token_ids], dtype=torch.long).to(DEVICE)
    attn_mask_t = torch.tensor([attn_mask], dtype=torch.long).to(DEVICE)

    t0 = time.time()
    with torch.no_grad():
        emissions = bilstm_model._encode(input_ids_t, attn_mask_t)  # [1, L, 7]
        crf_mask  = attn_mask_t.bool()
        raw_preds = bilstm_model.crf.decode(emissions, mask=crf_mask)
        token_probs = F.softmax(emissions[0], dim=-1).tolist()   # [L, 7]
    bilstm_ms = round((time.time() - t0) * 1000, 1)

    raw_tags = raw_preds[0]  # list[int], length = seq_len

    # Build tagged_words
    tagged_words = []
    for i, (word, _, _) in enumerate(word_spans):
        if i >= seq_len:
            break
        raw_label = raw_tags[i] if i < len(raw_tags) else 0
        tagged_words.append({
            "word":      word,
            "tag":       ID2BIO.get(raw_label, "O"),
            "tag_label": ID2LABEL_STR.get(raw_label, "O"),
            "polarity":  ID2POLARITY.get(raw_label),
        })

    # Collect aspect spans
    aspects = []
    cur_words, cur_indices = [], []
    for i, item in enumerate(tagged_words):
        tag = item["tag"]
        if tag == "B-ASP":
            if cur_words:
                _flush_bilstm_span(cur_words, cur_indices, raw_tags, token_probs, aspects)
            cur_words   = [item["word"]]
            cur_indices = [i]
        elif tag == "I-ASP" and cur_words:
            cur_words.append(item["word"])
            cur_indices.append(i)
        else:
            if cur_words:
                _flush_bilstm_span(cur_words, cur_indices, raw_tags, token_probs, aspects)
            cur_words, cur_indices = [], []
    if cur_words:
        _flush_bilstm_span(cur_words, cur_indices, raw_tags, token_probs, aspects)

    return tagged_words, aspects, bilstm_ms


def _flush_bilstm_span(cur_words, cur_indices, raw_tags, token_probs, aspects):
    first_raw = raw_tags[cur_indices[0]] if cur_indices else 0
    sp = sn = sneu = 0.0
    n = 0
    for i in cur_indices:
        if i < len(token_probs) and len(token_probs[i]) >= 7:
            p = token_probs[i]
            sp   += p[1] + p[2]
            sn   += p[3] + p[4]
            sneu += p[5] + p[6]
            n += 1
    if n:
        sp /= n; sn /= n; sneu /= n
    conf = max(
        token_probs[i][raw_tags[i]]
        for i in cur_indices
        if i < len(raw_tags) and i < len(token_probs)
    ) if cur_indices else 0.0
    aspects.append({
        "text":           " ".join(cur_words),
        "confidence":     round(conf, 4),
        "polarity":       ID2POLARITY.get(first_raw) or "neutral",
        "score_positive": round(sp, 4),
        "score_negative": round(sn, 4),
        "score_neutral":  round(sneu, 4),
    })


# ── Translation helpers (any language → En) ──────────────────────────────────

def _needs_translation(text: str) -> bool:
    """Heuristic: non-ASCII characters indicate a non-English script."""
    return not all(ord(c) < 128 for c in text)


def _google_translate(text: str) -> str | None:
    """Primary: Google Translate (auto-detect language → English)."""
    try:
        resp = requests.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "auto", "tl": "en", "dt": "t", "q": text},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        result = "".join(seg[0] for seg in data[0] if seg[0]).strip()
        print(f"[translate] Google OK: '{result[:80]}'", flush=True)
        return result
    except Exception as exc:
        print(f"[translate] Google failed: {exc}", flush=True)
        return None


def _perplexity_translate(text: str) -> str | None:
    """Fallback: Perplexity API (sonar model). Returns None on any failure."""
    api_key = os.environ.get("PERPLEXITY_API_KEY", "")
    if not api_key:
        print("[translate] PERPLEXITY_API_KEY not set — skipping Perplexity.", flush=True)
        return None
    try:
        resp = requests.post(
            "https://api.perplexity.ai/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "sonar",
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a professional translator. "
                            "Translate the following text to English. "
                            "If the text is already in English, return it unchanged. "
                            "Return ONLY the translated text with no explanation."
                        ),
                    },
                    {"role": "user", "content": text},
                ],
                "temperature": 0.0,
                "max_tokens": 512,
            },
            timeout=15,
        )
        resp.raise_for_status()
        result = resp.json()["choices"][0]["message"]["content"].strip()
        print(f"[translate] Perplexity OK: '{result[:80]}'", flush=True)
        return result
    except Exception as exc:
        print(f"[translate] Perplexity failed: {exc}", flush=True)
        return None


def translate_to_english(text: str) -> tuple[str, str | None, str | None]:
    """
    Auto-detect non-English text and translate to English.
    Primary: Google Translate (auto-detect).
    Fallback: Perplexity API.

    Returns:
        (translated_text, original_text, engine)  if translated
        (original_text,  None,           None)    if no translation needed/possible
    engine is "google" or "perplexity".
    """
    if not _needs_translation(text):
        return text, None, None

    translated = _google_translate(text)
    if translated and translated != text:
        return translated, text, "google"

    translated = _perplexity_translate(text)
    if translated and translated != text:
        return translated, text, "perplexity"

    return text, None, None


# ── Full pipeline (E2E: 1 model = aspect + sentiment) ────────────────────────

def run_pipeline(sentence: str) -> dict:
    """
    Returns:
      tagged_words : list[{word, tag, tag_label, polarity}]
      crf_ms       : float
      predictions  : list[{aspect, crf_confidence, polarity}]
      total_ms     : float
    """
    t_total = time.time()
    try:
        tagged_words, aspects, crf_ms = extract_aspects(sentence)
        per_aspect_ms = round(crf_ms / len(aspects), 1) if aspects else 0.0

        crf_baseline_aspects, crf_baseline_ms = extract_aspects_crf_baseline(sentence)
        per_crf_baseline_ms = round(crf_baseline_ms / len(crf_baseline_aspects), 1) if crf_baseline_aspects else 0.0

        bilstm_tagged, bilstm_aspects, bilstm_ms = extract_aspects_bilstm(sentence)
        per_bilstm_ms = round(bilstm_ms / len(bilstm_aspects), 1) if bilstm_aspects else 0.0

        def _mock_scores(seed: int):
            a = 0.30 + (seed % 5) * 0.05
            b = 0.28 + (seed % 3) * 0.04
            c = 1.0 - a - b
            if c < 0:
                a, b, c = a / (a + b), b / (a + b), 0.0
            return round(a, 4), round(b, 4), round(max(0, c), 4)

        # ── Match aspects across models (word-overlap) ──────────────────
        MATCH_THRESHOLD = 0.5
        matched_crf_indices: set[int] = set()
        deberta_to_crf: dict[int, int] = {}
        if crf_baseline_model and crf_baseline_aspects:
            for i, da in enumerate(aspects):
                best_j, best_score = -1, 0.0
                for j, ca in enumerate(crf_baseline_aspects):
                    if j in matched_crf_indices:
                        continue
                    score = _aspect_overlap(da["text"], ca["text"])
                    if score > best_score and score >= MATCH_THRESHOLD:
                        best_score = score
                        best_j = j
                if best_j >= 0:
                    deberta_to_crf[i] = best_j
                    matched_crf_indices.add(best_j)

        # Match deberta aspects → bilstm aspects
        matched_bilstm_indices: set[int] = set()
        deberta_to_bilstm: dict[int, int] = {}
        if bilstm_model and bilstm_aspects:
            for i, da in enumerate(aspects):
                best_j, best_score = -1, 0.0
                for j, ba in enumerate(bilstm_aspects):
                    if j in matched_bilstm_indices:
                        continue
                    score = _aspect_overlap(da["text"], ba["text"])
                    if score > best_score and score >= MATCH_THRESHOLD:
                        best_score = score
                        best_j = j
                if best_j >= 0:
                    deberta_to_bilstm[i] = best_j
                    matched_bilstm_indices.add(best_j)

        # ── Build unified predictions ───────────────────────────────────
        predictions = []

        # 1) Aspects found by DeBERTa+CRF
        for idx, asp in enumerate(aspects):
            pol = asp["polarity"].capitalize()
            sp = asp.get("score_positive", 0)
            sn = asp.get("score_negative", 0)
            sneu = asp.get("score_neutral", 0)
            dc_result = {
                "polarity":       pol,
                "confidence":     asp["confidence"],
                "score_positive": sp,
                "score_negative": sn,
                "score_neutral":  sneu,
                "time_ms":        per_aspect_ms,
            }
            # Real Bi-LSTM result
            if bilstm_model:
                if idx in deberta_to_bilstm:
                    bm = bilstm_aspects[deberta_to_bilstm[idx]]
                    bl_result = {
                        "polarity":       bm["polarity"].capitalize(),
                        "confidence":     bm["confidence"],
                        "score_positive": bm["score_positive"],
                        "score_negative": bm["score_negative"],
                        "score_neutral":  bm["score_neutral"],
                        "time_ms":        per_bilstm_ms,
                    }
                else:
                    bl_result = None  # not detected by BiLSTM
            else:
                # BiLSTM not loaded → mock
                mpos, mneg, mneu = _mock_scores(idx)
                bl_result = {
                    "polarity":       pol,
                    "confidence":     round(0.45 + (idx % 5) * 0.05, 2),
                    "score_positive": mpos,
                    "score_negative": mneg,
                    "score_neutral":  mneu,
                    "time_ms":        0,
                }
            # CRF Baseline: real match, None (not detected), or mock
            crf_result = None
            if crf_baseline_model:
                if idx in deberta_to_crf:
                    cm = crf_baseline_aspects[deberta_to_crf[idx]]
                    crf_result = {
                        "polarity":       cm["polarity"].capitalize(),
                        "confidence":     1.0,
                        "score_positive": 1.0 if cm["polarity"] == "positive" else 0.0,
                        "score_negative": 1.0 if cm["polarity"] == "negative" else 0.0,
                        "score_neutral":  1.0 if cm["polarity"] == "neutral" else 0.0,
                        "time_ms":        per_crf_baseline_ms,
                    }
                # else: crf_result stays None → "Not detected"
            else:
                # CRF Baseline not loaded → mock data
                b2, n2, u2 = _mock_scores(idx + 10)
                crf_result = {
                    "polarity":       "—",
                    "confidence":     0.0,
                    "score_positive": b2,
                    "score_negative": n2,
                    "score_neutral":  u2,
                    "time_ms":        0,
                }
            predictions.append({
                "aspect":         asp["text"],
                "crf_confidence": asp["confidence"],
                "deberta_crf":    dc_result,
                "bilstm":         bl_result,
                "crf_baseline":   crf_result,
            })

        # 2) Aspects found ONLY by CRF Baseline (not matched to DeBERTa)
        if crf_baseline_model:
            for j, ca in enumerate(crf_baseline_aspects):
                if j in matched_crf_indices:
                    continue
                crf_result = {
                    "polarity":       ca["polarity"].capitalize(),
                    "confidence":     1.0,
                    "score_positive": 1.0 if ca["polarity"] == "positive" else 0.0,
                    "score_negative": 1.0 if ca["polarity"] == "negative" else 0.0,
                    "score_neutral":  1.0 if ca["polarity"] == "neutral" else 0.0,
                    "time_ms":        per_crf_baseline_ms,
                }
                predictions.append({
                    "aspect":         ca["text"],
                    "crf_confidence": None,
                    "deberta_crf":    None,
                    "bilstm":         None,
                    "crf_baseline":   crf_result,
                })

        # 3) Aspects found ONLY by BiLSTM (not matched to DeBERTa)
        if bilstm_model:
            for j, ba in enumerate(bilstm_aspects):
                if j in matched_bilstm_indices:
                    continue
                bl_result = {
                    "polarity":       ba["polarity"].capitalize(),
                    "confidence":     ba["confidence"],
                    "score_positive": ba["score_positive"],
                    "score_negative": ba["score_negative"],
                    "score_neutral":  ba["score_neutral"],
                    "time_ms":        per_bilstm_ms,
                }
                predictions.append({
                    "aspect":         ba["text"],
                    "crf_confidence": None,
                    "deberta_crf":    None,
                    "bilstm":         bl_result,
                    "crf_baseline":   None,
                })

        return {
            "ok":           True,
            "tagged_words": tagged_words,
            "crf_ms":       crf_ms,
            "predictions":  predictions,
            "total_ms":     round((time.time() - t_total) * 1000, 1),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/api/translate", methods=["POST"])
def api_translate():
    """AJAX: dịch văn bản tiếng Việt → tiếng Anh."""
    data = request.get_json(force=True, silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "error": "Thiếu text."})
    translated, original, engine = translate_to_english(text)
    if original:
        return jsonify({"ok": True, "translated": translated, "original": original, "engine": engine})
    return jsonify({"ok": True, "translated": text, "original": None, "engine": None})


@app.route("/api/debug/translate", methods=["GET"])
def api_debug_translate():
    """Debug: kiểm tra cả Google Translate và Perplexity API."""
    api_key = os.environ.get("PERPLEXITY_API_KEY", "")
    info = {
        "perplexity_key_set": bool(api_key),
        "perplexity_key_preview": (api_key[:8] + "…") if api_key else None,
    }
    # Thử Google (primary)
    try:
        resp = requests.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "auto", "tl": "en", "dt": "t", "q": "Xin chào"},
            timeout=10,
        )
        data = resp.json()
        info["google_status"]  = resp.status_code
        info["google_result"]  = "".join(seg[0] for seg in data[0] if seg[0]).strip()
    except Exception as exc:
        info["google_error"] = str(exc)
    # Thử Perplexity (fallback)
    if api_key:
        try:
            resp = requests.post(
                "https://api.perplexity.ai/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": "sonar",
                    "messages": [
                        {"role": "system", "content": "Translate to English. Return ONLY the translation."},
                        {"role": "user", "content": "Xin chào"},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 32,
                },
                timeout=15,
            )
            body = resp.json()
            info["perplexity_status"] = resp.status_code
            if resp.ok:
                info["perplexity_result"] = body["choices"][0]["message"]["content"].strip()
            else:
                info["perplexity_error"] = body
        except Exception as exc:
            info["perplexity_error"] = str(exc)
    return jsonify(info)


@app.route("/api/example", methods=["GET"])
def api_example():
    """Lấy ngẫu nhiên một câu từ test 2016 theo tiêu chí: positive, negative, neutral, multi."""
    criteria = (request.args.get("criteria") or "").strip().lower()
    if criteria not in EXAMPLE_BUCKETS or not EXAMPLE_BUCKETS[criteria]:
        return {"ok": False, "sentence": None}, 404
    sentence = random.choice(EXAMPLE_BUCKETS[criteria])
    return {"ok": True, "sentence": sentence}


@app.route("/", methods=["GET", "POST"])
def home():
    result         = None
    sentence       = None
    translated_from = None

    if request.method == "POST":
        sentence        = request.form.get("sentence", "").strip()
        translated_from = request.form.get("translated_from", "").strip() or None
        if sentence:
            # Auto-translate Vietnamese → English if not already translated by user
            if not translated_from:
                sentence, translated_from, _ = translate_to_english(sentence)
            result = run_pipeline(sentence)

    return render_template(
        "home.html",
        active="home",
        result=result,
        sentence=sentence,
        translated_from=translated_from,
        example_buttons=_example_buttons_with_data(),
        crf_baseline_active=crf_baseline_model is not None,
        bilstm_active=bilstm_model is not None,
    )


@app.route("/about")
def about():
    return render_template("about.html", active="about")


# ── XAI Routes ───────────────────────────────────────────────────────────────

@app.route("/xai", methods=["GET", "POST"])
def xai_page():
    """Trang Explainable AI — chạy 3 phương pháp XAI trên câu đầu vào."""
    xai_result = None
    sentence = None

    if request.method == "POST":
        sentence = request.form.get("sentence", "").strip()
        if sentence:
            sentence_lower = sentence.lower()
            try:
                t0 = time.time()

                # 1. LIME
                lime_result = lime_explainer.explain(sentence_lower)

                # 2. Attention
                attn_result = attention_explainer.explain(sentence_lower)

                # 3. CRF Transitions
                crf_trans = crf_transition_explainer.get_transition_matrix()
                crf_bio = crf_transition_explainer.get_bio_validity_scores()
                crf_top = crf_transition_explainer.get_top_transitions(k=10)

                # 4. SHAP
                shap_result = shap_explainer.explain(sentence_lower, num_samples=64)

                total_ms = round((time.time() - t0) * 1000, 1)

                xai_result = {
                    "ok": True,
                    "lime": lime_result,
                    "attention": attn_result,
                    "crf_transitions": crf_trans,
                    "crf_bio_validity": crf_bio,
                    "crf_top_transitions": crf_top,
                    "shap": shap_result,
                    "total_ms": total_ms,
                }
            except Exception as exc:
                xai_result = {"ok": False, "error": str(exc)}

    # CRF data luôn có sẵn (không cần câu input)
    crf_static = None
    try:
        crf_static = {
            "transitions": crf_transition_explainer.get_transition_matrix(),
            "bio_validity": crf_transition_explainer.get_bio_validity_scores(),
        }
    except Exception:
        pass

    return render_template(
        "xai.html",
        active="xai",
        xai_result=xai_result,
        sentence=sentence,
        crf_static=crf_static,
        example_buttons=_example_buttons_with_data(),
    )



# ── Scraper Routes ────────────────────────────────────────────────────────────

@app.route("/scraper", methods=["GET"])
def scraper_page():
    """Trang cào dữ liệu Google Maps."""
    return render_template("scraper.html", active="scraper")


@app.route("/api/scraper/run", methods=["POST"])
def api_scraper_run():
    """AJAX endpoint: chạy Apify scraper và trả kết quả JSON."""
    import importlib.util, sys as _sys
    _scraper_path = Path(__file__).parent / "scraper.py"
    if "webapp.scraper" not in _sys.modules:
        spec = importlib.util.spec_from_file_location("webapp.scraper", _scraper_path)
        mod  = importlib.util.module_from_spec(spec)
        _sys.modules["webapp.scraper"] = mod
        spec.loader.exec_module(mod)
    scrape_google_maps = _sys.modules["webapp.scraper"].scrape_google_maps

    data = request.get_json(force=True, silent=True) or {}

    url         = (data.get("url") or "").strip() or None
    query       = (data.get("query") or "").strip() or None
    location    = (data.get("location") or "").strip() or None
    max_reviews = int(data.get("max_reviews") or 25)
    max_places  = int(data.get("max_places") or 1)
    language    = data.get("language") or "en"
    reviews_sort = data.get("reviews_sort") or "newest"
    reviews_filter = (data.get("reviews_filter") or "").strip()
    reviews_origin = data.get("reviews_origin") or "all"
    reviews_start_date = (data.get("reviews_start_date") or "").strip() or None
    search_matching = data.get("search_matching") or "all"
    place_min_stars = data.get("place_min_stars") or ""
    skip_closed = bool(data.get("skip_closed", False))

    # Giới hạn an toàn
    max_reviews = min(max(max_reviews, 1), 200)
    max_places = min(max(max_places, 1), 50)

    result = scrape_google_maps(
        url=url,
        query=query,
        location=location,
        max_reviews=max_reviews,
        max_places=max_places,
        language=language,
        reviews_sort=reviews_sort,
        reviews_filter=reviews_filter,
        reviews_origin=reviews_origin,
        reviews_start_date=reviews_start_date,
        search_matching=search_matching,
        place_min_stars=place_min_stars,
        skip_closed=skip_closed,
    )
    return jsonify(result)


def _run_single_model(sentence: str, model: str) -> dict:
    """Chạy chỉ một model được chọn, trả về format tương thích với run_pipeline."""
    t0 = time.time()
    predictions: list = []
    tagged_words: list = []
    try:
        if model == "bilstm":
            tagged_words, aspects, ms = extract_aspects_bilstm(sentence)
            per_ms = round(ms / len(aspects), 1) if aspects else 0.0
            for a in aspects:
                predictions.append({
                    "aspect":         a["text"],
                    "crf_confidence": None,
                    "deberta_crf":    None,
                    "bilstm": {
                        "polarity":       a["polarity"].capitalize(),
                        "confidence":     a["confidence"],
                        "score_positive": a["score_positive"],
                        "score_negative": a["score_negative"],
                        "score_neutral":  a["score_neutral"],
                        "time_ms":        per_ms,
                    },
                    "crf_baseline":   None,
                })
        elif model == "crf_baseline":
            aspects, ms = extract_aspects_crf_baseline(sentence)
            per_ms = round(ms / len(aspects), 1) if aspects else 0.0
            for a in aspects:
                pol = a["polarity"]
                predictions.append({
                    "aspect":         a["text"],
                    "crf_confidence": None,
                    "deberta_crf":    None,
                    "bilstm":         None,
                    "crf_baseline": {
                        "polarity":       pol.capitalize(),
                        "confidence":     1.0,
                        "score_positive": 1.0 if pol == "positive" else 0.0,
                        "score_negative": 1.0 if pol == "negative" else 0.0,
                        "score_neutral":  1.0 if pol == "neutral"  else 0.0,
                        "time_ms":        per_ms,
                    },
                })
        else:  # deberta_crf (mặc định)
            tagged_words, aspects, ms = extract_aspects(sentence)
            per_ms = round(ms / len(aspects), 1) if aspects else 0.0
            for a in aspects:
                pol = a["polarity"].capitalize()
                predictions.append({
                    "aspect":         a["text"],
                    "crf_confidence": a["confidence"],
                    "deberta_crf": {
                        "polarity":       pol,
                        "confidence":     a["confidence"],
                        "score_positive": a["score_positive"],
                        "score_negative": a["score_negative"],
                        "score_neutral":  a["score_neutral"],
                        "time_ms":        per_ms,
                    },
                    "bilstm":         None,
                    "crf_baseline":   None,
                })
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    return {
        "ok":           True,
        "model":        model,
        "tagged_words": tagged_words,
        "predictions":  predictions,
        "total_ms":     round((time.time() - t0) * 1000, 1),
    }


@app.route("/api/scraper/analyze", methods=["POST"])
def api_scraper_analyze():
    """AJAX: chạy ABSA pipeline trên một review text."""
    data  = request.get_json(force=True, silent=True) or {}
    text  = (data.get("text")  or "").strip()
    model = (data.get("model") or "deberta_crf").strip()
    if model not in ("deberta_crf", "bilstm", "crf_baseline"):
        model = "deberta_crf"
    if not text:
        return jsonify({"ok": False, "error": "Thiếu text."})

    # Auto-translate Vietnamese → English before ABSA
    text_for_model, original_vi, trans_engine = translate_to_english(text)
    result = _run_single_model(text_for_model, model)
    if original_vi:
        result["original_text"]      = original_vi
        result["translated_text"]    = text_for_model
        result["translation_engine"] = trans_engine
    return jsonify(result)


# ── Run ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8386)
