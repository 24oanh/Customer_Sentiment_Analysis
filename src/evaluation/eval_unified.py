"""
Evaluation utilities cho Unified Sequence Labeling (ABSA — 7-label BIO).

Tính các metrics:
  - ABSA Span-F1: prediction đúng khi CẢ span boundary VÀ sentiment đều khớp
  - Per-sentiment F1: F1 riêng cho POS, NEG, NEU
  - Token-level accuracy
  - seqeval classification report (chi tiết per-entity)

Cách dùng:
    from src.evaluation.eval_unified import evaluate_unified, absa_span_f1

    # Từ seqeval labels (strings)
    metrics = absa_span_f1(pred_labels, true_labels)

    # Từ model + dataloader
    metrics = evaluate_unified(model, dataloader, device)
"""

from seqeval.metrics import (
    f1_score as span_f1_score,
    precision_score as span_precision,
    recall_score as span_recall,
    classification_report,
)
from sklearn.metrics import confusion_matrix as sk_confusion_matrix

LABEL2ID = {
    "O": 0,
    "B-POS": 1, "I-POS": 2,
    "B-NEG": 3, "I-NEG": 4,
    "B-NEU": 5, "I-NEU": 6,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
IGNORE_INDEX = -100


# ──────────────────────────────────────────────────────────────────────────────
# ABSA Span-F1 (seqeval-based)
# ──────────────────────────────────────────────────────────────────────────────

def absa_span_f1(
    all_preds: list[list[str]],
    all_trues: list[list[str]],
    verbose: bool = False,
) -> dict:
    """
    Tính ABSA Span-F1 từ seqeval-format labels.

    seqeval đã tự extract entities (spans) và so sánh exact match
    bao gồm cả entity type (POS/NEG/NEU) → đây chính là ABSA Span-F1.

    Args:
        all_preds: list[list[str]] — e.g. [["O", "B-POS", "I-POS", "O"]]
        all_trues: list[list[str]]
        verbose:   in classification report

    Returns:
        dict: precision, recall, f1, per-type F1
    """
    metrics = {
        "precision": span_precision(all_trues, all_preds),
        "recall":    span_recall(all_trues, all_preds),
        "f1":        span_f1_score(all_trues, all_preds),
    }

    # Per-type F1 (POS, NEG, NEU) — dùng classification_report(output_dict=True)
    try:
        report_dict = classification_report(all_trues, all_preds, output_dict=True, digits=4)
        for entity_type in ("POS", "NEG", "NEU"):
            if entity_type in report_dict:
                metrics[f"f1_{entity_type.lower()}"]        = report_dict[entity_type]["f1-score"]
                metrics[f"precision_{entity_type.lower()}"] = report_dict[entity_type]["precision"]
                metrics[f"recall_{entity_type.lower()}"]    = report_dict[entity_type]["recall"]
    except Exception:
        pass

    if verbose:
        print("\n" + classification_report(all_trues, all_preds, digits=4))

    return metrics


# ──────────────────────────────────────────────────────────────────────────────
# Custom span extractor (backup — không phụ thuộc seqeval)
# ──────────────────────────────────────────────────────────────────────────────

def extract_spans(label_seq: list[str]) -> set[tuple[int, int, str]]:
    """
    Trích xuất tất cả spans từ BIO label sequence.

    Returns:
        set of (start_idx, end_idx, entity_type)
        ví dụ: {(1, 2, "POS"), (5, 5, "NEG")}
    """
    spans = set()
    start = None
    current_type = None

    for i, label in enumerate(label_seq):
        if label.startswith("B-"):
            # Close span trước đó (nếu có)
            if start is not None:
                spans.add((start, i - 1, current_type))
            start = i
            current_type = label[2:]   # "POS", "NEG", "NEU"
        elif label.startswith("I-"):
            ent_type = label[2:]
            if start is None or ent_type != current_type:
                # I- mà không có B- hoặc khác type → close span cũ, coi như B- mới
                if start is not None:
                    spans.add((start, i - 1, current_type))
                start = i
                current_type = ent_type
        else:
            # "O" → close span
            if start is not None:
                spans.add((start, i - 1, current_type))
                start = None
                current_type = None

    # Close span cuối cùng
    if start is not None:
        spans.add((start, len(label_seq) - 1, current_type))

    return spans


def manual_absa_span_f1(
    all_preds: list[list[str]],
    all_trues: list[list[str]],
) -> dict:
    """
    Tính ABSA Span-F1 thủ công (không dùng seqeval).
    Prediction đúng khi: span boundary KHỚP + entity type KHỚP.
    """
    tp = fp = fn = 0

    for pred_seq, true_seq in zip(all_preds, all_trues):
        pred_spans = extract_spans(pred_seq)
        true_spans = extract_spans(true_seq)

        tp += len(pred_spans & true_spans)
        fp += len(pred_spans - true_spans)
        fn += len(true_spans - pred_spans)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    return {
        "precision": precision,
        "recall":    recall,
        "f1":        f1,
        "tp": tp, "fp": fp, "fn": fn,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Exact Set Match
# ──────────────────────────────────────────────────────────────────────────────

def exact_set_match(
    all_preds: list[list[str]],
    all_trues: list[list[str]],
) -> dict:
    """
    Đánh giá theo Exact Set Match: câu chỉ đúng khi tập aspect-sentiment
    predict KHỚP HOÀN TOÀN với gold (không thừa, không thiếu span nào).

    Returns:
        dict: exact_match (tỉ lệ câu đúng hoàn toàn),
              n_exact (số câu đúng),
              n_total (tổng số câu),
              n_no_aspect (số câu gold không có aspect — luôn match nếu pred cũng rỗng)
    """
    n_exact = 0
    n_no_aspect = 0

    for pred_seq, true_seq in zip(all_preds, all_trues):
        pred_spans = extract_spans(pred_seq)
        true_spans = extract_spans(true_seq)
        if not true_spans:
            n_no_aspect += 1
        if pred_spans == true_spans:
            n_exact += 1

    n_total = len(all_preds)
    return {
        "exact_match":   n_exact / n_total if n_total > 0 else 0.0,
        "n_exact":       n_exact,
        "n_total":       n_total,
        "n_no_aspect":   n_no_aspect,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Full model evaluation
# ──────────────────────────────────────────────────────────────────────────────

def decode_batch(
    pred_ids_list: list[list[int]],
    true_ids_tensor,
) -> tuple[list, list]:
    """Chuyển int predictions → str labels, loại bỏ IGNORE_INDEX."""
    import torch
    if isinstance(true_ids_tensor, torch.Tensor):
        true_ids_tensor = true_ids_tensor.tolist()

    all_preds, all_trues = [], []
    for preds, trues in zip(pred_ids_list, true_ids_tensor):
        pred_bio, true_bio = [], []
        for p, t in zip(preds, trues):
            if t == IGNORE_INDEX:
                continue
            pred_bio.append(ID2LABEL.get(p, "O"))
            true_bio.append(ID2LABEL.get(t, "O"))
        all_preds.append(pred_bio)
        all_trues.append(true_bio)
    return all_preds, all_trues


def evaluate_unified(
    model, dataloader, device,
    verbose: bool = False,
    return_details: bool = False,
) -> dict:
    """
    Chạy eval trên model unified + dataloader.

    Args:
        return_details: nếu True, trả thêm confusion_matrix, classification
                        report, và raw predictions để phục vụ EvaluationLogger.

    Returns:
        dict: loss, span_f1, precision, recall, token_acc
              + confusion_matrix, confusion_labels, per_type_report (khi return_details=True)
    """
    import torch

    model.eval()
    all_preds, all_trues = [], []
    total_loss = 0.0
    n_correct, n_total = 0, 0

    # Token-level flat lists cho confusion matrix
    flat_pred_ids = []
    flat_true_ids = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            loss, pred_ids = model(
                input_ids, attention_mask, labels=labels, decode=True
            )
            total_loss += loss.item()

            batch_preds, batch_trues = decode_batch(pred_ids, labels.cpu())
            all_preds.extend(batch_preds)
            all_trues.extend(batch_trues)

            for pred_seq, true_seq in zip(pred_ids, labels.cpu().tolist()):
                for p, t in zip(pred_seq, true_seq):
                    if t == IGNORE_INDEX:
                        continue
                    n_total   += 1
                    n_correct += int(p == t)
                    flat_pred_ids.append(p)
                    flat_true_ids.append(t)

    span_metrics = absa_span_f1(all_preds, all_trues, verbose=verbose)
    esm_metrics  = exact_set_match(all_preds, all_trues)

    result = {
        "loss":        total_loss / max(len(dataloader), 1),
        "span_f1":     span_metrics["f1"],
        "precision":   span_metrics["precision"],
        "recall":      span_metrics["recall"],
        "token_acc":   n_correct / n_total if n_total > 0 else 0.0,
        "exact_match": esm_metrics["exact_match"],
    }

    # Forward per-type metrics (f1_pos, f1_neg, f1_neu, precision_*, recall_*)
    for key in span_metrics:
        if key not in result:
            result[key] = span_metrics[key]

    if return_details:
        # Confusion matrix (token-level, 7 classes)
        label_names = list(LABEL2ID.keys())   # ["O","B-POS","I-POS",...]
        label_ids   = list(LABEL2ID.values())  # [0, 1, 2, ...]
        cm = sk_confusion_matrix(
            flat_true_ids, flat_pred_ids, labels=label_ids
        )
        result["confusion_matrix"] = cm.tolist()
        result["confusion_labels"] = label_names

        # Classification report (seqeval — span-level)
        report_text = classification_report(all_trues, all_preds, digits=4)
        result["per_type_report"] = report_text

    return result
