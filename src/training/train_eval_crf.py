"""
Training & Evaluation script cho CRF Baseline (ABSA — 7-label BIO).

BASELINE TRUYỀN THỐNG — KHÔNG dùng deep learning, chạy trên CPU.

Cách chạy:
    python src/training/train_eval_crf.py --config configs/crf_baseline_restaurants.yaml

Cách chạy (local, không cần Kaggle):
    python src/training/train_eval_crf.py --config configs/crf_baseline_restaurants.yaml \
        --train_path data/processed/unified/shared/restaurants_train_shared.json \
        --val_path data/processed/unified/shared/restaurants_val_shared.json \
        --test_path data/processed/unified/shared/restaurants_test_shared.json

Yêu cầu: pip install sklearn-crfsuite nltk seqeval joblib
"""

import argparse
import json
import time
from pathlib import Path

import yaml
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.crf_baseline.crf_baseline import (
    CRFBaseline,
    load_shared_json,
    ID2LABEL,
)
from src.evaluation.eval_unified import (
    absa_span_f1,
    exact_set_match,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate_crf(
    model: CRFBaseline,
    data: list[tuple[list[str], list[str]]],
    split_name: str = "test",
    verbose: bool = True,
) -> dict:
    """
    Evaluate CRF trên 1 split.

    Returns:
        dict: span_f1, precision, recall, exact_match, per-type F1
    """
    # Predict
    predictions = model.predict(data)

    # Gold labels
    gold_labels = [bio for _, bio in data]

    # ABSA Span-F1
    span_metrics = absa_span_f1(predictions, gold_labels, verbose=verbose)

    # Exact Set Match
    esm_metrics = exact_set_match(predictions, gold_labels)

    # Token-level accuracy
    n_correct, n_total = 0, 0
    for pred, gold in zip(predictions, gold_labels):
        for p, g in zip(pred, gold):
            n_total += 1
            n_correct += int(p == g)
    token_acc = n_correct / n_total if n_total > 0 else 0.0

    result = {
        "span_f1":     span_metrics["f1"],
        "precision":   span_metrics["precision"],
        "recall":      span_metrics["recall"],
        "token_acc":   token_acc,
        "exact_match": esm_metrics["exact_match"],
    }

    # Per-type F1
    for key in ["f1_pos", "f1_neg", "f1_neu", "precision_pos", "recall_pos",
                "precision_neg", "recall_neg", "precision_neu", "recall_neu"]:
        if key in span_metrics:
            result[key] = span_metrics[key]

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"[{split_name.upper()}] CRF Baseline Results:")
        print(f"  ABSA Span-F1:    {result['span_f1']:.4f}")
        print(f"  Precision:       {result['precision']:.4f}")
        print(f"  Recall:          {result['recall']:.4f}")
        print(f"  Token Accuracy:  {result['token_acc']:.4f}")
        print(f"  Exact Set Match: {result['exact_match']:.4f}")

        for sentiment in ["pos", "neg", "neu"]:
            f1_key = f"f1_{sentiment}"
            if f1_key in result:
                print(f"  F1_{sentiment.upper()}:          {result[f1_key]:.4f}")

        print(f"{'=' * 60}")

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(config_path: str, overrides: dict | None = None):
    cfg = load_config(config_path)

    # Apply overrides (e.g., local paths)
    if overrides:
        for key, val in overrides.items():
            if val is not None:
                cfg["data"][key] = val

    print(f"{'=' * 60}")
    print(f"CRF Baseline — Traditional ML (non-neural)")
    print(f"Domain: {cfg['domain']}")
    print(f"{'=' * 60}")

    # ── Load data ──────────────────────────────────────────────────────────
    print(f"\n[1/4] Loading data...")
    t0 = time.time()

    train_data = load_shared_json(cfg["data"]["train_path"])
    val_data   = load_shared_json(cfg["data"]["val_path"])
    test_data  = load_shared_json(cfg["data"]["test_path"])

    print(f"  Train: {len(train_data):,} sentences")
    print(f"  Val:   {len(val_data):,} sentences")
    print(f"  Test:  {len(test_data):,} sentences")
    print(f"  Loaded in {time.time() - t0:.1f}s")

    # ── Train CRF ─────────────────────────────────────────────────────────
    print(f"\n[2/4] Training CRF...")
    t0 = time.time()

    mp = cfg.get("model_params", {})
    model = CRFBaseline(
        c1=mp.get("c1", 0.1),
        c2=mp.get("c2", 0.1),
        max_iterations=mp.get("max_iterations", 200),
        context_window=mp.get("context_window", 2),
        algorithm=mp.get("algorithm", "lbfgs"),
    )
    model.fit(train_data, verbose=True)

    train_time = time.time() - t0
    print(f"  Training time: {train_time:.1f}s")

    # ── Save model ────────────────────────────────────────────────────────
    model_path = cfg["output"]["model_path"]
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)

    # ── Evaluate ──────────────────────────────────────────────────────────
    print(f"\n[3/4] Evaluating on VAL set...")
    val_results = evaluate_crf(model, val_data, split_name="val", verbose=True)

    print(f"\n[4/4] Evaluating on TEST set...")
    test_results = evaluate_crf(model, test_data, split_name="test", verbose=True)

    # ── Save results ──────────────────────────────────────────────────────
    result_dir = Path(cfg["output"]["result_dir"])
    result_dir.mkdir(parents=True, exist_ok=True)

    all_results = {
        "model": "crf_baseline",
        "domain": cfg["domain"],
        "training_time_sec": round(train_time, 2),
        "train_size": len(train_data),
        "val_size": len(val_data),
        "test_size": len(test_data),
        "model_params": mp,
        "val": val_results,
        "test": test_results,
    }

    result_path = result_dir / "crf_baseline_results.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n[Done] Results saved to {result_path}")

    # ── Summary table ─────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"SUMMARY — CRF Baseline")
    print(f"{'=' * 60}")
    print(f"{'Metric':<20s} {'Val':>10s} {'Test':>10s}")
    print(f"{'-' * 42}")
    for metric in ["span_f1", "precision", "recall", "token_acc", "exact_match"]:
        v = val_results.get(metric, 0.0)
        t = test_results.get(metric, 0.0)
        print(f"{metric:<20s} {v:>10.4f} {t:>10.4f}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train & evaluate CRF Baseline (traditional ML)"
    )
    parser.add_argument(
        "--config", required=True,
        help="Đường dẫn tới file YAML config (crf_baseline_restaurants.yaml)",
    )
    parser.add_argument(
        "--train_path", type=str, default=None,
        help="Override train_path trong config (dùng cho local)",
    )
    parser.add_argument(
        "--val_path", type=str, default=None,
        help="Override val_path trong config (dùng cho local)",
    )
    parser.add_argument(
        "--test_path", type=str, default=None,
        help="Override test_path trong config (dùng cho local)",
    )
    args = parser.parse_args()

    overrides = {
        "train_path": args.train_path,
        "val_path": args.val_path,
        "test_path": args.test_path,
    }
    # Remove None entries
    overrides = {k: v for k, v in overrides.items() if v is not None}

    main(args.config, overrides=overrides if overrides else None)
