"""
Test Evaluation Script cho Unified Sequence Labeling (ABSA — 7-label BIO).

Chạy evaluation trên TEST SET với đầy đủ metrics:
  - Span F1, Precision, Recall (seqeval)
  - Confusion Matrix (token-level 7x7)
  - Classification Report (per-entity)
  - Inference time, throughput
  - Model params, size, GPU memory

Output:
  - JSON chi tiết  -> outputs/results/{model_type}/{run_id}_eval_results.json
  - CSV tóm tắt    -> outputs/results/{model_type}/{run_id}_eval_summary.csv

Cách chạy:
    python src/evaluation/test_unified.py \\
        --config configs/deberta_unified_restaurants.yaml \\
        --checkpoint outputs/checkpoints/deberta_unified/best.pt

    python src/evaluation/test_unified.py \\
        --config configs/bilstm_unified_restaurants.yaml \\
        --checkpoint outputs/checkpoints/bilstm_unified/best.pt
"""

import argparse
import os
import sys
import time
from pathlib import Path

import torch
import yaml

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.data.unified_dataset import (
    LABEL2ID, ID2LABEL, IGNORE_INDEX, NUM_LABELS,
    build_transformer_dataloader, build_bilstm_dataloader,
    build_vocab_from_csv, load_glove_embeddings,
)
from src.evaluation.eval_unified import evaluate_unified
from src.utils.eval_logger import EvaluationLogger
from src.utils.seed import set_seed


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def count_parameters(model) -> tuple[int, int]:
    """Trả về (total_params, trainable_params)."""
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def get_model_size_mb(model) -> float:
    """Tính kích thước model (MB) từ state_dict."""
    param_size = sum(
        p.nelement() * p.element_size() for p in model.parameters()
    )
    buffer_size = sum(
        b.nelement() * b.element_size() for b in model.buffers()
    )
    return (param_size + buffer_size) / (1024 ** 2)


# ─────────────────────────────────────────────────────────────────────────────
# Build model (tái sử dụng từ train_unified.py)
# ─────────────────────────────────────────────────────────────────────────────

def build_bilstm_model(cfg, vocab, device):
    """Tạo BiLSTMUnifiedASC."""
    from src.models.bilstm_attention.model_unified import BiLSTMUnifiedASC

    mp = cfg["model_params"]
    model = BiLSTMUnifiedASC(
        vocab_size=len(vocab),
        embedding_dim=mp.get("embedding_dim", 300),
        hidden_size=mp.get("hidden_size", 256),
        num_layers=mp.get("num_layers", 2),
        bidirectional=mp.get("bidirectional", True),
        dropout=mp.get("dropout", 0.5),
        num_labels=mp.get("num_labels", NUM_LABELS),
        padding_idx=0,
        freeze_embedding=mp.get("freeze_embedding", True),
        use_attention=mp.get("use_attention", True),
        num_attention_heads=mp.get("num_attention_heads", 4),
    )

    glove_path = mp.get("embedding_path")
    if glove_path and Path(glove_path).exists():
        glove_weight = load_glove_embeddings(
            glove_path, vocab, mp.get("embedding_dim", 300)
        )
        model.load_pretrained_embeddings(glove_weight)

    return model.to(device)


def build_transformer_model(cfg, device):
    """Tạo TransformerCRF unified."""
    from src.models.transformer_crf.model import TransformerCRF

    mp = cfg["model_params"]

    cw = mp.get("class_weights", None)
    if isinstance(cw, str):
        cw = None

    model = TransformerCRF(
        pretrained_model    = mp["pretrained_model"],
        num_labels          = mp.get("num_labels", NUM_LABELS),
        dropout             = mp.get("dropout", 0.1),
        hidden_dropout_prob = mp.get("hidden_dropout_prob", mp.get("dropout", 0.1)),
        use_attention       = mp.get("use_attention", False),
        num_attention_heads = mp.get("num_attention_heads", 8),
        label_smoothing     = mp.get("label_smoothing", 0.0),
        class_weights       = cw,
        use_focal_loss      = mp.get("use_focal_loss", False),
        focal_gamma         = mp.get("focal_gamma", 2.0),
        auxiliary_loss_weight = mp.get("auxiliary_loss_weight", None),
        emission_scale      = mp.get("emission_scale", 1.0),
    )
    return model.to(device)


# ─────────────────────────────────────────────────────────────────────────────
# Main test function
# ─────────────────────────────────────────────────────────────────────────────

def test(config_path: str, checkpoint_path: str):
    cfg = load_config(config_path)
    set_seed(cfg["seed"])

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_type = cfg["model"]
    is_bilstm  = "bilstm" in model_type

    print(f"{'=' * 65}")
    print(f"  TEST EVALUATION — {model_type}")
    print(f"  Device: {DEVICE}")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"{'=' * 65}")

    # ── Build test dataloader ─────────────────────────────────────────────────
    test_path = cfg["data"].get("test_path")
    if not test_path:
        raise ValueError("Config thiếu 'data.test_path'!")

    if is_bilstm:
        vocab = build_vocab_from_csv([
            cfg["data"]["train_path"],
            cfg["data"]["val_path"],
        ])
        test_loader = build_bilstm_dataloader(
            test_path, vocab,
            max_len=cfg["data"]["max_seq_len"],
            batch_size=cfg["data"]["batch_size"],
            shuffle=False, num_workers=cfg["data"]["num_workers"],
        )
        model = build_bilstm_model(cfg, vocab, DEVICE)
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            cfg["model_params"]["pretrained_model"]
        )
        test_loader = build_transformer_dataloader(
            test_path, tokenizer,
            max_len=cfg["data"]["max_seq_len"],
            batch_size=cfg["data"]["batch_size"],
            shuffle=False, num_workers=cfg["data"]["num_workers"],
        )
        model = build_transformer_model(cfg, DEVICE)

    # ── Load checkpoint ───────────────────────────────────────────────────────
    print(f"\nLoading checkpoint: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    print("✓ Checkpoint loaded successfully.")

    # ── Model info ─────────────────────────────────────────────────────────────
    total_params, trainable_params = count_parameters(model)
    model_size_mb = get_model_size_mb(model)
    print(f"  Total params:     {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")
    print(f"  Model size:       {model_size_mb:.2f} MB")

    # ── GPU memory reset ──────────────────────────────────────────────────────
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(DEVICE)
        torch.cuda.synchronize()

    # ── Warm-up (1 batch) ─────────────────────────────────────────────────────
    print("\nWarm-up inference (1 batch)...")
    model.eval()
    with torch.no_grad():
        warmup_batch = next(iter(test_loader))
        _ = model(
            warmup_batch["input_ids"].to(DEVICE),
            warmup_batch["attention_mask"].to(DEVICE),
            labels=warmup_batch["labels"].to(DEVICE),
            decode=True,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # ── Timed evaluation ──────────────────────────────────────────────────────
    print("Running full test evaluation...")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(DEVICE)

    t_start = time.perf_counter()
    metrics = evaluate_unified(
        model, test_loader, DEVICE,
        verbose=True, return_details=True,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_end = time.perf_counter()

    inference_time = t_end - t_start
    num_samples = len(test_loader.dataset)

    # ── Peak GPU memory ───────────────────────────────────────────────────────
    peak_gpu_mb = None
    if torch.cuda.is_available():
        peak_gpu_mb = torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)

    # ── Assemble all metrics ──────────────────────────────────────────────────
    metrics.update({
        "inference_time_sec":           round(inference_time, 4),
        "inference_time_per_sample_ms": round(inference_time / max(num_samples, 1) * 1000, 4),
        "throughput_samples_per_sec":   round(num_samples / max(inference_time, 1e-6), 2),
        "num_test_samples":             num_samples,
        "total_params":                 total_params,
        "trainable_params":             trainable_params,
        "model_size_mb":                round(model_size_mb, 4),
        "checkpoint_path":              str(checkpoint_path),
    })
    if peak_gpu_mb is not None:
        metrics["peak_gpu_memory_mb"] = round(peak_gpu_mb, 4)

    # ── Log results ───────────────────────────────────────────────────────────
    result_dir = cfg["output"].get(
        "result_dir",
        str(Path("outputs/results") / model_type),
    )

    eval_logger = EvaluationLogger(
        result_dir=result_dir,
        run_id=cfg["output"]["run_id"],
        model_name=model_type,
        domain=cfg["domain"],
        config={
            "seed":       cfg["seed"],
            "device":     str(DEVICE),
            "test_path":  test_path,
            "batch_size": cfg["data"]["batch_size"],
            "max_seq_len": cfg["data"]["max_seq_len"],
            **cfg.get("model_params", {}),
        },
    )
    eval_logger.log_results(metrics)

    print("\n Test evaluation hoàn tất!")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test evaluation cho Unified ABSA model"
    )
    parser.add_argument(
        "--config", required=True,
        help="Đường dẫn tới file YAML config "
             "(deberta_unified_restaurants.yaml hoặc bilstm_unified_restaurants.yaml)",
    )
    parser.add_argument(
        "--checkpoint", required=True,
        help="Đường dẫn tới file checkpoint (.pt) của model",
    )
    args = parser.parse_args()
    test(args.config, args.checkpoint)
