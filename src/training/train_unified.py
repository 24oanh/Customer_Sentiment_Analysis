"""
Training loop cho Unified Sequence Labeling (ABSA — 7-label BIO).

Hỗ trợ cả 2 model:
  - bilstm_unified      : BiLSTM + Attention + CRF (GloVe, word-level)
  - deberta_crf_unified : DeBERTa-v3 + CRF (subword, LLRD)

Cách chạy:
    python src/training/train_unified.py --config configs/bilstm_unified_restaurants.yaml
    python src/training/train_unified.py --config configs/deberta_unified_restaurants.yaml

Yêu cầu: pip install pytorch-crf seqeval transformers
"""

import argparse
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.optim import Adam, AdamW
from transformers import (
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.data.unified_dataset import (
    LABEL2ID, ID2LABEL, IGNORE_INDEX, NUM_LABELS,
    build_transformer_dataloader, build_bilstm_dataloader,
    build_vocab_from_csv, load_glove_embeddings,
)
from src.utils.seed import set_seed
from src.utils.logger import TrainingLogger
from src.evaluation.eval_unified import evaluate_unified


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _count_bio_from_aspects(sentence: str, aspects: list[dict], counts: Counter):
    """Dem BIO labels tu character-level aspect spans, word tokenize (dau cau tach rieng)."""
    from src.data.tokenize_utils import tokenize_words_punct_separate

    POLARITY_SUFFIX = {"positive": "POS", "negative": "NEG", "neutral": "NEU"}
    token_spans = [(start, end) for _, start, end in tokenize_words_punct_separate(sentence)]
    aspect_ranges = sorted(
        [(a["from"], a["to"], a["polarity"]) for a in aspects],
        key=lambda x: x[0],
    )

    for c_start, c_end in token_spans:
        matched = False
        for a_start, a_end, pol in aspect_ranges:
            if c_start < a_end and c_end > a_start:
                suffix = POLARITY_SUFFIX.get(pol, "NEU")
                if c_start <= a_start:
                    counts[LABEL2ID[f"B-{suffix}"]] += 1
                else:
                    counts[LABEL2ID[f"I-{suffix}"]] += 1
                matched = True
                break
        if not matched:
            counts[LABEL2ID["O"]] += 1


def compute_class_weights_from_csv(
    csv_path: str,
    max_weight: float = 10.0,
) -> list[float]:
    """
    Tự động tính class weights từ file CSV training (BIO labels).

    Hỗ trợ 2 định dạng CSV:
      - Tokenized CSV: có cột 'bio_labels' (JSON list int)
      - Shared CSV: có cột 'sentence' + 'aspects' (character-level spans)

    Công thức: w_c = n_total / (n_classes * n_c), cap tại max_weight.
    Thứ tự output: [O, B-POS, I-POS, B-NEG, I-NEG, B-NEU, I-NEU]
    """
    label_order = [LABEL2ID[l] for l in ["O", "B-POS", "I-POS", "B-NEG", "I-NEG", "B-NEU", "I-NEU"]]

    import json as _json
    df = pd.read_csv(csv_path)
    counts: Counter = Counter()

    if "bio_labels" in df.columns:
        for bio_str in df["bio_labels"]:
            for label_id in _json.loads(bio_str):
                counts[int(label_id)] += 1
    elif "aspects" in df.columns and "sentence" in df.columns:
        for _, row in df.iterrows():
            aspects = _json.loads(row["aspects"]) if isinstance(row["aspects"], str) else (row["aspects"] or [])
            _count_bio_from_aspects(str(row["sentence"]), aspects, counts)
    else:
        raise ValueError(
            f"CSV '{csv_path}' thieu cot 'bio_labels' hoac ('aspects' + 'sentence'). "
            f"Cot hien co: {list(df.columns)}"
        )

    n_total = sum(counts.values())
    n_classes = NUM_LABELS

    weights = []
    for lid in label_order:
        n_c = counts.get(lid, 0)
        w = min(max_weight, n_total / (n_classes * n_c)) if n_c > 0 else max_weight
        weights.append(round(w, 4))

    label_names = [ID2LABEL[lid] for lid in label_order]
    print("\n[Auto Class Weights] Tính từ training CSV:")
    print(f"  {'Label':8s} {'Count':>10s}   {'Weight':>8s}")
    print(f"  {'-' * 32}")
    for name, lid, w in zip(label_names, label_order, weights):
        print(f"  {name:8s} {counts.get(lid, 0):>10,}   {w:>8.4f}")
    print(f"  class_weights: {weights}")

    return weights


def _save_class_weights_to_config(config_path: str, weights: list[float]):
    """
    Ghi lại class_weights đã tính vào file config YAML.
    Thay thế giá trị 'auto' bằng list số thực để tái sử dụng.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        return

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if "model_params" in cfg:
        cfg["model_params"]["class_weights"] = weights

    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

    print(f"  [Auto Class Weights] Đã ghi vào config: {config_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Transformer optimizer / scheduler
# ─────────────────────────────────────────────────────────────────────────────

def build_transformer_optimizer(model, cfg_training: dict) -> AdamW:
    """AdamW with optional LLRD for transformer-based models."""
    base_lr      = cfg_training["learning_rate"]
    weight_decay = cfg_training.get("weight_decay", 0.01)
    use_llrd     = cfg_training.get("use_llrd", False)
    llrd_decay   = cfg_training.get("llrd_decay", 0.9)

    if not use_llrd:
        no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
        params = [
            {"params": [p for n, p in model.named_parameters()
                        if not any(nd in n for nd in no_decay)],
             "weight_decay": weight_decay},
            {"params": [p for n, p in model.named_parameters()
                        if any(nd in n for nd in no_decay)],
             "weight_decay": 0.0},
        ]
        return AdamW(params, lr=base_lr)

    # LLRD
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    param_groups = []

    encoder = model.encoder
    try:
        num_layers = encoder.config.num_hidden_layers
    except AttributeError:
        num_layers = 12

    emb_lr = base_lr * (llrd_decay ** num_layers)
    for wd_flag, wd_val in [(False, weight_decay), (True, 0.0)]:
        emb_params = [
            p for n, p in encoder.named_parameters()
            if "embeddings" in n and bool(any(nd in n for nd in no_decay)) == wd_flag
        ]
        if emb_params:
            param_groups.append({"params": emb_params, "lr": emb_lr, "weight_decay": wd_val})

    for layer_idx in range(num_layers):
        layer_lr = base_lr * (llrd_decay ** (num_layers - layer_idx - 1))
        for wd_flag, wd_val in [(False, weight_decay), (True, 0.0)]:
            layer_params = [
                p for n, p in encoder.named_parameters()
                if f"layer.{layer_idx}." in n
                and bool(any(nd in n for nd in no_decay)) == wd_flag
            ]
            if layer_params:
                param_groups.append({"params": layer_params, "lr": layer_lr, "weight_decay": wd_val})

    # Top modules (linear, crf, attention)
    top_names = set()
    for n, _ in encoder.named_parameters():
        if not ("embeddings" in n or any(f"layer.{i}." in n for i in range(num_layers))):
            top_names.add(n)

    for wd_flag, wd_val in [(False, weight_decay), (True, 0.0)]:
        top_enc_params = [
            p for n, p in encoder.named_parameters()
            if n in top_names
            and bool(any(nd in n for nd in no_decay)) == wd_flag
        ]
        new_head_params = [
            p for n, p in model.named_parameters()
            if not n.startswith("encoder.")
            and bool(any(nd in n for nd in no_decay)) == wd_flag
        ]
        combined = top_enc_params + new_head_params
        if combined:
            param_groups.append({"params": combined, "lr": base_lr, "weight_decay": wd_val})

    print(f"  LLRD: {len(param_groups)} param groups, "
          f"LR range [{emb_lr:.2e} … {base_lr:.2e}], decay={llrd_decay}")
    return AdamW(param_groups, lr=base_lr)


def build_scheduler(optimizer, cfg_training: dict, total_steps: int):
    """LR scheduler cho transformer:
      - linear: linear warmup + linear decay
      - cosine / linear_warmup_cosine: linear warmup + cosine decay
      - reduce_on_plateau: ReduceLROnPlateau theo metric (epoch-level)
    """
    scheduler_type = cfg_training.get("scheduler_type", "linear")

    # ReduceLROnPlateau dùng ở mức epoch, không cần warmup_steps / total_steps
    if scheduler_type == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=cfg_training.get("plateau_mode", "max"),
            factor=cfg_training.get("lr_scheduler_factor", 0.5),
            patience=cfg_training.get("lr_scheduler_patience", 3),
        )

    warmup_ratio = cfg_training.get("warmup_ratio", 0.1)
    warmup_steps = int(total_steps * warmup_ratio)

    if scheduler_type in ("cosine", "linear_warmup_cosine"):
        # Linear warmup từ 0 đến peak LR, sau đó cosine decay về 0
        return get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

    # Mặc định: linear warmup + linear decay
    return get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Build model
# ─────────────────────────────────────────────────────────────────────────────

def build_bilstm_model(cfg, vocab, device, config_path: str | None = None):
    """Tạo BiLSTMUnifiedASC + load GloVe."""
    from src.models.bilstm_attention.model_unified import BiLSTMUnifiedASC

    mp = cfg["model_params"]

    # Hỗ trợ class_weights: "auto" → tự tính từ train CSV
    cw = mp.get("class_weights", None)
    if cw == "auto":
        cw = compute_class_weights_from_csv(
            cfg["data"]["train_path"],
            max_weight=mp.get("max_class_weight", 10.0),
        )
        mp["class_weights"] = cw
        if config_path is not None:
            _save_class_weights_to_config(config_path, cw)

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
        label_smoothing=mp.get("label_smoothing", 0.0),
        class_weights=cw if isinstance(cw, list) else None,
        auxiliary_loss_weight=mp.get("auxiliary_loss_weight", None),
    )

    # Load GloVe embeddings
    glove_path = mp.get("embedding_path")
    if glove_path and Path(glove_path).exists():
        glove_weight = load_glove_embeddings(
            glove_path, vocab, mp.get("embedding_dim", 300)
        )
        model.load_pretrained_embeddings(glove_weight)

    return model.to(device)


def build_transformer_model(cfg, device, config_path: str | None = None):
    """Tạo TransformerCRF."""
    from src.models.transformer_crf.model import TransformerCRF

    mp = cfg["model_params"]

    # Hỗ trợ class_weights: "auto" → tự tính từ train CSV
    cw = mp.get("class_weights", None)
    if cw == "auto":
        cw = compute_class_weights_from_csv(
            cfg["data"]["train_path"],
            max_weight=mp.get("max_class_weight", 10.0),
        )
        # Ghi lại giá trị thực tế vào cfg để lưu báo cáo
        mp["class_weights"] = cw

        # Ghi class_weights đã tính vào file config YAML
        if config_path is not None:
            _save_class_weights_to_config(config_path, cw)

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
# Main training function
# ─────────────────────────────────────────────────────────────────────────────

def train(config_path: str, resume_from: str | None = None):
    cfg = load_config(config_path)
    set_seed(cfg["seed"])

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_type = cfg["model"]   # "bilstm_unified" or "deberta_crf_unified"
    is_bilstm  = "bilstm" in model_type

    print(f"{'=' * 60}")
    print(f"Unified Training — {model_type}")
    print(f"Device: {DEVICE}")
    print(f"Labels: {list(LABEL2ID.keys())}")
    print(f"{'=' * 60}")

    # ── Output dirs ───────────────────────────────────────────────────────────
    run_id   = cfg["output"]["run_id"]
    ckpt_dir = Path(cfg["output"]["checkpoint_dir"])
    log_dir  = Path(cfg["output"]["log_dir"])
    for d in [ckpt_dir, log_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # ── DataLoaders ───────────────────────────────────────────────────────────
    if is_bilstm:
        # Build vocab từ train + val CSV
        vocab = build_vocab_from_csv([
            cfg["data"]["train_path"],
            cfg["data"]["val_path"],
        ])
        print(f"Vocab size: {len(vocab):,}")

        train_loader = build_bilstm_dataloader(
            cfg["data"]["train_path"], vocab,
            max_len=cfg["data"]["max_seq_len"],
            batch_size=cfg["data"]["batch_size"],
            shuffle=True, num_workers=cfg["data"]["num_workers"],
        )
        val_loader = build_bilstm_dataloader(
            cfg["data"]["val_path"], vocab,
            max_len=cfg["data"]["max_seq_len"],
            batch_size=cfg["data"]["batch_size"],
            shuffle=False, num_workers=cfg["data"]["num_workers"],
        )
        model = build_bilstm_model(cfg, vocab, DEVICE, config_path=config_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            cfg["model_params"]["pretrained_model"]
        )
        train_loader = build_transformer_dataloader(
            cfg["data"]["train_path"], tokenizer,
            max_len=cfg["data"]["max_seq_len"],
            batch_size=cfg["data"]["batch_size"],
            shuffle=True, num_workers=cfg["data"]["num_workers"],
        )
        val_loader = build_transformer_dataloader(
            cfg["data"]["val_path"], tokenizer,
            max_len=cfg["data"]["max_seq_len"],
            batch_size=cfg["data"]["batch_size"],
            shuffle=False, num_workers=cfg["data"]["num_workers"],
        )
        model = build_transformer_model(cfg, DEVICE, config_path=config_path)

    total_params = sum(p.numel() for p in model.parameters())
    trainable    = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {total_params:,} total, {trainable:,} trainable")

    # ── Resume from checkpoint ────────────────────────────────────────────────
    resume_ckpt = resume_from or cfg["training"].get("resume_from")
    if resume_ckpt:
        resume_ckpt = Path(resume_ckpt)
        if resume_ckpt.exists():
            model.load_state_dict(torch.load(resume_ckpt, map_location=DEVICE))
            print(f"[Resume] Loaded checkpoint: {resume_ckpt}")
        else:
            raise FileNotFoundError(f"[Resume] Checkpoint không tìm thấy: {resume_ckpt}")

    # ── Optimizer ─────────────────────────────────────────────────────────────
    num_epochs  = cfg["training"]["num_epochs"]
    accum_steps = max(cfg["training"].get("gradient_accumulation_steps", 1), 1)
    optimizer_steps_per_epoch = len(train_loader) // accum_steps
    total_steps = optimizer_steps_per_epoch * num_epochs

    
    # Head layers (linear, task_attention) và CRF luôn fp32 — xử lý bên trong model.
    # Training loop không dùng outer autocast nữa → không cần GradScaler.
    use_amp       = (not is_bilstm) and DEVICE.type == "cuda" and cfg["training"].get("use_amp", True)
    amp_dtype_str = cfg["training"].get("amp_dtype", "bf16")   # "bf16" hoặc "fp16"

    if amp_dtype_str == "bf16" and use_amp:
        if not torch.cuda.is_bf16_supported():
            print("  [WARN] GPU không hỗ trợ bf16 → tắt AMP hoàn toàn (fp16 gây NaN với DeBERTa-v3)")
            use_amp = False

    # DeBERTa-v3 tuyệt đối không chạy được với fp16 — overflow ngay forward pass đầu tiên
    if use_amp and amp_dtype_str == "fp16":
        _pretrained_name = cfg.get("model_params", {}).get("pretrained_model", "")
        if "deberta" in _pretrained_name.lower():
            print("  [WARN] DeBERTa-v3 + fp16 → tắt AMP (fp16 gây NaN overflow với DeBERTa)")
            use_amp = False

    amp_dtype     = torch.bfloat16 if amp_dtype_str == "bf16" else torch.float16
    amp_scaler    = None   # không cần scaler vì head + CRF luôn fp32

    if is_bilstm:
        lr = cfg["training"]["learning_rate"]
        weight_decay = cfg["training"].get("weight_decay", 0.0)
        optimizer = Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr,
            weight_decay=weight_decay,
        )
        # Warmup + ReduceOnPlateau scheduler
        warmup_epochs = cfg["training"].get("warmup_epochs", 0)
        scheduler_type = cfg["training"].get("lr_scheduler", "reduce_on_plateau")
        if scheduler_type == "reduce_on_plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max",
                patience=cfg["training"].get("lr_scheduler_patience", 3),
                factor=cfg["training"].get("lr_scheduler_factor", 0.5),
            )
        else:
            scheduler = None
        use_plateau = scheduler_type == "reduce_on_plateau"

        # Linear warmup: in warmup phase, scale lr linearly from 0 to base lr
        if warmup_epochs > 0:
            warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1e-2, end_factor=1.0,
                total_iters=warmup_epochs,
            )
            print(f"  Warmup: {warmup_epochs} epochs (linear LR ramp)")
        else:
            warmup_scheduler = None
    else:
        optimizer = build_transformer_optimizer(model, cfg["training"])
        scheduler = build_scheduler(optimizer, cfg["training"], total_steps)
        _sched_type = cfg["training"].get("scheduler_type", "linear")
        use_plateau = _sched_type == "reduce_on_plateau"
        # Truyền amp_dtype vào model — backbone sẽ dùng autocast nội bộ
        if use_amp:
            model.amp_dtype = amp_dtype
            print(f"  AMP: enabled (dtype={amp_dtype_str}, backbone-only, head+CRF fp32)")
        else:
            model.amp_dtype = None

    # ── Logger ────────────────────────────────────────────────────────────────
    logger = TrainingLogger(
        log_dir=str(log_dir),
        run_id=run_id,
        model_name=model_type,
        domain=cfg["domain"],
        config={
            "seed": cfg["seed"],
            "device": str(DEVICE),
            **cfg["training"],
            "class_weights": cfg["model_params"].get("class_weights"),
            "use_focal_loss": cfg["model_params"].get("use_focal_loss"),
            "focal_gamma":    cfg["model_params"].get("focal_gamma"),
        },
        primary_metric_name="val_span_f1",
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_f1 = 0.0
    best_ckpt   = None
    best_epoch  = 1
    patience    = cfg["training"].get("early_stopping_patience", 5)
    no_improve  = 0

    log_every = cfg["training"].get("log_every_steps", 20)
    total_train_steps = len(train_loader)

    if accum_steps > 1:
        print(f"  Gradient Accumulation: {accum_steps} steps "
              f"(effective batch = {cfg['data']['batch_size'] * accum_steps})")

    for epoch in range(1, num_epochs + 1):
        model.train()
        train_loss = 0.0
        t0 = time.time()
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader, 1):
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels         = batch["labels"].to(DEVICE)

            # Không dùng outer autocast nữa — AMP được xử lý bên trong model._encode()
            loss = model(input_ids, attention_mask, labels=labels)

            # ── NaN safety net: skip step nếu loss là NaN ──────────────────
            if torch.isnan(loss):
                print(f"  [WARN] NaN loss at epoch {epoch} step {step}, skipping")
                continue

            # ── Gradient accumulation ──────────────────────────────────────
            loss = loss / accum_steps
            loss.backward()
            train_loss += loss.item() * accum_steps  # log original scale

            if step % accum_steps == 0 or step == total_train_steps:
                if cfg["training"].get("gradient_clip"):
                    nn.utils.clip_grad_norm_(
                        model.parameters(), cfg["training"]["gradient_clip"]
                    )
                optimizer.step()
                optimizer.zero_grad()

                if not use_plateau and scheduler is not None:
                    scheduler.step()

            if step % log_every == 0 or step == total_train_steps:
                avg = train_loss / step
                print(f"  Epoch {epoch:02d} | step {step:4d}/{total_train_steps} "
                      f"| loss={avg:.4f}", flush=True)

        train_loss /= max(len(train_loader), 1)

        # ── Train metrics (span-level) ────────────────────────────────────────
        # Đo Span-F1 trên toàn bộ tập train để log (không dùng cho scheduler).
        train_metrics = evaluate_unified(model, train_loader, DEVICE)

        # ── Validation ────────────────────────────────────────────────────────
        val_metrics = evaluate_unified(model, val_loader, DEVICE)
        epoch_time  = time.time() - t0

        print(f"  Epoch {epoch:02d} "
              f"| train_span_f1={train_metrics['span_f1']:.4f} "
              f"| val_loss={val_metrics['loss']:.4f} "
              f"| val_span_f1={val_metrics['span_f1']:.4f} "
              f"| P={val_metrics['precision']:.4f} R={val_metrics['recall']:.4f} "
              f"| exact_match={val_metrics.get('exact_match', 0.0):.4f} "
              f"| tok_acc={val_metrics['token_acc']:.4f} "
              f"| {epoch_time:.1f}s")

        if is_bilstm and warmup_scheduler is not None and epoch <= warmup_epochs:
            warmup_scheduler.step()
        elif use_plateau and scheduler is not None:
            scheduler.step(val_metrics["span_f1"])
        elif not use_plateau and scheduler is not None:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]

        logger.log_epoch(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_metrics["loss"],
            val_primary_metric=val_metrics["span_f1"],
            learning_rate=current_lr,
            epoch_time_sec=epoch_time,
            extra={
                "train_span_f1":  train_metrics["span_f1"],
                "val_precision":   val_metrics["precision"],
                "val_recall":      val_metrics["recall"],
                "val_token_acc":   val_metrics["token_acc"],
                "val_f1_pos":      val_metrics.get("f1_pos", 0.0),
                "val_f1_neg":      val_metrics.get("f1_neg", 0.0),
                "val_f1_neu":      val_metrics.get("f1_neu", 0.0),
                "val_exact_match": val_metrics.get("exact_match", 0.0),
            },
        )

        # ── Checkpoint ────────────────────────────────────────────────────────
        if val_metrics["span_f1"] > best_val_f1:
            best_val_f1 = val_metrics["span_f1"]
            best_epoch  = epoch
            no_improve  = 0
            ckpt_name   = (f"{model_type}_{cfg['domain']}_{run_id}_epoch{epoch:02d}"
                           f"_val_f1_{best_val_f1:.4f}.pt")
            best_ckpt   = ckpt_dir / ckpt_name
            torch.save(model.state_dict(), best_ckpt)
            print(f"  → Saved best checkpoint: {ckpt_name}")
        else:
            no_improve += 1
            print(f"  No improvement ({no_improve}/{patience})")
            if no_improve >= patience:
                print(f"\n[Early Stopping] Không cải thiện sau {patience} epoch. "
                      f"Dừng tại epoch {epoch}.")
                break

    logger.finalize(best_epoch=best_epoch, best_checkpoint_path=str(best_ckpt))

    # Final eval on best checkpoint
    if best_ckpt and best_ckpt.exists():
        print(f"\n{'=' * 60}")
        print(f"Final evaluation (best epoch {best_epoch}):")
        model.load_state_dict(torch.load(best_ckpt, map_location=DEVICE))
        val_metrics = evaluate_unified(model, val_loader, DEVICE, verbose=True)
        print(f"Val Span-F1: {val_metrics['span_f1']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", required=True,
        help="Đường dẫn tới file YAML config "
             "(deberta_unified_restaurants.yaml hoặc bilstm_unified_restaurants.yaml)",
    )
    parser.add_argument(
        "--resume_from", type=str, default=None,
        help="Đường dẫn file .pt checkpoint để tiếp tục train (override cfg training.resume_from)",
    )
    args = parser.parse_args()
    train(args.config, resume_from=args.resume_from)
