"""
Kiến trúc mô hình Transformer + CRF cho Aspect Extraction (BIO tagging).

Backbone mặc định: microsoft/deberta-v3-base, hỗ trợ mọi AutoModel
thông qua HuggingFace AutoModel + AutoConfig.

Cải tiến:
  1. Backbone-agnostic: dùng AutoModel + AutoConfig (DeBERTa-v3, RoBERTa, ...)
  2. Configurable internal dropout (hidden_dropout_prob / attention_dropout)
  3. Optional Multi-Head Self-Attention layer trước CRF (task-specific attention)
  4. Label Smoothing: kết hợp CRF NLL với Cross-Entropy có label smoothing
  5. Gradient Clipping (thực hiện phía training loop)

Yêu cầu: pip install pytorch-crf transformers
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig
from torchcrf import CRF

IGNORE_INDEX = -100


# ─────────────────────────────────────────────────────────────────────────────
# Focal Loss
# ─────────────────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Focal Loss cho token classification (multi-class).

    FL(p_t) = -alpha_t · (1 − p_t)^gamma · log(p_t)

    So với Cross-Entropy thông thường, focal loss giảm trọng số của các token
    dễ phân loại (p_t cao) và tập trung vào các token khó (p_t thấp), giúp
    giảm mất cân bằng nhãn mà không cần điều chỉnh class_weights thủ công.

    Args:
        gamma:        Focusing parameter (>= 0).
                      0  -> thuần CE;  2  -> focal mạnh;  mặc định 2.0
        weight:       Tensor [C] — per-class alpha weights (class_weights).
                      Kết hợp được với gamma để kiểm soát cả hai chiều mất cân bằng.
                      None -> không dùng class weighting.
        ignore_index: Nhãn bị bỏ qua khi tính loss (CLS/SEP/padding).
        reduction:    'mean' | 'sum' | 'none'
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: torch.Tensor | None = None,
        ignore_index: int = -100,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma        = gamma
        self.weight       = weight
        self.ignore_index = ignore_index
        self.reduction    = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  [N, C]  — raw emissions (unnormalized)
            targets: [N]     — integer class indices
        Returns:
            scalar loss (reduction='mean'/'sum') hoặc [N] (reduction='none')
        """
        weight = self.weight.to(logits.device) if self.weight is not None else None
        log_probs = F.log_softmax(logits, dim=-1)           # [N, C]
        ce_loss   = F.nll_loss(
            log_probs, targets,
            weight       = weight,
            ignore_index = self.ignore_index,
            reduction    = "none",
        )                                                   # [N]  (0 ở ignored pos)

        # ── p_t : xác suất của nhãn đúng ───────────────────────────────────
        with torch.no_grad():
            probs = torch.exp(log_probs)                    # [N, C]
            valid = targets != self.ignore_index            # [N] bool
            p_t   = torch.zeros_like(ce_loss)               # [N]
            if valid.any():
                p_t[valid] = (
                    probs[valid]
                    .gather(1, targets[valid].unsqueeze(1))
                    .squeeze(1)
                )

        # ── Focal modulation ────────────────────────────────────────────────
        focal_weight = (1.0 - p_t) ** self.gamma            # [N]
        focal_loss   = focal_weight * ce_loss               # [N]

        # ── Reduction ───────────────────────────────────────────────────────
        if self.reduction == "mean":
            n_valid = valid.sum().clamp(min=1)
            return focal_loss.sum() / n_valid
        if self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss                                    # [N]


def _build_backbone(pretrained_model: str, hidden_dropout_prob: float):
    """Load AutoModel với override dropout cho mọi loại backbone."""
    cfg = AutoConfig.from_pretrained(pretrained_model)

    if hasattr(cfg, "hidden_dropout_prob"):
        cfg.hidden_dropout_prob = hidden_dropout_prob
    if hasattr(cfg, "attention_probs_dropout_prob"):
        cfg.attention_probs_dropout_prob = hidden_dropout_prob

    # DeBERTa-v3 uses different key names
    if hasattr(cfg, "hidden_dropout"):
        cfg.hidden_dropout = hidden_dropout_prob
    if hasattr(cfg, "attention_dropout"):
        cfg.attention_dropout = hidden_dropout_prob

    backbone = AutoModel.from_pretrained(pretrained_model, config=cfg)
    backbone = backbone.float()
    return backbone, cfg.hidden_size


class TransformerCRF(nn.Module):
    """
    Transformer + (optional Multi-Head Attention) + CRF cho Aspect Extraction.

    Kiến trúc:
        Input:    [CLS] token1 ... tokenN [SEP]
        Backbone  -> last_hidden_state  [batch, seq_len, H]
        Dropout(dropout)
        [Optional] MultiheadAttention  [batch, seq_len, H]
        Linear(H -> num_labels)         [batch, seq_len, num_labels]
        CRF       -> NLL loss / Viterbi decode
    """

    def __init__(
        self,
        pretrained_model: str = "microsoft/deberta-v3-base",
        num_labels: int = 7,
        dropout: float = 0.1,
        hidden_dropout_prob: float = 0.1,
        use_attention: bool = False,
        num_attention_heads: int = 8,
        label_smoothing: float = 0.0,
        class_weights: list[float] | None = None,
        use_focal_loss: bool = False,
        focal_gamma: float = 2.0,
        auxiliary_loss_weight: float | None = None,
        emission_scale: float = 1.0,
    ):
        super().__init__()
        self.num_labels      = num_labels
        self.label_smoothing = label_smoothing
        self.use_focal_loss  = use_focal_loss
        if emission_scale <= 0:
            raise ValueError(f"emission_scale must be positive, got {emission_scale}")
        self.emission_scale  = emission_scale
        self.amp_dtype: torch.dtype | None = None
        self._nan_warned = False

        # ── Backbone ──────────────────────────────────────────────────────────
        self.encoder, hidden_size = _build_backbone(pretrained_model, hidden_dropout_prob)

        # ── Regularization ───────────────────────────────────────────────────
        self.dropout = nn.Dropout(dropout)

        # ── Optional task-specific Multi-Head Self-Attention ─────────────────
        self.use_attention = use_attention
        if use_attention:
            self.task_attention = nn.MultiheadAttention(
                embed_dim=hidden_size,
                num_heads=num_attention_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.attn_norm = nn.LayerNorm(hidden_size)

        # ── Projection + CRF ─────────────────────────────────────────────────
        self.linear = nn.Linear(hidden_size, num_labels)
        self.crf    = CRF(num_labels, batch_first=True)

        # ── Class weights (for auxiliary CE loss) ────────────────────────────
        if class_weights is not None:
            self.register_buffer(
                "class_weight_tensor",
                torch.tensor(class_weights, dtype=torch.float),
            )
        else:
            self.class_weight_tensor = None

        # ── Auxiliary loss weight (blend alpha) ────────────────────────────────
        if auxiliary_loss_weight is not None:
            self.auxiliary_loss_weight = auxiliary_loss_weight
        elif use_focal_loss:
            self.auxiliary_loss_weight = 0.3
        elif label_smoothing > 0.0:
            self.auxiliary_loss_weight = label_smoothing
        else:
            self.auxiliary_loss_weight = 0.0

        # ── Label-smoothing / Focal auxiliary loss ───────────────────────────
        if use_focal_loss:
            self.ce_loss_fn = FocalLoss(
                gamma        = focal_gamma,
                weight       = self.class_weight_tensor,
                ignore_index = IGNORE_INDEX,
            )
        elif label_smoothing > 0.0:
            self.ce_loss_fn = nn.CrossEntropyLoss(
                weight=self.class_weight_tensor,
                label_smoothing=label_smoothing,
                ignore_index=IGNORE_INDEX,
            )
        elif class_weights is not None:
            self.ce_loss_fn = nn.CrossEntropyLoss(
                weight=self.class_weight_tensor,
                ignore_index=IGNORE_INDEX,
            )
        else:
            self.ce_loss_fn = None

    # ─────────────────────────────────────────────────────────────────────────
    def _encode(self, input_ids, attention_mask):
        """
        Backbone chạy trong autocast (bf16/fp16) nếu self.amp_dtype được set.
        Head layers (task_attention, linear) và CRF luôn fp32.
        """
        device_type = input_ids.device.type

        if self.amp_dtype is not None and device_type == "cuda":
            with torch.amp.autocast(device_type, dtype=self.amp_dtype):
                enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        else:
            enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)

        seq_out = enc_out.last_hidden_state.float()

        if seq_out.isnan().any():
            if not self._nan_warned:
                print(f"  [NaN DEBUG] encoder output has NaN! "
                      f"shape={seq_out.shape}, "
                      f"nan_count={seq_out.isnan().sum().item()}, "
                      f"dtype={enc_out.last_hidden_state.dtype}")
                print("  [NaN RECOVERY] casting encoder params to fp32 va re-run")
            self.amp_dtype = None
            self.encoder.float()
            enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            seq_out = enc_out.last_hidden_state.float()
            self._nan_warned = True

        seq_out = self.dropout(seq_out)

        if self.use_attention:
            key_pad = attention_mask.eq(0)
            attn_out, _ = self.task_attention(
                seq_out, seq_out, seq_out,
                key_padding_mask=key_pad,
            )

            if attn_out.isnan().any() and not self._nan_warned:
                print(f"  [NaN DEBUG] task_attention output has NaN! "
                      f"nan_count={attn_out.isnan().sum().item()}")
                self._nan_warned = True

            seq_out = self.attn_norm(seq_out + attn_out)
            seq_out = self.dropout(seq_out)

        emissions = self.linear(seq_out)

        if emissions.isnan().any() and not self._nan_warned:
            print(f"  [NaN DEBUG] emissions has NaN! "
                  f"range=[{emissions[~emissions.isnan()].min():.2f}, "
                  f"{emissions[~emissions.isnan()].max():.2f}]")
            self._nan_warned = True

        emissions = emissions.clamp(-50, 50)
        if self.emission_scale != 1.0:
            emissions = emissions / self.emission_scale

        return emissions

    # ─────────────────────────────────────────────────────────────────────────
    def _build_token_tensors(self, emissions, attention_mask, labels=None):
        """
        Cắt bỏ [CLS] (pos 0) và [SEP] (pos l+1) để PyTorch-CRF hoạt động đúng.
        CRF yêu cầu: first timestep mask=True luôn luôn.
        """
        seq_lens = (attention_mask.sum(dim=1) - 2).clamp(min=1)
        max_tok_len = int(seq_lens.max().item())
        B           = emissions.size(0)

        tok_em   = emissions.new_zeros(B, max_tok_len, self.num_labels)
        tok_mask = torch.zeros(B, max_tok_len, dtype=torch.bool, device=emissions.device)

        tok_labels = None
        if labels is not None:
            tok_labels = labels.new_zeros(B, max_tok_len)

        raw_lens = attention_mask.sum(dim=1) - 2
        for i, (l_raw, l_clamped) in enumerate(zip(raw_lens.tolist(), seq_lens.tolist())):
            l_raw     = int(l_raw)
            l_clamped = int(l_clamped)
            if l_raw > 0:
                tok_em[i, :l_raw]   = emissions[i, 1:1 + l_raw]
                if tok_labels is not None:
                    tok_labels[i, :l_raw] = labels[i, 1:1 + l_raw]
            tok_mask[i, :l_clamped] = True

        return tok_em, tok_mask, tok_labels

    # ─────────────────────────────────────────────────────────────────────────
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor = None,
        decode: bool = False,
    ):
        emissions = self._encode(input_ids, attention_mask)
        tok_em, tok_mask, tok_labels = self._build_token_tensors(
            emissions, attention_mask, labels
        )

        if labels is not None:
            # Per-token mean: chia cho tong so token thay vi batch_size
            # -> cung scale voi auxiliary loss, alpha weighting co y nghia
            crf_nll = -self.crf(tok_em, tok_labels, mask=tok_mask, reduction="sum")
            n_tokens = tok_mask.sum().clamp(min=1)
            crf_loss = crf_nll / n_tokens

            if crf_loss.isnan() and not self._nan_warned:
                print(f"  [NaN DEBUG] CRF loss is NaN!")
                print(f"    tok_em: shape={tok_em.shape}, "
                      f"has_nan={tok_em.isnan().any().item()}, "
                      f"range=[{tok_em.min():.2f}, {tok_em.max():.2f}]")
                print(f"    tok_labels: unique={tok_labels.unique().tolist()}, "
                      f"range=[{tok_labels.min()}, {tok_labels.max()}]")
                print(f"    tok_mask: True_count={tok_mask.sum().item()}/{tok_mask.numel()}")
                self._nan_warned = True
            if crf_loss.isnan():
                crf_loss = (tok_em * 0).sum()

            if self.ce_loss_fn is not None and self.auxiliary_loss_weight > 0:
                # Tinh auxiliary loss tren tok_em (giong CRF) thay vi full emissions
                aux_labels = tok_labels.clone()
                aux_labels[~tok_mask] = IGNORE_INDEX
                ce_loss = self.ce_loss_fn(
                    tok_em.reshape(-1, self.num_labels),
                    aux_labels.reshape(-1),
                )
                alpha = self.auxiliary_loss_weight
                loss = (1.0 - alpha) * crf_loss + alpha * ce_loss
            else:
                loss = crf_loss

            if decode:
                raw_preds   = self.crf.decode(tok_em, mask=tok_mask)
                predictions = [[0] + pred + [0] for pred in raw_preds]
                return loss, predictions

            return loss

        else:
            raw_preds = self.crf.decode(tok_em, mask=tok_mask)
            return [[0] + pred + [0] for pred in raw_preds]
