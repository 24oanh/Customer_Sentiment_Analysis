"""
Code được cóp từ repo github của papper + AI tinh chỉnh, Oanh tham khảo hen, chỉnh hay tạo file khác là tuỳ oanh hennnnn
BiLSTM + Self-Attention + CRF cho Unified Sequence Labeling (ABSA).

Kiến trúc:
    Embedding (GloVe 300d, freeze) → BiLSTM (2 layers) → Self-Attention →
    Dropout → Linear(hidden*2, num_labels) → CRF

Input:  (input_ids, attention_mask, labels=None)
Output: loss (training) hoặc list[list[int]] predictions (inference)

Labels: O(0), B-POS(1), I-POS(2), B-NEG(3), I-NEG(4), B-NEU(5), I-NEU(6)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchcrf import CRF

IGNORE_INDEX = -100


class BiLSTMUnifiedASC(nn.Module):
    """
    BiLSTM + Self-Attention + CRF cho Unified Sequence Labeling.

    Khác với BiLSTMAttentionASC (ASC per-sentence classifier):
    - KHÔNG cần aspect_mask
    - Output per-token labels (7 classes)
    - Dùng CRF layer cho sequence decoding
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 300,
        hidden_size: int = 256,
        num_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.5,
        num_labels: int = 7,
        padding_idx: int = 0,
        freeze_embedding: bool = True,
        use_attention: bool = True,
        num_attention_heads: int = 4,
        label_smoothing: float = 0.0,
        class_weights: list[float] | None = None,
        auxiliary_loss_weight: float | None = None,
    ):
        super().__init__()
        self.num_labels = num_labels
        self.label_smoothing = label_smoothing

        # ── Embedding ─────────────────────────────────────────────────────────
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx,
        )

        # ── BiLSTM ────────────────────────────────────────────────────────────
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        lstm_out_dim = hidden_size * (2 if bidirectional else 1)

        # ── Optional Self-Attention ───────────────────────────────────────────
        self.use_attention = use_attention
        if use_attention:
            self.self_attention = nn.MultiheadAttention(
                embed_dim=lstm_out_dim,
                num_heads=num_attention_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.attn_norm = nn.LayerNorm(lstm_out_dim)

        # ── Projection + CRF ─────────────────────────────────────────────────
        self.dropout = nn.Dropout(dropout)
        self.linear  = nn.Linear(lstm_out_dim, num_labels)
        self.crf     = CRF(num_labels, batch_first=True)

        # ── Class weights (for auxiliary CE loss) ────────────────────────
        if class_weights is not None:
            self.register_buffer(
                "class_weight_tensor",
                torch.tensor(class_weights, dtype=torch.float),
            )
        else:
            self.class_weight_tensor = None

        # ── Auxiliary loss weight ─────────────────────────────────────────────
        if auxiliary_loss_weight is not None:
            self.auxiliary_loss_weight = auxiliary_loss_weight
        elif label_smoothing > 0.0:
            self.auxiliary_loss_weight = label_smoothing
        else:
            self.auxiliary_loss_weight = 0.0

        # ── Label-smoothing / class-weighted auxiliary CE loss ────────────────
        if label_smoothing > 0.0:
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

        # Freeze embedding nếu dùng GloVe pretrained
        if freeze_embedding:
            for p in self.embedding.parameters():
                p.requires_grad = False

    def load_pretrained_embeddings(self, weight: torch.Tensor):
        """Load GloVe weight vào embedding layer."""
        self.embedding.weight.data.copy_(weight)

    def _encode(self, input_ids, attention_mask):
        """Shared encoding: embedding → BiLSTM → (optional attention) → linear."""
        emb = self.embedding(input_ids)   # [B, L, E]
        out, _ = self.lstm(emb)           # [B, L, H*2]

        if self.use_attention:
            key_pad = attention_mask.eq(0)
            attn_out, _ = self.self_attention(
                out, out, out,
                key_padding_mask=key_pad,
            )
            out = self.attn_norm(out + attn_out)   # residual + LN

        out = self.dropout(out)
        emissions = self.linear(out)      # [B, L, num_labels]
        return emissions

    def _build_crf_inputs(self, emissions, attention_mask, labels=None):
        """
        Chuẩn bị inputs cho CRF: mask boolean + labels (bỏ IGNORE_INDEX).

        Với BiLSTM không có [CLS]/[SEP] nên CRF nhận toàn bộ sequence.
        Labels padding (-100) được thay bằng 0 (O) trước khi truyền vào CRF,
        nhưng mask đảm bảo CRF không tính loss ở padding positions.
        """
        crf_mask = attention_mask.bool()   # [B, L]

        if labels is not None:
            # Thay IGNORE_INDEX bằng 0 (O) — CRF không cho phép nhãn âm
            crf_labels = labels.clone()
            crf_labels[crf_labels == IGNORE_INDEX] = 0
            return crf_mask, crf_labels

        return crf_mask, None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor = None,
        decode: bool = False,
    ):
        """
        Args:
            input_ids:      [B, L]
            attention_mask: [B, L]
            labels:         [B, L] với IGNORE_INDEX ở padding, None → inference
            decode:         True → trả về (loss, predictions) (eval mode)

        Returns:
            - labels=None:           list[list[int]]          (inference)
            - labels, decode=False:  scalar Tensor             (training)
            - labels, decode=True:   (scalar, list[list[int]]) (eval)
        """
        emissions = self._encode(input_ids, attention_mask)
        crf_mask, crf_labels = self._build_crf_inputs(
            emissions, attention_mask, labels
        )

        if labels is not None:
            # CRF loss: per-token mean (chia cho tổng số token thực)
            crf_nll = -self.crf(emissions, crf_labels, mask=crf_mask, reduction="sum")
            n_tokens = crf_mask.sum().clamp(min=1)
            crf_loss = crf_nll / n_tokens

            # Auxiliary CE loss (class-weighted + label smoothing)
            if self.ce_loss_fn is not None and self.auxiliary_loss_weight > 0:
                ce_loss = self.ce_loss_fn(
                    emissions.reshape(-1, self.num_labels),
                    labels.reshape(-1),
                )
                alpha = self.auxiliary_loss_weight
                loss = (1.0 - alpha) * crf_loss + alpha * ce_loss
            else:
                loss = crf_loss

            if decode:
                predictions = self.crf.decode(emissions, mask=crf_mask)
                return loss, predictions
            return loss
        else:
            return self.crf.decode(emissions, mask=crf_mask)
