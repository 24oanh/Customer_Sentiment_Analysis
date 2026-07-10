"""
Attention Explainer cho ABSA (Aspect-Based Sentiment Analysis).

Phương pháp: Trích xuất và phân tích attention weights từ mô hình
- Task-specific Multi-Head Self-Attention weights (lớp attention trước CRF)
- Heatmap token-to-token attention

Cho thấy model "nhìn vào đâu" khi dự đoán nhãn cho mỗi token.
"""

import torch
import torch.nn.functional as F
import numpy as np


class AttentionExplainer:
    """
    Trích xuất attention weights từ TransformerCRF model.

    Khai thác task_attention (nn.MultiheadAttention) layer
    để lấy attention matrix giữa các token.
    """

    def __init__(self, model, tokenizer, device, max_seq_len=128, id2label=None):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_seq_len = max_seq_len
        self.id2label = id2label or {
            0: "O", 1: "B-POS", 2: "I-POS",
            3: "B-NEG", 4: "I-NEG", 5: "B-NEU", 6: "I-NEU",
        }

    def _tokenize_with_cls_sep(self, text: str) -> dict:
        """Tokenize giống webapp: thêm [CLS]/[SEP] thủ công."""
        enc = self.tokenizer(
            text,
            return_offsets_mapping=True,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_seq_len - 2,
        )
        token_ids = enc["input_ids"]
        pad_id = self.tokenizer.pad_token_id or 0
        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id

        input_ids = [cls_id] + token_ids + [sep_id]
        attn_mask = [1] * len(input_ids)

        pad_len = self.max_seq_len - len(input_ids)
        input_ids += [pad_id] * pad_len
        attn_mask += [0] * pad_len

        return {
            "input_ids": torch.tensor([input_ids], dtype=torch.long),
            "attention_mask": torch.tensor([attn_mask], dtype=torch.long),
            "num_real_tokens": len(token_ids),
        }

    def explain(self, text: str) -> dict:
        """
        Trích xuất attention weights cho câu đầu vào.

        Returns:
            dict với:
              - tokens: list[str] — các token (không gồm [CLS]/[SEP])
              - attention_matrix: list[list[float]] — ma trận attention [n_tok x n_tok]
              - token_attention_scores: list[float] — tổng attention mà mỗi token nhận được
              - predictions: list[str] — nhãn dự đoán cho mỗi token
              - has_attention: bool — True nếu model có task-specific attention
        """
        if not self.model.use_attention:
            return self._explain_no_attention(text)

        encoding = self._tokenize_with_cls_sep(text)
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)
        num_tokens = encoding["num_real_tokens"]

        # Lấy token strings
        token_ids_list = input_ids[0, 1:1 + num_tokens].tolist()
        tokens = self.tokenizer.convert_ids_to_tokens(token_ids_list)

        # Forward pass with attention weights
        with torch.no_grad():
            device_type = input_ids.device.type
            amp_dtype = self.model.amp_dtype

            if amp_dtype is not None and device_type == "cuda":
                with torch.amp.autocast(device_type, dtype=amp_dtype):
                    enc_out = self.model.encoder(
                        input_ids=input_ids, attention_mask=attention_mask
                    )
            else:
                enc_out = self.model.encoder(
                    input_ids=input_ids, attention_mask=attention_mask
                )

            seq_out = enc_out.last_hidden_state.float()
            seq_out = self.model.dropout(seq_out)

            # Trích xuất attention weights từ task-specific attention
            key_pad = attention_mask.eq(0)
            attn_out, attn_weights = self.model.task_attention(
                seq_out, seq_out, seq_out,
                key_padding_mask=key_pad,
                average_attn_weights=False,  # Lấy per-head weights
            )

            # attn_weights: [batch, num_heads, seq_len, seq_len]
            # Lấy average cho tất cả heads
            avg_attn = attn_weights[0].mean(dim=0)  # [seq_len, seq_len]

            # Cắt bỏ [CLS] (pos 0) và [SEP], chỉ lấy real tokens
            # Real tokens ở vị trí 1..num_tokens
            token_attn = avg_attn[1:1 + num_tokens, 1:1 + num_tokens]

            # Cũng lấy predictions
            seq_out_full = self.model.attn_norm(seq_out + attn_out)
            seq_out_full = self.model.dropout(seq_out_full)
            emissions = self.model.linear(seq_out_full)
            emissions = emissions.clamp(-50, 50)
            if self.model.emission_scale != 1.0:
                emissions = emissions / self.model.emission_scale

            tok_em, tok_mask, _ = self.model._build_token_tensors(
                emissions, attention_mask
            )
            preds = self.model.crf.decode(tok_em, mask=tok_mask)[0]

        # Chuyển thành numpy
        attn_matrix = token_attn.cpu().numpy().tolist()

        # Tính token_attention_scores: tổng attention nhận được (column sum)
        attn_np = token_attn.cpu().numpy()
        col_sums = attn_np.sum(axis=0)
        max_col = col_sums.max() if col_sums.max() > 0 else 1.0
        token_attention_scores = (col_sums / max_col).tolist()

        # Per-head attention matrices
        per_head_attn = []
        for h in range(attn_weights.shape[1]):
            head_attn = attn_weights[0, h, 1:1 + num_tokens, 1:1 + num_tokens]
            per_head_attn.append(head_attn.cpu().numpy().tolist())

        predictions = [self.id2label.get(t, "O") for t in preds[:num_tokens]]

        return {
            "tokens": tokens,
            "attention_matrix": attn_matrix,
            "per_head_attention": per_head_attn,
            "num_heads": attn_weights.shape[1],
            "token_attention_scores": [round(s, 4) for s in token_attention_scores],
            "predictions": predictions,
            "has_attention": True,
        }

    def _explain_no_attention(self, text: str) -> dict:
        """Fallback khi model không có task-specific attention."""
        encoding = self._tokenize_with_cls_sep(text)
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)
        num_tokens = encoding["num_real_tokens"]

        token_ids_list = input_ids[0, 1:1 + num_tokens].tolist()
        tokens = self.tokenizer.convert_ids_to_tokens(token_ids_list)

        with torch.no_grad():
            emissions = self.model._encode(input_ids, attention_mask)
            tok_em, tok_mask, _ = self.model._build_token_tensors(
                emissions, attention_mask
            )
            preds = self.model.crf.decode(tok_em, mask=tok_mask)[0]

        predictions = [self.id2label.get(t, "O") for t in preds[:num_tokens]]

        return {
            "tokens": tokens,
            "attention_matrix": [],
            "per_head_attention": [],
            "num_heads": 0,
            "token_attention_scores": [0.0] * len(tokens),
            "predictions": predictions,
            "has_attention": False,
        }
