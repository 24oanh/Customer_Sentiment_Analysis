"""
LIME Explainer cho ABSA (Aspect-Based Sentiment Analysis).

Phương pháp: Local Interpretable Model-agnostic Explanations (LIME)
- Tạo các perturbation của câu gốc bằng cách mask từng token
- Quan sát sự thay đổi prediction để đánh giá mức độ quan trọng của mỗi token
- Kết quả: importance score cho từng token (cao = quan trọng cho dự đoán)

Tham khảo:
  Ribeiro et al., "Why Should I Trust You?": Explaining the Predictions
  of Any Classifier, KDD 2016.
"""

import copy
import torch
import torch.nn.functional as F
import numpy as np


class LIMEExplainer:
    """
    LIME-based token importance cho mô hình ABSA (Transformer-CRF).

    Ý tưởng: với mỗi token trong câu, tạo câu mới đã mask token đó
    (thay bằng [PAD] hoặc [UNK]), chạy lại model, so sánh sự thay đổi
    xác suất để đo mức quan trọng của token.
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
        self.pad_token_id = tokenizer.pad_token_id or 0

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
        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id

        input_ids = [cls_id] + token_ids + [sep_id]
        attn_mask = [1] * len(input_ids)

        pad_len = self.max_seq_len - len(input_ids)
        input_ids += [self.pad_token_id] * pad_len
        attn_mask += [0] * pad_len

        return {
            "input_ids": torch.tensor([input_ids], dtype=torch.long),
            "attention_mask": torch.tensor([attn_mask], dtype=torch.long),
            "num_real_tokens": len(token_ids),
        }

    def _get_predictions(self, input_ids, attention_mask):
        """Chạy model, trả về emissions softmax + CRF predictions."""
        with torch.no_grad():
            emissions = self.model._encode(input_ids, attention_mask)
            tok_em, tok_mask, _ = self.model._build_token_tensors(
                emissions, attention_mask
            )
            preds = self.model.crf.decode(tok_em, mask=tok_mask)
            probs = F.softmax(tok_em[0], dim=-1)
        return preds[0], probs

    def explain(self, text: str, num_samples: int = 0) -> dict:
        """
        Giải thích prediction cho câu đầu vào bằng perturbation analysis.

        Với mỗi token (trừ [CLS]/[SEP]):
          1. Mask token đó (thay bằng [PAD])
          2. Chạy lại model
          3. Tính sự thay đổi xác suất so với câu gốc

        Args:
            text: Câu đầu vào (đã lowercase)
            num_samples: Không dùng (giữ interface đồng nhất)

        Returns:
            dict với:
              - tokens: list[str] — các token (subword)
              - original_tags: list[str] — nhãn gốc (B-POS, I-NEG, O, ...)
              - importance_scores: list[float] — điểm quan trọng của mỗi token
              - token_contributions: list[dict] — chi tiết đóng góp theo polarity
        """
        encoding = self._tokenize_with_cls_sep(text)
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)
        num_tokens = encoding["num_real_tokens"]

        # Dự đoán gốc
        orig_preds, orig_probs = self._get_predictions(input_ids, attention_mask)

        # Lấy danh sách token strings
        token_ids_list = input_ids[0, 1:1 + num_tokens].tolist()
        tokens = self.tokenizer.convert_ids_to_tokens(token_ids_list)

        # Tính importance cho từng token bằng leave-one-out
        importance_scores = []
        token_contributions = []

        for idx in range(num_tokens):
            # Tạo bản copy với token bị mask
            masked_ids = input_ids.clone()
            masked_ids[0, idx + 1] = self.pad_token_id  # +1 vì [CLS]

            perturbed_preds, perturbed_probs = self._get_predictions(
                masked_ids, attention_mask
            )

            # Tính sự thay đổi tổng thể
            if idx < len(orig_probs) and idx < len(perturbed_probs):
                # KL divergence giữa phân phối gốc và perturbation
                orig_p = orig_probs[idx].clamp(min=1e-8)
                pert_p = perturbed_probs[idx].clamp(min=1e-8)
                kl_div = (orig_p * (orig_p.log() - pert_p.log())).sum().item()
                importance = abs(kl_div)
            else:
                importance = 0.0

            # Tính thay đổi xác suất theo từng polarity
            contrib = {"token": tokens[idx], "index": idx}
            if idx < len(orig_probs) and idx < len(perturbed_probs):
                op = orig_probs[idx].cpu().numpy()
                pp = perturbed_probs[idx].cpu().numpy()
                contrib["delta_pos"] = float((op[1] + op[2]) - (pp[1] + pp[2]))
                contrib["delta_neg"] = float((op[3] + op[4]) - (pp[3] + pp[4]))
                contrib["delta_neu"] = float((op[5] + op[6]) - (pp[5] + pp[6]))
                contrib["delta_o"] = float(op[0] - pp[0])
            else:
                contrib["delta_pos"] = 0.0
                contrib["delta_neg"] = 0.0
                contrib["delta_neu"] = 0.0
                contrib["delta_o"] = 0.0

            # Cũng tính số tag thay đổi (global effect)
            tag_changes = sum(
                1 for a, b in zip(orig_preds, perturbed_preds)
                if a != b
            )
            contrib["tag_changes"] = tag_changes
            importance += tag_changes * 0.1  # Bonus nếu mask token làm đổi tag

            importance_scores.append(round(importance, 6))
            token_contributions.append(contrib)

        # Normalize importance scores to [0, 1]
        max_imp = max(importance_scores) if importance_scores else 1.0
        if max_imp > 0:
            importance_scores = [round(s / max_imp, 4) for s in importance_scores]

        # Map original tags
        original_tags = [
            self.id2label.get(t, "O") for t in orig_preds[:num_tokens]
        ]

        return {
            "tokens": tokens,
            "original_tags": original_tags,
            "importance_scores": importance_scores,
            "token_contributions": token_contributions,
        }
