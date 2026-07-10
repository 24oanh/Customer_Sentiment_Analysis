"""
SHAP Explainer cho ABSA (Aspect-Based Sentiment Analysis).

Phương pháp: SHapley Additive exPlanations (SHAP)
- Dựa trên lý thuyết Shapley value từ cooperative game theory
- Tính "đóng góp biên" (marginal contribution) của mỗi token bằng cách
  xem xét tất cả coalition (tổ hợp) có/không có token đó
- So với LIME (chỉ mask 1 token), SHAP xét tương tác giữa nhiều token
- Kết quả: SHAP value cho mỗi token theo từng class (POS/NEG/NEU/O)

Vì Exact Shapley quá tốn (2^n combinations), ta dùng KernelSHAP approximation:
  - Lấy mẫu ngẫu nhiên các coalition (subset) tokens
  - Fit weighted linear regression để ước lượng Shapley values
  - Trọng số kernel SHAP: w(|S|) = (n-1) / (C(n,|S|) * |S| * (n-|S|))

Tham khảo:
  Lundberg & Lee, "A Unified Approach to Interpreting Model Predictions",
  NeurIPS 2017.
"""

import itertools
import torch
import torch.nn.functional as F
import numpy as np


class SHAPExplainer:
    """
    KernelSHAP-based token attribution cho mô hình ABSA (Transformer-CRF).

    Tính Shapley value cho mỗi token — đo lường đóng góp "công bằng" 
    của token đối với prediction, xét cả tương tác giữa các token.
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

    def _get_mean_probs(self, input_ids, attention_mask, num_tokens):
        """Chạy model, trả về mean probability vector trên real tokens."""
        with torch.no_grad():
            emissions = self.model._encode(input_ids, attention_mask)
            tok_em, tok_mask, _ = self.model._build_token_tensors(
                emissions, attention_mask
            )
            probs = F.softmax(tok_em[0], dim=-1)  # [seq_len, 7]
        # Lấy trung bình xác suất trên các token thực
        n = min(num_tokens, probs.shape[0])
        mean_prob = probs[:n].mean(dim=0).cpu().numpy()  # [7]
        return mean_prob

    def _get_per_token_probs(self, input_ids, attention_mask, num_tokens):
        """Chạy model, trả về per-token probability."""
        with torch.no_grad():
            emissions = self.model._encode(input_ids, attention_mask)
            tok_em, tok_mask, _ = self.model._build_token_tensors(
                emissions, attention_mask
            )
            preds = self.model.crf.decode(tok_em, mask=tok_mask)
            probs = F.softmax(tok_em[0], dim=-1)  # [seq_len, 7]
        n = min(num_tokens, probs.shape[0])
        return preds[0][:n], probs[:n].cpu().numpy()

    def _mask_tokens(self, input_ids, mask_indices):
        """Mask (thay bằng PAD) các token tại mask_indices. Indices là 0-based token indices."""
        masked = input_ids.clone()
        for idx in mask_indices:
            masked[0, idx + 1] = self.pad_token_id  # +1 vì [CLS]
        return masked

    def explain(self, text: str, num_samples: int = 64) -> dict:
        """
        Tính SHAP values cho câu đầu vào.

        Sử dụng KernelSHAP sampling: lấy ngẫu nhiên các coalition,
        đo output khi có/không có từng token.

        Args:
            text: Câu đầu vào (đã lowercase)
            num_samples: Số coalition samples (cao hơn = chính xác hơn, chậm hơn)

        Returns:
            dict với:
              - tokens: list[str]
              - original_tags: list[str]
              - shap_values: list[list[float]] — SHAP value [n_tokens x 4] 
                             (O, Positive, Negative, Neutral)
              - shap_importance: list[float] — |SHAP| tổng hợp, normalized [0,1]
              - base_value: list[float] — prediction trung bình khi mask tất cả (baseline)
              - polarity_attribution: list[dict] — token → polarity contribution
        """
        encoding = self._tokenize_with_cls_sep(text)
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)
        num_tokens = encoding["num_real_tokens"]

        # Lấy token strings & original predictions
        token_ids_list = input_ids[0, 1:1 + num_tokens].tolist()
        tokens = self.tokenizer.convert_ids_to_tokens(token_ids_list)

        orig_preds, orig_probs = self._get_per_token_probs(
            input_ids, attention_mask, num_tokens
        )
        original_tags = [self.id2label.get(t, "O") for t in orig_preds]

        n = num_tokens
        num_classes = 4  # O, POS, NEG, NEU (gộp B-/I-)

        # Baseline: mask tất cả tokens
        all_masked = self._mask_tokens(input_ids, list(range(n)))
        base_probs = self._get_mean_probs(all_masked, attention_mask, n)
        # Gộp thành 4 classes
        base_value = self._collapse_probs(base_probs)

        # Full prediction (không mask gì)
        full_probs = self._get_mean_probs(input_ids, attention_mask, n)
        full_value = self._collapse_probs(full_probs)

        # KernelSHAP sampling
        # Tạo coalition matrix Z [num_samples x n] (binary: 1=present, 0=masked)
        # Và output matrix f(Z) [num_samples x num_classes]
        rng = np.random.RandomState(42)
        Z = np.zeros((num_samples + 2, n), dtype=np.float64)
        fZ = np.zeros((num_samples + 2, num_classes), dtype=np.float64)

        # Luôn bao gồm empty set và full set
        Z[0] = 0  # empty
        fZ[0] = base_value
        Z[1] = 1  # full
        fZ[1] = full_value

        for s in range(num_samples):
            # Random subset size, biased toward small/large (KernelSHAP weighting)
            if n <= 1:
                subset_size = rng.randint(0, n + 1)
            else:
                subset_size = rng.randint(1, n)
            subset = rng.choice(n, size=subset_size, replace=False)
            mask_indices = [i for i in range(n) if i not in subset]

            Z[s + 2] = 0
            Z[s + 2, subset] = 1

            masked_ids = self._mask_tokens(input_ids, mask_indices)
            probs = self._get_mean_probs(masked_ids, attention_mask, n)
            fZ[s + 2] = self._collapse_probs(probs)

        # Solve for SHAP values via weighted least squares
        # phi = argmin_phi sum_S w(S) * (f(S) - phi_0 - sum_i phi_i * z_i)^2
        shap_values = self._solve_shap(Z, fZ, n, num_classes, base_value)

        # Tính importance tổng hợp (|SHAP| across all classes)
        shap_importance = np.abs(shap_values).sum(axis=1)
        max_imp = shap_importance.max() if shap_importance.max() > 0 else 1.0
        shap_importance_norm = (shap_importance / max_imp).tolist()

        # Per-token polarity attribution
        polarity_attribution = []
        for i in range(n):
            polarity_attribution.append({
                "token": tokens[i],
                "shap_o": round(float(shap_values[i, 0]), 6),
                "shap_pos": round(float(shap_values[i, 1]), 6),
                "shap_neg": round(float(shap_values[i, 2]), 6),
                "shap_neu": round(float(shap_values[i, 3]), 6),
                "tag": original_tags[i] if i < len(original_tags) else "O",
            })

        return {
            "tokens": tokens,
            "original_tags": original_tags,
            "shap_values": np.round(shap_values, 6).tolist(),
            "shap_importance": [round(s, 4) for s in shap_importance_norm],
            "base_value": [round(float(v), 6) for v in base_value],
            "full_value": [round(float(v), 6) for v in full_value],
            "polarity_attribution": polarity_attribution,
            "class_names": ["O", "Positive", "Negative", "Neutral"],
        }

    def _collapse_probs(self, probs: np.ndarray) -> np.ndarray:
        """Gộp 7 labels → 4 classes: O, POS(B+I), NEG(B+I), NEU(B+I)."""
        return np.array([
            probs[0],
            probs[1] + probs[2],  # B-POS + I-POS
            probs[3] + probs[4],  # B-NEG + I-NEG
            probs[5] + probs[6],  # B-NEU + I-NEU
        ])

    def _solve_shap(
        self,
        Z: np.ndarray,
        fZ: np.ndarray,
        n: int,
        num_classes: int,
        base_value: np.ndarray,
    ) -> np.ndarray:
        """
        Giải weighted least squares cho KernelSHAP.
        
        Returns: shap_values [n x num_classes]
        """
        m = Z.shape[0]
        
        # KernelSHAP weights
        weights = np.ones(m)
        for i in range(m):
            s = int(Z[i].sum())
            if s == 0 or s == n:
                weights[i] = 1e6  # large weight for empty/full
            elif n > 1:
                # w(|S|) = (n-1) / (C(n,|S|) * |S| * (n-|S|))
                from math import comb
                denom = comb(n, s) * s * (n - s)
                weights[i] = (n - 1) / max(denom, 1)

        # Solve per-class: f(z) - base ≈ Z @ phi
        # Target: y = fZ - base_value
        shap_values = np.zeros((n, num_classes))

        for c in range(num_classes):
            y = fZ[:, c] - base_value[c]
            W = np.diag(weights)
            # Weighted least squares: phi = (Z^T W Z)^(-1) Z^T W y
            ZtW = Z.T @ W
            ZtWZ = ZtW @ Z
            ZtWy = ZtW @ y
            # Regularize for numerical stability
            reg = np.eye(n) * 1e-6
            try:
                phi = np.linalg.solve(ZtWZ + reg, ZtWy)
            except np.linalg.LinAlgError:
                phi = np.linalg.lstsq(ZtWZ + reg, ZtWy, rcond=None)[0]
            shap_values[:, c] = phi

        return shap_values
