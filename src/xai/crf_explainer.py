"""
CRF Transition Explainer cho ABSA.

Phương pháp: Phân tích ma trận chuyển trạng thái (transition matrix) của CRF
- Ma trận transitions[i][j] cho biết "preference" của model khi chuyển từ tag i → tag j
- Score cao = model ưu tiên chuyển trạng thái này
- Ví dụ: B-POS → I-POS nên có score cao (aspect tiếp tục), B-POS → I-NEG nên thấp

Giúp hiểu:
  1. Model đã học được quy tắc BIO tagging chưa (B- phải đi trước I-)
  2. Mức độ "coherent" của sentiment trong spans (B-POS → I-POS vs B-POS → I-NEG)
  3. Xu hướng mở/đóng aspect spans
"""

import torch
import numpy as np


class CRFTransitionExplainer:
    """
    Phân tích CRF transition matrix để giải thích hành vi model.
    """

    LABEL_NAMES = ["O", "B-POS", "I-POS", "B-NEG", "I-NEG", "B-NEU", "I-NEU"]

    def __init__(self, model, label_names=None):
        self.model = model
        self.label_names = label_names or self.LABEL_NAMES

    def get_transition_matrix(self) -> dict:
        """
        Trích xuất CRF transition matrix.

        Returns:
            dict với:
              - labels: list[str] — tên nhãn
              - matrix: list[list[float]] — ma trận chuyển trạng thái [from_tag, to_tag]
              - start_scores: list[float] — điểm bắt đầu chuỗi cho mỗi tag
              - end_scores: list[float] — điểm kết thúc chuỗi cho mỗi tag
              - insights: list[str] — nhận xét về ma trận
        """
        crf = self.model.crf

        # Transition matrix: transitions[i][j] = score for tag_i → tag_j
        trans = crf.transitions.detach().cpu().numpy()
        start = crf.start_transitions.detach().cpu().numpy()
        end = crf.end_transitions.detach().cpu().numpy()

        insights = self._analyze_transitions(trans, start, end)

        return {
            "labels": self.label_names,
            "matrix": np.round(trans, 4).tolist(),
            "start_scores": np.round(start, 4).tolist(),
            "end_scores": np.round(end, 4).tolist(),
            "insights": insights,
        }

    def _analyze_transitions(
        self, trans: np.ndarray, start: np.ndarray, end: np.ndarray
    ) -> list[str]:
        """Tạo nhận xét tự động về transition matrix."""
        insights = []
        n = len(self.label_names)

        # 1. Kiểm tra BIO consistency: B-X → I-X nên cao
        bio_pairs = [
            (1, 2, "B-POS", "I-POS"),
            (3, 4, "B-NEG", "I-NEG"),
            (5, 6, "B-NEU", "I-NEU"),
        ]
        for b_idx, i_idx, b_name, i_name in bio_pairs:
            score = trans[b_idx, i_idx]
            # So sánh với B-X → I-Y (cross-sentiment)
            other_i = [i for i in [2, 4, 6] if i != i_idx]
            cross_scores = [trans[b_idx, i] for i in other_i]
            avg_cross = np.mean(cross_scores)
            if score > avg_cross:
                insights.append(
                    f"✓ {b_name} → {i_name} ({score:.2f}) > cross-sentiment "
                    f"({avg_cross:.2f}): model đã học BIO consistency"
                )
            else:
                insights.append(
                    f"✗ {b_name} → {i_name} ({score:.2f}) ≤ cross-sentiment "
                    f"({avg_cross:.2f}): BIO chưa nhất quán"
                )

        # 2. Kiểm tra O → B-X (mở aspect) vs O → I-X (vi phạm BIO)
        for i_idx, i_name in [(2, "I-POS"), (4, "I-NEG"), (6, "I-NEU")]:
            b_idx = i_idx - 1
            b_name = self.label_names[b_idx]
            o_to_b = trans[0, b_idx]
            o_to_i = trans[0, i_idx]
            if o_to_b > o_to_i:
                insights.append(
                    f"✓ O → {b_name} ({o_to_b:.2f}) > O → {i_name} "
                    f"({o_to_i:.2f}): đúng quy tắc BIO"
                )

        # 3. Start transition: O nên có score cao nhất
        start_ranked = np.argsort(start)[::-1]
        top_start = self.label_names[start_ranked[0]]
        insights.append(
            f"Start preference: {top_start} ({start[start_ranked[0]]:.2f})"
        )

        # 4. Transition mạnh nhất và yếu nhất
        flat_idx = np.argmax(trans)
        i_max, j_max = divmod(flat_idx, n)
        insights.append(
            f"Transition mạnh nhất: {self.label_names[i_max]} → "
            f"{self.label_names[j_max]} ({trans[i_max, j_max]:.2f})"
        )

        flat_idx_min = np.argmin(trans)
        i_min, j_min = divmod(flat_idx_min, n)
        insights.append(
            f"Transition yếu nhất: {self.label_names[i_min]} → "
            f"{self.label_names[j_min]} ({trans[i_min, j_min]:.2f})"
        )

        return insights

    def get_top_transitions(self, k: int = 10) -> list[dict]:
        """
        Lấy top-k transitions mạnh nhất.

        Returns:
            list[dict] với keys: from_tag, to_tag, score
        """
        trans = self.model.crf.transitions.detach().cpu().numpy()
        n = len(self.label_names)

        transitions = []
        for i in range(n):
            for j in range(n):
                transitions.append({
                    "from_tag": self.label_names[i],
                    "to_tag": self.label_names[j],
                    "score": round(float(trans[i, j]), 4),
                })

        transitions.sort(key=lambda x: x["score"], reverse=True)
        return transitions[:k]

    def get_bio_validity_scores(self) -> dict:
        """
        Đánh giá mức độ model tuân thủ quy tắc BIO.

        Returns:
            dict với:
              - valid_transitions: list[dict] — các transitions hợp lệ BIO
              - invalid_transitions: list[dict] — các transitions vi phạm BIO
              - bio_score: float — điểm tuân thủ BIO (0-1)
        """
        trans = self.model.crf.transitions.detach().cpu().numpy()

        valid = []
        invalid = []

        # Quy tắc BIO: I-X chỉ theo sau B-X hoặc I-X (cùng sentiment)
        bio_groups = {"POS": (1, 2), "NEG": (3, 4), "NEU": (5, 6)}

        for sent, (b_idx, i_idx) in bio_groups.items():
            # Valid: B-X → I-X, I-X → I-X
            for from_idx in [b_idx, i_idx]:
                score = trans[from_idx, i_idx]
                valid.append({
                    "from": self.label_names[from_idx],
                    "to": self.label_names[i_idx],
                    "score": round(float(score), 4),
                    "rule": f"I-{sent} follows B-{sent}/I-{sent}",
                })

            # Invalid: O → I-X, B-Y → I-X (cross-sentiment)
            o_to_i = trans[0, i_idx]
            invalid.append({
                "from": "O",
                "to": self.label_names[i_idx],
                "score": round(float(o_to_i), 4),
                "rule": f"O → I-{sent} (BIO violation)",
            })

            for other_sent, (other_b, _) in bio_groups.items():
                if other_sent != sent:
                    cross_score = trans[other_b, i_idx]
                    invalid.append({
                        "from": self.label_names[other_b],
                        "to": self.label_names[i_idx],
                        "score": round(float(cross_score), 4),
                        "rule": f"B-{other_sent} → I-{sent} (cross-sentiment)",
                    })

        # Bio score: mean(valid) - mean(invalid), mapped to [0, 1]
        valid_mean = np.mean([v["score"] for v in valid]) if valid else 0
        invalid_mean = np.mean([v["score"] for v in invalid]) if invalid else 0
        raw_score = valid_mean - invalid_mean
        bio_score = 1 / (1 + np.exp(-raw_score))  # sigmoid normalization

        return {
            "valid_transitions": valid,
            "invalid_transitions": invalid,
            "bio_score": round(float(bio_score), 4),
        }
