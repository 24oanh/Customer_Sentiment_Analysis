"""
Explainable AI (XAI) module cho ABSA project.

Cung cấp 4 phương pháp giải thích:
  1. LIME — perturbation-based token importance
  2. Attention Visualization — trích xuất attention weights
  3. CRF Transition Analysis — phân tích ma trận chuyển trạng thái CRF
  4. SHAP — Shapley value-based token attribution
"""

from src.xai.lime_explainer import LIMEExplainer
from src.xai.attention_explainer import AttentionExplainer
from src.xai.crf_explainer import CRFTransitionExplainer
from src.xai.shap_explainer import SHAPExplainer
