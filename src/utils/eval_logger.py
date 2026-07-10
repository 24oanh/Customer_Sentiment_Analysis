"""
EvaluationLogger — Ghi kết quả đánh giá model trên test set.

Tạo 2 file output:
  - {run_id}_eval_results.json : chi tiết toàn bộ metrics, confusion matrix, resource
  - {run_id}_eval_summary.csv  : 1 dòng tóm tắt (dễ merge so sánh nhiều model)

Dùng để so sánh DeBERTa-CRF vs BiLSTM vs CRF baseline.

Cách dùng:
    from src.utils.eval_logger import EvaluationLogger

    logger = EvaluationLogger(
        result_dir="outputs/results/deberta_unified",
        run_id="run01",
        model_name="deberta_crf_unified",
        domain="restaurants",
        config={...},
    )
    logger.log_results(metrics_dict)
"""

import csv
import json
import time
from pathlib import Path


class EvaluationLogger:
    """
    Logger cho kết quả evaluation trên test set.

    Ghi ra 2 file:
        - {run_id}_eval_results.json : toàn bộ metrics + confusion matrix + resource
        - {run_id}_eval_summary.csv  : 1 dòng tóm tắt cho merge/compare
    """

    def __init__(
        self,
        result_dir: str,
        run_id: str,
        model_name: str,
        domain: str,
        config: dict | None = None,
    ):
        self.result_dir  = Path(result_dir)
        self.run_id      = run_id
        self.model_name  = model_name
        self.domain      = domain
        self.config      = config or {}

        self.result_dir.mkdir(parents=True, exist_ok=True)

        self._json_path = self.result_dir / f"{run_id}_eval_results.json"
        self._csv_path  = self.result_dir / f"{run_id}_eval_summary.csv"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def log_results(self, metrics: dict):
        """
        Ghi toàn bộ kết quả evaluation.

        Args:
            metrics: dict chứa các key sau (tất cả optional):
                # --- Span-level metrics (seqeval) ---
                span_f1, precision, recall
                per_type_report (str): seqeval classification report

                # --- Token-level metrics ---
                token_acc
                confusion_matrix: list[list[int]] — 7×7
                confusion_labels: list[str] — tên labels

                # --- Performance ---
                inference_time_sec: float — tổng thời gian inference
                inference_time_per_sample_ms: float
                throughput_samples_per_sec: float
                num_test_samples: int

                # --- Resource ---
                total_params: int
                trainable_params: int
                model_size_mb: float
                peak_gpu_memory_mb: float

                # --- Misc ---
                checkpoint_path: str
                loss: float
        """
        full_result = {
            "run_id":         self.run_id,
            "model":          self.model_name,
            "domain":         self.domain,
            "timestamp":      time.strftime("%Y-%m-%dT%H:%M:%S"),
            "config":         self.config,
            "metrics":        metrics,
        }

        # --- Ghi JSON chi tiết ---
        self._save_json(full_result)

        # --- Ghi CSV tóm tắt ---
        self._save_summary_csv(metrics)

        # --- In ra console ---
        self._print_summary(metrics)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _save_json(self, data: dict):
        """Ghi toàn bộ kết quả ra JSON."""
        with open(self._json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
        print(f"[EvalLogger] Saved detailed results → {self._json_path}")

    def _save_summary_csv(self, metrics: dict):
        """Ghi 1 dòng tóm tắt ra CSV (append-friendly cho merge nhiều model)."""
        row = {
            "model":            self.model_name,
            "run_id":           self.run_id,
            "domain":           self.domain,
            "span_f1":          metrics.get("span_f1", ""),
            "precision":        metrics.get("precision", ""),
            "recall":           metrics.get("recall", ""),
            "token_acc":        metrics.get("token_acc", ""),
            "loss":             metrics.get("loss", ""),
            "inference_time_sec":           metrics.get("inference_time_sec", ""),
            "inference_time_per_sample_ms": metrics.get("inference_time_per_sample_ms", ""),
            "throughput_samples_per_sec":   metrics.get("throughput_samples_per_sec", ""),
            "total_params":     metrics.get("total_params", ""),
            "trainable_params": metrics.get("trainable_params", ""),
            "model_size_mb":    metrics.get("model_size_mb", ""),
            "peak_gpu_memory_mb": metrics.get("peak_gpu_memory_mb", ""),
        }

        file_exists = self._csv_path.exists() and self._csv_path.stat().st_size > 0
        mode = "a" if file_exists else "w"
        with open(self._csv_path, mode, newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
        print(f"[EvalLogger] Saved summary CSV  → {self._csv_path}")

    def _print_summary(self, metrics: dict):
        """In kết quả đẹp ra console."""
        sep = "=" * 65
        print(f"\n{sep}")
        print(f"  EVALUATION RESULTS — {self.model_name} ({self.domain})")
        print(f"{sep}")

        # Span-level
        print(f"\n   Span-level Metrics (seqeval):")
        print(f"     Span F1:    {metrics.get('span_f1', 'N/A'):.4f}" if isinstance(metrics.get('span_f1'), (int, float)) else f"     Span F1:    {metrics.get('span_f1', 'N/A')}")
        print(f"     Precision:  {metrics.get('precision', 'N/A'):.4f}" if isinstance(metrics.get('precision'), (int, float)) else f"     Precision:  {metrics.get('precision', 'N/A')}")
        print(f"     Recall:     {metrics.get('recall', 'N/A'):.4f}" if isinstance(metrics.get('recall'), (int, float)) else f"     Recall:     {metrics.get('recall', 'N/A')}")

        # Token-level
        print(f"\n   Token-level Metrics:")
        print(f"     Token Acc:  {metrics.get('token_acc', 'N/A'):.4f}" if isinstance(metrics.get('token_acc'), (int, float)) else f"     Token Acc:  {metrics.get('token_acc', 'N/A')}")
        print(f"     Loss:       {metrics.get('loss', 'N/A'):.4f}" if isinstance(metrics.get('loss'), (int, float)) else f"     Loss:       {metrics.get('loss', 'N/A')}")

        # Performance
        if metrics.get("inference_time_sec") is not None:
            print(f"\n    Performance:")
            print(f"     Inference Time:     {metrics['inference_time_sec']:.2f}s")
            if metrics.get("inference_time_per_sample_ms") is not None:
                print(f"     Per-sample:         {metrics['inference_time_per_sample_ms']:.2f}ms")
            if metrics.get("throughput_samples_per_sec") is not None:
                print(f"     Throughput:         {metrics['throughput_samples_per_sec']:.1f} samples/sec")
            if metrics.get("num_test_samples") is not None:
                print(f"     Num test samples:   {metrics['num_test_samples']}")

        # Resource
        if metrics.get("total_params") is not None:
            print(f"\n   Resource:")
            print(f"     Total Params:       {metrics['total_params']:,}")
            if metrics.get("trainable_params") is not None:
                print(f"     Trainable Params:   {metrics['trainable_params']:,}")
            if metrics.get("model_size_mb") is not None:
                print(f"     Model Size:         {metrics['model_size_mb']:.2f} MB")
            if metrics.get("peak_gpu_memory_mb") is not None:
                print(f"     Peak GPU Memory:    {metrics['peak_gpu_memory_mb']:.2f} MB")

        # Classification report
        if metrics.get("per_type_report"):
            print(f"\n   Classification Report (seqeval):")
            print(metrics["per_type_report"])

        # Confusion matrix
        if metrics.get("confusion_matrix") is not None:
            labels = metrics.get("confusion_labels", [])
            cm = metrics["confusion_matrix"]
            print(f"\n   Confusion Matrix (token-level):")
            if labels:
                header = "".ljust(8) + "".join(l.rjust(8) for l in labels)
                print(f"     {header}")
                for i, row_vals in enumerate(cm):
                    label = labels[i] if i < len(labels) else str(i)
                    row_str = label.ljust(8) + "".join(str(v).rjust(8) for v in row_vals)
                    print(f"     {row_str}")
            else:
                for row_vals in cm:
                    print(f"     {row_vals}")

        print(f"\n{sep}\n")
