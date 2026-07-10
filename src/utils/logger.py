"""
Module quản lý log trong quá trình training — dùng chung cho cả Bi-LSTM, CRF baseline và DeBERTa+CRF.

Cách dùng:
    from src.utils.logger import TrainingLogger

    logger = TrainingLogger(
        log_dir="outputs/logs/deberta_unified",
        run_id="run01",
        model_name="deberta_crf_unified",
        domain="restaurants",
        config=CFG
    )

    # Mỗi epoch:
    logger.log_epoch(epoch=1, train_loss=0.45, val_loss=0.38,
                     val_primary_metric=0.72, learning_rate=2e-5,
                     epoch_time_sec=120.5)

    # Khi kết thúc:
    logger.finalize(best_epoch=3, best_checkpoint_path="outputs/checkpoints/deberta_unified/...")
"""

import csv
import json
import time
from pathlib import Path


class TrainingLogger:
    """
    Logger dùng chung cho tất cả training scripts.

    Ghi ra 2 file trong log_dir:
        - {run_id}_config.json   : thông tin config + metadata
        - {run_id}_history.csv   : lịch sử từng epoch (loss, metric, lr, time)

    Hỗ trợ in ra console theo format chuẩn.
    """

    def __init__(
        self,
        log_dir: str,
        run_id: str,
        model_name: str,           # "bilstm_unified", "deberta_crf_unified", "crf_baseline"
        domain: str,               # "restaurants"
        config: dict,
        primary_metric_name: str = "val_macro_f1",
        # metric chọn checkpoint: "val_macro_f1" (ASC) hoặc "val_span_f1" (AE)
    ):
        self.log_dir     = Path(log_dir)
        self.run_id      = run_id
        self.model_name  = model_name
        self.domain      = domain
        self.config      = config
        self.metric_name = primary_metric_name

        self.log_dir.mkdir(parents=True, exist_ok=True)

        self._history_path = self.log_dir / f"{run_id}_history.csv"
        self._config_path  = self.log_dir / f"{run_id}_config.json"

        self._history_rows: list[dict] = []
        self._timestamp_start = time.strftime("%Y-%m-%dT%H:%M:%S")

        # Ghi config ngay khi khởi tạo
        self._save_config()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        val_primary_metric: float,       # val_macro_f1 hoặc val_span_f1
        learning_rate: float,
        epoch_time_sec: float,
        extra: dict | None = None,       # thêm các metric phụ nếu cần
    ):
        """
        Ghi log 1 epoch, in ra console và append vào history.

        Args:
            epoch:               số epoch hiện tại (bắt đầu từ 1)
            train_loss:          training loss trung bình epoch này
            val_loss:            validation loss
            val_primary_metric:  metric chính (Macro-F1 hoặc Span-F1)
            learning_rate:       learning rate hiện tại
            epoch_time_sec:      thời gian chạy epoch (giây)
            extra:               dict các metric bổ sung cần lưu (optional)
        """
        row = {
            "epoch":              epoch,
            "train_loss":         round(train_loss, 6),
            "val_loss":           round(val_loss, 6),
            self.metric_name:     round(val_primary_metric, 6),
            "learning_rate":      round(learning_rate, 8),
            "epoch_time_sec":     round(epoch_time_sec, 2),
        }
        if extra:
            row.update({k: round(v, 6) if isinstance(v, float) else v
                        for k, v in extra.items()})

        self._history_rows.append(row)
        self._append_history_row(row)
        self._print_epoch(row)

    def finalize(self, best_epoch: int, best_checkpoint_path: str):
        """
        Kết thúc training: cập nhật config với thông tin best checkpoint.
        Gọi sau vòng lặp training.
        """
        self._save_config(
            extra={
                "timestamp_end":       time.strftime("%Y-%m-%dT%H:%M:%S"),
                "total_epochs_trained": len(self._history_rows),
                "best_epoch":           best_epoch,
                "best_checkpoint":      str(best_checkpoint_path),
            }
        )
        print(f"\n[Logger] Training xong.")
        print(f"  History  : {self._history_path}")
        print(f"  Config   : {self._config_path}")
        print(f"  Best ckpt: {best_checkpoint_path} (epoch {best_epoch})")

    def get_history(self) -> list[dict]:
        """Trả về toàn bộ history rows."""
        return self._history_rows

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _save_config(self, extra: dict | None = None):
        """Ghi (hoặc cập nhật) file config JSON."""
        data = {
            "run_id":             self.run_id,
            "model":              self.model_name,
            "domain":             self.domain,
            "timestamp_start":    self._timestamp_start,
            "primary_metric":     self.metric_name,
            "hyperparameters":    self.config,
        }
        if extra:
            data.update(extra)
        with open(self._config_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _append_history_row(self, row: dict):
        """Ghi thêm 1 hàng vào CSV history.

        Epoch đầu tiên của run này (len==1): mở "w" để overwrite file cũ
        và ghi header mới — tránh lỗi parse khi số cột thay đổi giữa các run.
        Các epoch tiếp theo: append bình thường.
        """
        first_epoch = len(self._history_rows) == 1
        mode = "w" if first_epoch else "a"
        with open(self._history_path, mode, newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if first_epoch:
                writer.writeheader()
            writer.writerow(row)

    def _print_epoch(self, row: dict):
        """In kết quả epoch ra console theo format chuẩn."""
        metric_val = row.get(self.metric_name, 0.0)

        train_acc_val = row.get("train_acc", row.get("train_token_acc", None))
        val_acc_val   = row.get("val_accuracy", row.get("val_token_acc", None))

        acc_str = ""
        if train_acc_val is not None:
            acc_str += f" | train_acc={train_acc_val:.4f}"
        if val_acc_val is not None:
            acc_str += f" | val_acc={val_acc_val:.4f}"

        print(
            f"Epoch {row['epoch']:02d} | "
            f"train_loss={row['train_loss']:.4f} | "
            f"val_loss={row['val_loss']:.4f} | "
            f"{self.metric_name}={metric_val:.4f}"
            f"{acc_str} | "
            f"lr={row['learning_rate']:.2e} | "
            f"time={row['epoch_time_sec']:.1f}s"
        )
