"""
Hàm tiện ích: thiết lập random seed để đảm bảo kết quả tái lập.
"""

import random
import numpy as np
import torch


def set_seed(seed: int = 42):
    """
    Đặt seed cho tất cả thư viện random để đảm bảo reproducibility.

    Args:
        seed: giá trị seed (mặc định 42 theo project_conventions.md)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
