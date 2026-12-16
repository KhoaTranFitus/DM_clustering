"""Siêu tham số theo bài IDEC (Guo et al., IJCAI 2017) và các hàm tiện ích nhỏ.

    - Kiến trúc autoencoder: d - 500 - 500 - 2000 - 10
    - Pretrain: Adam, lr = 0.001, batch 256, 200 epoch
    - Phân cụm: gamma = 0.1, batch 256, tol = 0.1%, tối đa 20000 vòng lặp
    - update_interval (T): MNIST 140, USPS 30, REUTERS-10K 3
    - Optimizer giai đoạn phân cụm: Adam cho MNIST, SGD (momentum 0.99) cho
      USPS và REUTERS-10K, cả hai lr = 0.1 (Mục 4.2 của bài).
    - DEC = IDEC với gamma = 1 và bỏ loss tái tạo (Eq. 6), optimizer SGD lr 0.01,
      momentum 0.9 như code DEC gốc; xem compare_methods.
"""
import random

import numpy as np
import torch

COMMON = {
    "hidden_dims": [500, 500, 2000, 10],
    "batch_size": 256,
    "pretrain_epochs": 200,
    "pretrain_lr": 0.001,
    "gamma": 0.1,
    "tol": 0.001,
    "maxiter": 20000,
    "momentum": 0.99,          # momentum của SGD giai đoạn phân cụm IDEC (USPS, REUTERS-10K)
    # DEC (baseline): optimizer như code DEC gốc (XifengGuo/DEC-keras): SGD(0.01, 0.9) cho mọi tập.
    # Không dùng SGD lr 0.1, momentum 0.99 của IDEC cho DEC: với gamma = 1 bước cập nhật
    # của loss phân cụm lớn gấp ~100 lần IDEC và DEC bị sụp về 1 cụm (USPS).
    "dec_optimizer": "sgd",
    "dec_lr": 0.01,
    "dec_momentum": 0.9,
}

DATASET_CONFIGS = {
    "mnist":         {"n_clusters": 10, "update_interval": 140, "optimizer": "adam", "lr": 0.001},
    "usps":          {"n_clusters": 10, "update_interval": 30,  "optimizer": "sgd",  "lr": 0.1},
    "reuters10k":    {"n_clusters": 4,  "update_interval": 3,   "optimizer": "sgd",  "lr": 0.1},
    # Tập dữ liệu mới (không có trong bài): dùng cùng cấu hình với MNIST
    "fashion_mnist": {"n_clusters": 10, "update_interval": 140, "optimizer": "adam", "lr": 0.001},
    # Tập nhỏ có sẵn trong scikit-learn, chỉ dùng để chạy thử code cho nhanh
    "digits":        {"n_clusters": 10, "update_interval": 10,  "optimizer": "adam", "lr": 0.001},
}


def get_config(dataset):
    """Gộp cấu hình chung với cấu hình riêng của từng tập dữ liệu."""
    cfg = dict(COMMON)
    cfg.update(DATASET_CONFIGS[dataset])
    return cfg


def set_seed(seed):
    """Đặt seed và bật chế độ tất định để kết quả lặp lại được giữa các lần chạy."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    """Trả về GPU nếu có, ngược lại CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_table(rows, path):
    """Lưu danh sách dict thành file CSV (dùng cho bảng trong báo cáo)."""
    import csv
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("Đã lưu", path)
