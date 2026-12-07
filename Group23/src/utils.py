"""Các hàm tiện ích: cấu hình siêu tham số, đặt seed, lưu kết quả."""
import csv
import os
import random

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Siêu tham số theo bài IDEC (Guo et al., IJCAI 2017) và code gốc của tác giả
# (github.com/XifengGuo/IDEC).
#   - Kiến trúc autoencoder: d - 500 - 500 - 2000 - 10
#   - Pretrain: Adam, lr = 0.001, batch 256, 200 epoch
#   - Phân cụm: gamma = 0.1, batch 256, tol = 0.1%, tối đa 20000 vòng lặp
#   - update_interval (T): MNIST 140, USPS 30, REUTERS-10K 3
#   - Optimizer giai đoạn phân cụm: code gốc dùng Adam cho MNIST,
#     SGD(momentum=0.99) cho USPS và REUTERS. Learning rate của REUTERS
#     đặt 0.01 theo bài báo; hãy đối chiếu lại mục 4 của bài khi viết báo cáo.
# ---------------------------------------------------------------------------
COMMON = {
    "hidden_dims": [500, 500, 2000, 10],
    "batch_size": 256,
    "pretrain_epochs": 200,
    "pretrain_lr": 0.001,
    "gamma": 0.1,
    "tol": 0.001,
    "maxiter": 20000,
}

DATASET_CONFIGS = {
    "mnist":      {"n_clusters": 10, "update_interval": 140, "optimizer": "adam", "lr": 0.001},
    "usps":       {"n_clusters": 10, "update_interval": 30,  "optimizer": "sgd",  "lr": 0.1},
    "reuters10k": {"n_clusters": 4,  "update_interval": 3,   "optimizer": "sgd",  "lr": 0.01},
    # Tập nhỏ có sẵn trong scikit-learn, chỉ dùng để chạy thử code cho nhanh
    "digits":     {"n_clusters": 10, "update_interval": 10,  "optimizer": "adam", "lr": 0.001},
}


def get_config(dataset):
    """Gộp cấu hình chung với cấu hình riêng của từng tập dữ liệu."""
    cfg = dict(COMMON)
    cfg.update(DATASET_CONFIGS[dataset])
    return cfg


def set_seed(seed):
    """Đặt seed để kết quả lặp lại được giữa các lần chạy."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ae_weight_path(dataset, seed, folder="results/weights"):
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"{dataset}_ae_seed{seed}.pt")


def append_result(row, path="results/results.csv"):
    """Ghi thêm một dòng kết quả vào file CSV (tự tạo tiêu đề nếu file chưa có)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    is_new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    print("Đã lưu:", row)
