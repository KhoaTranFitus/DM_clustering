"""Phần dùng chung cho các script trong experiments/.

Thêm thư mục gốc của dự án vào sys.path để import được "src" khi chạy
    python experiments/<tên_script>.py ...
từ thư mục gốc idec-clustering/.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # để các đường dẫn data/, results/ luôn đúng


def base_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", default="mnist", choices=["mnist", "usps", "reuters10k", "digits"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n_samples", type=int, default=None,
                        help="Chỉ lấy n mẫu để chạy thử nhanh (bỏ trống khi chạy thật)")
    parser.add_argument("--maxiter", type=int, default=None,
                        help="Ghi đè số vòng lặp tối đa (chỉ dùng khi chạy thử)")
    return parser
