"""Ba độ đo đánh giá phân cụm dùng trong bài IDEC: ACC, NMI, ARI.

Ví dụ dễ hiểu về ACC:
    nhãn thật  y      = [0, 0, 1, 1, 2]
    nhãn cụm   y_pred = [2, 2, 0, 0, 1]
    Thuật toán phân cụm không biết "tên" của nhãn, nó chỉ biết điểm nào chung cụm.
    Nếu ghép cụm 2 -> lớp 0, cụm 0 -> lớp 1, cụm 1 -> lớp 2 thì đúng cả 5 điểm, ACC = 1.0.
    ACC tìm cách ghép cụm với lớp sao cho số điểm đúng là lớn nhất
    (bài toán ghép cặp, giải bằng thuật toán Hungarian).
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score


def cluster_acc(y_true, y_pred):
    """Độ chính xác phân cụm (ACC) sau khi ghép cụm với lớp tốt nhất."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    n = max(y_pred.max(), y_true.max()) + 1

    # count[i, j] = số điểm thuộc cụm i và có nhãn thật j
    count = np.zeros((n, n), dtype=int)
    for p, t in zip(y_pred, y_true):
        count[p, t] += 1

    # Hungarian tìm cực tiểu, nên đổi dấu để tìm cực đại số điểm đúng
    rows, cols = linear_sum_assignment(-count)
    return count[rows, cols].sum() / len(y_true)


def evaluate(y_true, y_pred):
    """Trả về dict gồm 3 độ đo, làm tròn 4 chữ số."""
    return {
        "acc": round(float(cluster_acc(y_true, y_pred)), 4),
        "nmi": round(float(normalized_mutual_info_score(y_true, y_pred)), 4),
        "ari": round(float(adjusted_rand_score(y_true, y_pred)), 4),
    }
