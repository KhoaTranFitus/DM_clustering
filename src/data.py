"""Tải và chuẩn hóa dữ liệu: MNIST, USPS, REUTERS-10K, Fashion-MNIST (tập mới)
và digits (để chạy thử).

Chỉ dùng scikit-learn để tải dữ liệu (fetch_openml, fetch_rcv1), không cần torchvision.
Lần đầu tải sẽ lâu; sau đó dữ liệu được lưu thành file .npz trong thư mục data/
nên các lần sau đọc rất nhanh.

Mỗi hàm trả về:
    x: mảng numpy float32, kích thước (n_mẫu, n_đặc_trưng)
    y: mảng numpy int, nhãn thật (chỉ dùng để ĐÁNH GIÁ, không dùng khi huấn luyện)
"""
import hashlib
import os

import numpy as np
from sklearn.datasets import fetch_openml, fetch_rcv1, load_digits


def _to_int_labels(y):
    """Đổi nhãn bất kỳ (chuỗi '1'..'10', ...) thành số nguyên 0..K-1."""
    _, y_int = np.unique(np.asarray(y), return_inverse=True)
    return y_int.astype(int)


def _load_mnist(data_dir):
    """Tải MNIST từ OpenML (mnist_784, phiên bản 1).

    70000 ảnh chữ số viết tay 28x28, trải phẳng thành vector 784 chiều và chia 255 để về [0, 1].

    data_dir: thư mục cache của scikit-learn.
    Trả về (x, y): x float32 kích thước (70000, 784), y nhãn nguyên 0..9.
    """
    x, y = fetch_openml("mnist_784", version=1, as_frame=False,
                        parser="liac-arff", data_home=data_dir, return_X_y=True)
    return x.astype(np.float32) / 255.0, _to_int_labels(y)


def _load_fashion_mnist(data_dir):
    """Tải Fashion-MNIST từ OpenML (phiên bản 1), tập dữ liệu mới không có trong bài báo.

    70000 ảnh quần áo 28x28 thuộc 10 loại, chia 255 để về [0, 1]. Cùng kích thước với MNIST
    nhưng khó phân cụm hơn vì nhiều loại trông giống nhau (áo sơ mi, áo thun, áo khoác).

    data_dir: thư mục cache của scikit-learn.
    Trả về (x, y): x float32 kích thước (70000, 784), y nhãn nguyên 0..9.
    """
    x, y = fetch_openml("Fashion-MNIST", version=1, as_frame=False,
                        parser="liac-arff", data_home=data_dir, return_X_y=True)
    return x.astype(np.float32) / 255.0, _to_int_labels(y)


def _load_usps(data_dir):
    """Tải USPS từ OpenML (phiên bản 1).

    9298 ảnh chữ số 16x16 (256 chiều). Giá trị gốc nằm trong [-1, 1], được đưa về [0, 1]
    bằng chuẩn hóa min-max trên toàn tập cho đồng nhất với MNIST.

    data_dir: thư mục cache của scikit-learn.
    Trả về (x, y): x float32 kích thước (9298, 256), y nhãn nguyên 0..9.
    """
    x, y = fetch_openml("USPS", version=1, as_frame=False,
                        parser="liac-arff", data_home=data_dir, return_X_y=True)
    x = x.astype(np.float32)
    x = (x - x.min()) / (x.max() - x.min())
    return x, _to_int_labels(y)


def _load_reuters10k(data_dir, seed=1234):
    """Tạo REUTERS-10K từ bộ RCV1 theo cách làm của DEC/IDEC (có xấp xỉ).

    Cách làm trong bài: giữ các bài báo chỉ thuộc đúng 1 trong 4 chủ đề gốc
    (CCAT, GCAT, MCAT, ECAT), lấy 2000 từ phổ biến nhất, biểu diễn bằng tf-idf,
    rồi lấy ngẫu nhiên 10000 bài.

    Lưu ý: fetch_rcv1 trả về ma trận tf-idf đã tính sẵn (47236 từ), nên ở đây ta
    chọn 2000 từ xuất hiện trong nhiều bài nhất. Kết quả gần giống chứ không
    trùng khớp 100% với dữ liệu của tác giả. Nên ghi chú điều này trong báo cáo.
    """
    rcv1 = fetch_rcv1(data_home=data_dir)
    topics = ["CCAT", "GCAT", "MCAT", "ECAT"]
    cols = [list(rcv1.target_names).index(t) for t in topics]
    labels = rcv1.target[:, cols].toarray()          # (n_bài, 4), 0/1

    keep = labels.sum(axis=1) == 1                    # chỉ thuộc đúng 1 chủ đề
    x = rcv1.data[keep]
    y = labels[keep].argmax(axis=1)

    rng = np.random.RandomState(seed)
    idx = rng.permutation(x.shape[0])[:10000]
    x, y = x[idx], y[idx]

    doc_freq = np.asarray((x > 0).sum(axis=0)).ravel()
    top_words = np.argsort(-doc_freq)[:2000]          # 2000 từ phổ biến nhất
    x = x[:, top_words].toarray().astype(np.float32)

    # Chuẩn hóa L2 từng dòng rồi nhân sqrt(2000) giống code gốc DEC
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(norms, 1e-12) * np.sqrt(x.shape[1])
    return x, y.astype(int)


def _load_digits():
    """Tải tập digits có sẵn trong scikit-learn, dùng để chạy thử mà không cần mạng.

    1797 ảnh 8x8 (64 chiều), giá trị gốc 0..16 được chia 16 để về [0, 1].

    Trả về (x, y): x float32 kích thước (1797, 64), y nhãn nguyên 0..9.
    """
    x, y = load_digits(return_X_y=True)
    return x.astype(np.float32) / 16.0, y.astype(int)


def load_dataset(name, data_dir="data", n_samples=None, seed=0):
    """Tải tập dữ liệu theo tên.

    n_samples: nếu đặt (ví dụ 2000) thì chỉ lấy ngẫu nhiên chừng đó mẫu,
               tiện cho việc chạy thử nhanh. Để None khi chạy thật.
    """
    os.makedirs(data_dir, exist_ok=True)
    cache = os.path.join(data_dir, f"{name}.npz")

    if name == "digits":
        x, y = _load_digits()
    elif os.path.exists(cache):
        saved = np.load(cache)
        x, y = saved["x"], saved["y"]
    else:
        loaders = {"mnist": _load_mnist, "usps": _load_usps, "reuters10k": _load_reuters10k,
                   "fashion_mnist": _load_fashion_mnist}
        if name not in loaders:
            raise ValueError(f"Không có tập dữ liệu '{name}'. Chọn: mnist, usps, reuters10k, fashion_mnist, digits")
        x, y = loaders[name](data_dir)
        np.savez_compressed(cache, x=x, y=y)

    if n_samples is not None and n_samples < len(x):
        idx = np.random.RandomState(seed).choice(len(x), n_samples, replace=False)
        x, y = x[idx], y[idx]

    print(f"[{name}] x: {x.shape}, số cụm thật: {len(np.unique(y))}")
    return x, y


def content_sha256(x, y):
    """SHA-256 của nội dung dữ liệu (mảng x dạng float32 và nhãn y dạng int64).

    Tính trên nội dung mảng thay vì trên file .npz, vì file nén lưu kèm thời điểm ghi
    nên cùng dữ liệu vẫn có thể cho mã băm file khác nhau.
    """
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(x, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(y, dtype=np.int64).tobytes())
    return h.hexdigest()


if __name__ == "__main__":
    # In kích thước và SHA-256 của các tập đã lưu trong data/:  python -m src.data
    import glob
    for path in sorted(glob.glob(os.path.join("data", "*.npz"))):
        d = np.load(path)
        print(f"{os.path.basename(path):<22} x {d['x'].shape}  sha256 {content_sha256(d['x'], d['y'])}")
