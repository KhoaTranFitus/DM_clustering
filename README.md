# Tái hiện IDEC: Improved Deep Embedded Clustering

Đồ án môn Khai thác dữ liệu, tái hiện bài báo:
**Guo, X., Gao, L., Liu, X., Yin, J. (2017). Improved Deep Embedded Clustering with Local Structure Preservation. IJCAI.**
File bài báo: [`paper/`](paper/)

## Thành viên

| Họ tên | MSSV | Công việc |
|---|---|---|
| | | |

## Cấu trúc

```
├── paper/            # bài báo gốc
├── src/
│   ├── data.py       # tải và chuẩn hóa MNIST, USPS, REUTERS-10K, Fashion-MNIST, digits
│   ├── model.py      # autoencoder, lớp phân cụm (Q, P), huấn luyện IDEC/DEC
│   ├── metrics.py    # ACC, NMI, ARI
│   └── utils.py      # siêu tham số theo bài, seed, lưu bảng
├── notebooks/
│   ├── 01_main_results.ipynb   # so sánh k-means, AE+k-means, DEC, IDEC với bài báo (3 tập × 3 seed)
│   ├── 02_ablation.ipynb       # đổi gamma, bỏ loss tái tạo, đổi cách khởi tạo (3 tập)
│   └── 03_new_dataset.ipynb    # áp dụng lên Fashion-MNIST (3 seed, thêm độ đo không nhãn)
└── results/          # bảng CSV và hình dùng trong báo cáo
```

## Notebook và kết quả

| Thí nghiệm | Notebook | Colab | W&B |
|---|---|---|---|
| Kết quả chính | `notebooks/01_main_results.ipynb` | | |
| Ablation | `notebooks/02_ablation.ipynb` | | |
| Dữ liệu mới | `notebooks/03_new_dataset.ipynb` | | |

Project W&B:

## Cách chạy

**Trên Colab:** mở notebook, chọn Runtime → Change runtime type → GPU, rồi Run all.
Ô đầu tiên tự tải repo và cài thư viện.

**Ở máy cá nhân:**
```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

Đặt `QUICK_TEST = True` để chạy thử nhanh trên 2000 mẫu trước khi chạy thật.
Đặt `DATASET = "digits"` để chạy thử mà không cần tải dữ liệu.
Đặt `USE_WANDB = False` nếu chưa muốn log lên W&B.

Thứ tự chạy:
1. Notebook 01: một lần Run all chạy 3 tập × 3 seed, pretrain AE và lưu vào `results/weights/`,
   gộp kết quả vào `results/main_summary.csv`.
2. Notebook 02: dùng lại AE seed 0 của notebook 01 (trên Kaggle: gắn output notebook 01 làm Input,
   ô thứ hai tự chép file `.pt` vào `results/weights/`). Kết quả: `results/ablation_summary.csv`.
3. Notebook 03: tự pretrain AE cho Fashion-MNIST với 3 seed. Kết quả: `results/newdata_fashion_mnist_summary.csv`.

## Dữ liệu

Dữ liệu được tải tự động qua scikit-learn khi chạy lần đầu, lưu ở `data/` (không đưa lên git).

| Tập | Nguồn | Kích thước |
|---|---|---|
| MNIST | OpenML `mnist_784` v1 | 70000 × 784 |
| USPS | OpenML `USPS` v1 | 9298 × 256 |
| REUTERS-10K | `sklearn.datasets.fetch_rcv1` | 10000 × 2000 |
| Fashion-MNIST | OpenML `Fashion-MNIST` v1 | 70000 × 784 |

## Siêu tham số (xem `src/utils.py`)

| Tham số | Giá trị |
|---|---|
| Kiến trúc AE | d-500-500-2000-10, ReLU |
| Pretrain | Adam, lr 0.001, batch 256, 200 epoch |
| gamma | 0.1 |
| tol | 0.1% |
| update_interval | MNIST 140, USPS 30, REUTERS-10K 3 |
| Optimizer phân cụm | MNIST: Adam lr 0.001; USPS và REUTERS-10K: SGD lr 0.1, momentum 0.99 |
| DEC | gamma = 1, bỏ loss tái tạo (Eq. 6 của bài); SGD lr 0.01, momentum 0.9 như code DEC gốc |

## Điểm khác so với bài gốc

- Cài đặt bằng PyTorch.
- USPS được đưa về khoảng [0, 1].
- REUTERS-10K được dựng lại gần đúng từ ma trận tf-idf có sẵn của RCV1 (chọn 2000 từ xuất hiện nhiều nhất).
- DEC dùng chung autoencoder pretrain với IDEC để so sánh công bằng.
- Bài pretrain bằng stacked denoising autoencoder theo từng lớp (như DEC); ở đây pretrain end-to-end không nhiễu.
- Bài chuẩn hóa mỗi mẫu sao cho (1/d)·||x||² ≈ 1; ở đây MNIST/Fashion-MNIST chia 255, USPS đưa về [0, 1].
- Khởi tạo trọng số mặc định của PyTorch khác Keras (glorot_uniform) trong code gốc.
