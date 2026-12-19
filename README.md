# Tái hiện IDEC: Improved Deep Embedded Clustering

Đồ án môn Khai thác dữ liệu, tái hiện bài báo:
**Guo, X., Gao, L., Liu, X., Yin, J. (2017). Improved Deep Embedded Clustering with Local Structure Preservation. IJCAI.**
File bài báo: [`paper/`](paper/)

## Thành viên

| Họ tên | MSSV | Công việc |
|---|---|---|
| Lại Minh Thông | 24127127| Phần A (giới thiệu, phương pháp, phê bình), báo cáo  |
| Trần Đình Khoa  | 24127426 | cài đặt src/, notebook 01–03, chạy thí nghiệm, W&B |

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
│── results/          # bảng CSV và hình dùng trong báo cáo
├── Report.pdf        # báo cáo (IEEE, tiếng Việt)
├── report/           # mã nguồn LaTeX của báo cáo
```

## Notebook và kết quả

Molab đang yêu cầu chờ duyệt (waitlist) với tài khoản mới, nên theo hướng dẫn của thầy trên kênh
môn học (06/12) nhóm không dùng Molab. Notebook mở được trực tiếp trên **Colab** (link bên dưới,
ô đầu tiên tự nhận biết môi trường). Các lần chạy chính thức được thực hiện trên **Kaggle** (GPU T4)
vì thời gian GPU dài hơn; trang Kaggle lưu đầy đủ output, log và thời gian chạy của phiên bản đã chạy.

| Thí nghiệm | Notebook | Colab | Kaggle (bản đã chạy) | Run trên W&B |
|---|---|---|---|---|
| Kết quả chính (3 tập × 3 seed) | [`01_main_results.ipynb`](notebooks/01_main_results.ipynb) | [mở](https://colab.research.google.com/github/KhoaTranFitus/DM_clustering/blob/main/notebooks/01_main_results.ipynb) | [notbook-1](https://www.kaggle.com/code/trandinhkhoa/notbook-1) | `main-{tập}-seed{0,1,2}`, `main-summary` |
| Ablation (γ, bỏ L_r, optimizer, khởi tạo) | [`02_ablation.ipynb`](notebooks/02_ablation.ipynb) | [mở](https://colab.research.google.com/github/KhoaTranFitus/DM_clustering/blob/main/notebooks/02_ablation.ipynb) | [notebook2](https://www.kaggle.com/code/trandinhkhoa/notebook2) | `ablation-{tập}-seed0`, `ablation-summary` |
| Dữ liệu mới (Fashion-MNIST, 3 seed) | [`03_new_dataset.ipynb`](notebooks/03_new_dataset.ipynb) | [mở](https://colab.research.google.com/github/KhoaTranFitus/DM_clustering/blob/main/notebooks/03_new_dataset.ipynb) | [notebook3](https://www.kaggle.com/code/trandinhkhoa/notebook3) | `newdata-fashion_mnist-seed{0,1,2}`, `newdata-summary` |

Project W&B (công khai): https://wandb.ai/khoatrann-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/idec-clustering

Mỗi run trên W&B lưu cấu hình (siêu tham số của tập dữ liệu), seed, đường cong ACC/NMI/ARI trong lúc
huấn luyện DEC và IDEC, bảng kết quả cuối và hình t-SNE.

## Cách chạy

**Trên Kaggle (cách nhóm đã dùng):**
1. Tạo notebook mới → File → Import Notebook → chọn file trong `notebooks/` (từ GitHub hoặc từ máy).
2. Ở cột bên phải: Accelerator chọn GPU (T4 hoặc P100), bật Internet.
3. Add-ons → Secrets: thêm `WANDB_API_KEY` (lấy ở wandb.ai/authorize) và bật cho notebook.
   Không có secret thì đặt `USE_WANDB = False`.
4. Riêng notebook 02: Input → Add Input → chọn output của notebook 01 để dùng lại AE đã pretrain
   (ô thứ hai tự chép các file `.pt` vào `results/weights/`). Không gắn thì notebook tự pretrain lại, chậm hơn khoảng 15 phút.
5. Save Version → Save & Run All. Ô đầu tiên tự clone repo, `git pull` bản mới nhất và cài `wandb`.

Thời gian chạy trên GPU T4: notebook 01 khoảng 50 phút, notebook 02 khoảng 50 phút
(khi đã có AE pretrain), notebook 03 khoảng 40 phút.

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

Dữ liệu được tải tự động qua scikit-learn khi chạy lần đầu, rồi lưu thành `data/{tên}.npz`
(không đưa lên git). Chi tiết cách dựng từng tập: [`data/README.md`](data/README.md).

| Tập | Nguồn | Kích thước | SHA-256 (nội dung x, y) |
|---|---|---|---|
| MNIST | OpenML `mnist_784` v1 | 70000 × 784 | b90e833b821ecfe68a7596e1b1d6d836acfa4204d250bce192c47d713a654820 |
| USPS | OpenML `USPS` v1 | 9298 × 256 | 1399109988924f04f27216a29d2472c4e5cc2cf6cdb990af652a70179b6b2998 |
| REUTERS-10K | dựng lại từ `sklearn.datasets.fetch_rcv1` (xem `data/README.md`) | 10000 × 2000 | 8073325b5d9b38e372943d8c7236e8706cc023ba52b964e56604fbd9464c28da |
| Fashion-MNIST | OpenML `Fashion-MNIST` v1 | 70000 × 784 | 0c49509924ed350db8bfd2c882288460157040ae7aff47ae4a3315c098f115c3 |

Bản sao REUTERS-10K đã dựng sẵn: https://www.kaggle.com/datasets/trandinhkhoa/reuters10k

Mã SHA-256 được tính trên nội dung mảng (`x` dạng float32, `y` dạng int64), không tính trên file `.npz`,
vì file nén lưu kèm thời điểm ghi nên cùng dữ liệu vẫn có thể cho mã băm file khác nhau.
Kiểm tra lại bằng lệnh `python -m src.data` (in mã băm của mọi file trong `data/`).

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
