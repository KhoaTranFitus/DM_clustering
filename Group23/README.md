# Tái hiện IDEC: Improved Deep Embedded Clustering

Đồ án môn Khai thác dữ liệu: tái hiện bài báo
**Guo, X., Gao, L., Liu, X., Yin, J. (2017). Improved Deep Embedded Clustering with Local Structure Preservation. IJCAI.**

Thuật toán chính được tự cài đặt bằng `numpy`, `scipy`, `scikit-learn`, `torch`.
(`matplotlib` chỉ dùng trong notebook để vẽ hình.)

## 1. IDEC trong 30 giây

1. **Pretrain autoencoder** (chỉ dùng loss tái tạo): học cách nén ảnh 784 chiều thành vector `z` 10 chiều.
2. **Khởi tạo tâm cụm** bằng k-means trên `z`.
3. **Huấn luyện đồng thời**: `L = L_r + gamma * L_c`
   - `L_c = KL(P || Q)`: kéo điểm về gần tâm cụm (giống DEC).
   - `L_r` (MSE tái tạo): giữ cấu trúc cục bộ của dữ liệu, tránh làm méo không gian `z`.
   - **DEC** = IDEC bỏ `L_r`. Đây cũng là thí nghiệm ablation "bỏ loss tái tạo".

## 2. Cấu trúc thư mục

```
idec-clustering/
├── src/
│   ├── datasets.py      # tải và chuẩn hóa MNIST, USPS, REUTERS-10K (+ digits để chạy thử)
│   ├── autoencoder.py   # encoder/decoder d-500-500-2000-10, hàm pretrain
│   ├── idec.py          # lớp phân cụm (Q), phân phối mục tiêu (P), vòng lặp huấn luyện IDEC/DEC
│   ├── metrics.py       # ACC (Hungarian), NMI, ARI
│   └── utils.py         # SIÊU THAM SỐ theo bài, seed, lưu kết quả CSV
├── experiments/
│   ├── pretrain_ae.py   # bước 1
│   ├── run_idec.py      # bước 2
│   ├── run_baselines.py # k-means, AE+k-means, DEC
│   └── ablation.py      # đổi gamma, bỏ loss tái tạo
├── notebooks/demo.ipynb # bảng kết quả, t-SNE, biểu đồ gamma
├── data/                # dữ liệu tự tải về (không đưa lên git)
├── results/             # main.csv, ablation.csv, trọng số, hình
└── report/              # báo cáo
```

## 3. Cài đặt

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Có GPU thì code tự dùng (`cuda`), không có thì chạy CPU.

## 4. Chạy thử nhanh (khoảng 1 phút, không cần tải dữ liệu)

Tập `digits` có sẵn trong scikit-learn, dùng để kiểm tra code chạy đúng:

```bash
python experiments/pretrain_ae.py   --dataset digits --epochs 30
python experiments/run_idec.py      --dataset digits --maxiter 300
python experiments/run_baselines.py --dataset digits --maxiter 300
python experiments/ablation.py      --dataset digits --maxiter 300 --gammas 0.1 1
```

Có thể thêm `--n_samples 2000` để chỉ lấy 2000 mẫu của tập lớn khi thử.
Lưu ý: nếu dùng `--n_samples` thì phải dùng giống nhau ở bước pretrain và các bước sau.

## 5. Chạy thật (tái hiện bài báo)

Luôn chạy lệnh từ thư mục gốc `idec-clustering/`. Ví dụ với MNIST:

```bash
python experiments/pretrain_ae.py   --dataset mnist      # 200 epoch, lâu nhất
python experiments/run_idec.py      --dataset mnist
python experiments/run_baselines.py --dataset mnist
python experiments/ablation.py      --dataset mnist
```

Thay `mnist` bằng `usps` hoặc `reuters10k`. Để chạy nhiều seed (nên làm để báo cáo trung bình),
thêm `--seed 1`, `--seed 2`, ... cho cả bước pretrain và các bước sau.

Kết quả:
- `results/main.csv`: ACC/NMI/ARI của k-means, AE+k-means, DEC, IDEC.
- `results/ablation.csv`: kết quả theo từng gamma và khi bỏ loss tái tạo.
- `results/<dataset>_idec_seed<s>.npz`: embedding để vẽ t-SNE.
- Mở `notebooks/demo.ipynb` để xem bảng và vẽ hình (hình lưu ở `results/figures/`).

## 6. Siêu tham số (xem `src/utils.py`)

| Tham số | Giá trị |
|---|---|
| Kiến trúc AE | d-500-500-2000-10, ReLU, lớp embedding và lớp ra tuyến tính |
| Pretrain | Adam, lr 0.001, batch 256, 200 epoch |
| gamma | 0.1 |
| batch size | 256 |
| tol (ngưỡng dừng) | 0.1% số điểm đổi cụm |
| update_interval T | MNIST 140, USPS 30, REUTERS-10K 3 |
| Optimizer phân cụm | MNIST: Adam lr 0.001; USPS: SGD lr 0.1, momentum 0.99; REUTERS-10K: SGD lr 0.01, momentum 0.99 |
| Số vòng tối đa | 20000 |

Optimizer lấy theo code gốc của tác giả (github.com/XifengGuo/IDEC). Riêng lr của REUTERS-10K
nên đối chiếu lại với mục thực nghiệm trong bài trước khi viết báo cáo.

## 7. Điểm khác so với bài gốc (nên ghi trong báo cáo)

- Dùng PyTorch thay vì Keras.
- **Dữ liệu tải qua scikit-learn** (`fetch_openml`, `fetch_rcv1`), lần đầu cần mạng và khá lâu
  (RCV1 khoảng vài trăm MB). Sau đó được lưu ở `data/<tên>.npz`.
- **USPS** (OpenML) có giá trị trong [-1, 1], được đưa về [0, 1].
- **REUTERS-10K** được dựng lại gần đúng: lấy bài thuộc đúng 1 trong 4 chủ đề CCAT, GCAT, MCAT, ECAT,
  chọn 2000 từ xuất hiện nhiều nhất trên ma trận tf-idf có sẵn của RCV1, lấy ngẫu nhiên 10000 bài.
  Bài gốc tự tính tf-idf từ văn bản thô, nên số liệu có thể lệch một chút.
- DEC ở đây dùng chung autoencoder pretrain (end-to-end) và optimizer với IDEC để so sánh công bằng,
  khác DEC gốc (pretrain từng lớp, có dropout).
