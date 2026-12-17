# Dữ liệu

Notebook tự tải dữ liệu khi chạy lần đầu (cần Internet) và lưu thành `data/{tên}.npz` với hai mảng:
`x` (float32, mỗi dòng một mẫu) và `y` (nhãn, int). Các file `.npz` và thư mục cache của scikit-learn
không được đưa lên git vì dung lượng lớn. Code tải dữ liệu: `src/data.py`.

| Tập | Nguồn gốc | Phiên bản | Xử lý |
|---|---|---|---|
| MNIST | OpenML `mnist_784` (qua `fetch_openml`) | 1 | Chia 255, về [0, 1] |
| USPS | OpenML `USPS` (qua `fetch_openml`) | 1 | Min-max về [0, 1] |
| Fashion-MNIST | OpenML `Fashion-MNIST` (qua `fetch_openml`) | 1 | Chia 255, về [0, 1] |
| REUTERS-10K | RCV1 (Lewis et al., 2004) qua `sklearn.datasets.fetch_rcv1` | bản phân phối của scikit-learn | Dựng lại, xem dưới |

## REUTERS-10K

Bài báo (theo DEC) dùng 4 chủ đề gốc của RCV1 (CCAT, GCAT, MCAT, ECAT) làm nhãn, bỏ các bài thuộc
nhiều chủ đề gốc, lấy ngẫu nhiên 10000 bài và tính tf-idf trên 2000 từ phổ biến nhất.
Bản dựng lại trong `_load_reuters10k`:

1. Tải RCV1 bằng `fetch_rcv1` (ma trận tf-idf đã tính sẵn trên 47236 từ).
2. Giữ các bài thuộc đúng một trong 4 chủ đề gốc.
3. Lấy ngẫu nhiên 10000 bài với seed cố định 1234.
4. Trong 10000 bài đó, chọn 2000 từ xuất hiện trong nhiều bài nhất và giữ các cột tương ứng.
5. Chuẩn hóa L2 từng dòng rồi nhân với √2000 như code DEC gốc, để (1/d)·‖x‖² = 1 như bài báo.

Vì dùng tf-idf có sẵn thay vì tự đếm từ, và mẫu 10000 bài khác của tác giả, đây chỉ là bản gần đúng.
Kết quả trên tập này được phân tích riêng trong báo cáo.

## Kiểm tra tính toàn vẹn

```bash
python -m src.data
```

In kích thước và SHA-256 của nội dung từng file trong `data/`. Mã băm phải khớp với bảng trong
README chính. Mã băm tính trên nội dung mảng chứ không trên file `.npz`, vì file nén lưu kèm thời điểm ghi.
