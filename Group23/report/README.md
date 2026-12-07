# Báo cáo

Đặt báo cáo phần A (tìm hiểu bài báo) và phần B (tái hiện thực nghiệm) ở đây.

Gợi ý nội dung phần B:
1. Cài đặt: môi trường, siêu tham số (xem `src/utils.py`), điểm khác so với bài gốc
   (cách tạo REUTERS-10K, chuẩn hóa USPS, dùng PyTorch thay Keras).
2. Bảng kết quả chính: k-means, AE+k-means, DEC, IDEC trên 3 tập, độ đo ACC/NMI/ARI,
   đặt cạnh số liệu trong bài báo.
3. Ablation: ảnh hưởng của gamma, vai trò của loss tái tạo.
4. Hình t-SNE và nhận xét.
