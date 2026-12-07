"""Lớp phân cụm và quá trình huấn luyện IDEC (và DEC).

Ý tưởng chính của IDEC:
    L = L_r + gamma * L_c
    - L_r (loss tái tạo, MSE): giữ cho embedding z vẫn mô tả tốt dữ liệu gốc,
      tức là GIỮ CẤU TRÚC CỤC BỘ (hai ảnh giống nhau thì z cũng gần nhau).
    - L_c (loss phân cụm, KL(P || Q)): kéo các điểm về gần tâm cụm của nó.
DEC chỉ dùng L_c và vứt decoder đi, nên z có thể bị "bóp méo".
IDEC giữ lại decoder, đó là cải tiến chính của bài báo.

Ở đây: recon_weight = 1 -> IDEC,  recon_weight = 0 -> DEC (bỏ loss tái tạo).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

from src.autoencoder import encode, make_loader
from src.metrics import evaluate


class ClusteringLayer(nn.Module):
    """Tính phân phối mềm Q: q_ij = xác suất điểm i thuộc cụm j.

    Dùng phân phối Student's t (bậc tự do alpha = 1):
        q_ij = (1 + ||z_i - mu_j||^2)^-1  /  tổng_j' (1 + ||z_i - mu_j'||^2)^-1
    Ví dụ: z_i rất gần tâm mu_2 -> q_i2 gần 1, các q_ij khác gần 0.
    Các tâm cụm mu_j là tham số học được (nn.Parameter).
    """

    def __init__(self, n_clusters, embed_dim, alpha=1.0):
        super().__init__()
        self.alpha = alpha
        self.centers = nn.Parameter(torch.zeros(n_clusters, embed_dim))

    def forward(self, z):
        # dist[i, j] = ||z_i - mu_j||^2,  kích thước (n_điểm, n_cụm)
        dist = torch.sum((z.unsqueeze(1) - self.centers.unsqueeze(0)) ** 2, dim=2)
        q = (1.0 + dist / self.alpha) ** (-(self.alpha + 1) / 2)
        return q / q.sum(dim=1, keepdim=True)


def target_distribution(q):
    """Phân phối mục tiêu P, "làm sắc" Q:  p_ij = (q_ij^2 / f_j) / chuẩn hóa,
    với f_j = tổng_i q_ij (tần suất mềm của cụm j).

    Ví dụ: q_i = [0.6, 0.4] -> p_i ≈ [0.69, 0.31]: điểm tự tin hơn vào cụm 1.
    Chia cho f_j để cụm lớn không "nuốt" hết các điểm.
    """
    weight = q ** 2 / q.sum(dim=0)
    return weight / weight.sum(dim=1, keepdim=True)


class IDEC(nn.Module):
    def __init__(self, autoencoder, n_clusters, embed_dim=10):
        super().__init__()
        self.ae = autoencoder
        self.cluster_layer = ClusteringLayer(n_clusters, embed_dim)

    def forward(self, x):
        z, x_bar = self.ae(x)
        q = self.cluster_layer(z)
        return x_bar, q


@torch.no_grad()
def predict_q(model, x, batch_size=1024, device="cpu"):
    """Tính Q cho toàn bộ dữ liệu."""
    model.eval()
    qs = [model(xb.to(device))[1].cpu() for (xb,) in make_loader(x, batch_size, shuffle=False)]
    model.train()
    return torch.cat(qs)


def train_idec(model, x, y, gamma=0.1, recon_weight=1.0, optimizer="adam", lr=0.001,
               batch_size=256, update_interval=140, tol=0.001, maxiter=20000,
               seed=0, device="cpu"):
    """Bước 2 của IDEC: huấn luyện đồng thời phân cụm và autoencoder.

    y chỉ dùng để in độ đo theo dõi, KHÔNG dùng trong huấn luyện.
    Trả về (y_pred, lịch sử độ đo).
    """
    model.to(device)
    n_clusters = model.cluster_layer.centers.shape[0]

    # (1) Khởi tạo tâm cụm bằng k-means trên embedding của AE đã pretrain
    z = encode(model.ae, x, device=device)
    kmeans = KMeans(n_clusters=n_clusters, n_init=20, random_state=seed)
    y_pred = kmeans.fit_predict(z)
    model.cluster_layer.centers.data = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32, device=device)
    print("  Khởi tạo bằng k-means:", evaluate(y, y_pred))

    if optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.99)

    x_all = torch.from_numpy(np.asarray(x, dtype=np.float32))
    n = len(x_all)
    n_batches = int(np.ceil(n / batch_size))
    history = []
    p_all = None

    for ite in range(int(maxiter)):
        # (2) Cứ mỗi update_interval vòng: cập nhật P và kiểm tra hội tụ
        if ite % update_interval == 0:
            q_all = predict_q(model, x, device=device)
            p_all = target_distribution(q_all)
            y_pred_new = q_all.argmax(dim=1).numpy()

            scores = evaluate(y, y_pred_new)
            history.append({"iter": ite, **scores})
            print(f"  iter {ite:5d}  {scores}")

            # Tỉ lệ điểm đổi cụm so với lần trước; nhỏ hơn tol thì dừng
            delta_label = np.mean(y_pred_new != y_pred)
            y_pred = y_pred_new
            if ite > 0 and delta_label < tol:
                print(f"  Dừng: delta_label = {delta_label:.5f} < tol = {tol}")
                break

        # (3) Lấy batch kế tiếp (lần lượt theo thứ tự như code gốc)
        b = ite % n_batches
        idx = slice(b * batch_size, min((b + 1) * batch_size, n))
        xb = x_all[idx].to(device)
        pb = p_all[idx].to(device)

        x_bar, qb = model(xb)
        loss_c = F.kl_div(qb.log(), pb, reduction="batchmean")   # KL(P || Q)
        loss_r = F.mse_loss(x_bar, xb)                           # loss tái tạo
        loss = recon_weight * loss_r + gamma * loss_c

        opt.zero_grad()
        loss.backward()
        opt.step()

    return y_pred, history
