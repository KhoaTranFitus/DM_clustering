"""Mô hình IDEC: autoencoder + lớp phân cụm + vòng huấn luyện.

File này là KHUNG: các hàm đánh dấu TODO cần tự cài đặt.
Thứ tự nên làm: AutoEncoder -> pretrain_autoencoder -> ClusteringLayer
-> target_distribution -> IDEC.forward -> train_idec.

1) Autoencoder (AE) học cách NÉN rồi GIẢI NÉN dữ liệu:
       encoder: x (784 chiều) -> z (10 chiều)       # "embedding"
       decoder: z (10 chiều)  -> x_bar (784 chiều)  # dựng lại x

2) IDEC huấn luyện đồng thời:  L = recon_weight * L_r + gamma * L_c
   - L_r (MSE tái tạo): giữ cấu trúc cục bộ của dữ liệu trong không gian z.
   - L_c = KL(P || Q): kéo các điểm về gần tâm cụm của nó.
   recon_weight = 1 -> IDEC;  recon_weight = 0 -> DEC (bỏ loss tái tạo).
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

from src.metrics import evaluate


# =============================================================================
# Phần 1. Autoencoder
# =============================================================================
class AutoEncoder(nn.Module):
    """Autoencoder fully-connected: d - 500 - 500 - 2000 - 10 (encoder) và ngược lại (decoder).

    Theo bài: dùng ReLU giữa các lớp; lớp embedding z và lớp đầu ra x_bar là tuyến tính.
    """

    def __init__(self, input_dim, hidden_dims=(500, 500, 2000, 10)):
        super().__init__()
        # TODO: tạo self.encoder và self.decoder bằng nn.Sequential(nn.Linear, nn.ReLU, ...)
        raise NotImplementedError

    def forward(self, x):
        """Trả về (z, x_bar)."""
        # TODO
        raise NotImplementedError


def make_loader(x, batch_size, shuffle):
    """Bọc mảng numpy thành DataLoader của PyTorch."""
    x_tensor = torch.from_numpy(np.asarray(x, dtype=np.float32))
    dataset = torch.utils.data.TensorDataset(x_tensor)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def pretrain_autoencoder(ae, x, epochs=200, batch_size=256, lr=0.001, device="cpu"):
    """Bước 1 của IDEC: huấn luyện AE chỉ với loss tái tạo (MSE). Trả về ae."""
    # TODO: vòng lặp epoch -> batch: forward, F.mse_loss(x_bar, xb), backward, step (Adam)
    raise NotImplementedError


@torch.no_grad()
def encode(ae, x, batch_size=1024, device="cpu"):
    """Lấy embedding z (numpy) cho toàn bộ dữ liệu."""
    ae.eval()
    zs = [ae.encoder(xb.to(device)).cpu() for (xb,) in make_loader(x, batch_size, shuffle=False)]
    ae.train()
    return torch.cat(zs).numpy()


# =============================================================================
# Phần 2. Lớp phân cụm và huấn luyện IDEC
# =============================================================================
class ClusteringLayer(nn.Module):
    """Tính phân phối mềm Q bằng phân phối Student's t (alpha = 1):

        q_ij = (1 + ||z_i - mu_j||^2 / alpha)^(-(alpha+1)/2)  chuẩn hóa theo j

    Các tâm cụm mu_j là tham số học được (nn.Parameter), kích thước (n_clusters, embed_dim).
    """

    def __init__(self, n_clusters, embed_dim, alpha=1.0):
        super().__init__()
        self.alpha = alpha
        self.centers = nn.Parameter(torch.zeros(n_clusters, embed_dim))

    def forward(self, z):
        """z: (n, embed_dim) -> q: (n, n_clusters), mỗi dòng có tổng bằng 1."""
        # TODO
        raise NotImplementedError


def target_distribution(q):
    """Phân phối mục tiêu P:  p_ij = (q_ij^2 / f_j) chuẩn hóa theo j,  với f_j = sum_i q_ij."""
    # TODO
    raise NotImplementedError


class IDEC(nn.Module):
    def __init__(self, autoencoder, n_clusters, embed_dim=10):
        super().__init__()
        self.ae = autoencoder
        self.cluster_layer = ClusteringLayer(n_clusters, embed_dim)

    def forward(self, x):
        """Trả về (x_bar, q)."""
        # TODO
        raise NotImplementedError


@torch.no_grad()
def predict_q(model, x, batch_size=1024, device="cpu"):
    """Tính Q (tensor) cho toàn bộ dữ liệu."""
    model.eval()
    qs = [model(xb.to(device))[1].cpu() for (xb,) in make_loader(x, batch_size, shuffle=False)]
    model.train()
    return torch.cat(qs)


def train_idec(model, x, y, gamma=0.1, recon_weight=1.0, optimizer="adam", lr=0.001,
               batch_size=256, update_interval=140, tol=0.001, maxiter=20000,
               init="kmeans", seed=0, device="cpu", on_update=None):
    """Bước 2 của IDEC: huấn luyện đồng thời phân cụm và autoencoder.

    init:      "kmeans" (như bài báo) hoặc "random" (ablation tự thiết kế).
    optimizer: "adam" hoặc "sgd" (SGD dùng momentum 0.99).
    on_update: hàm nhận dict độ đo mỗi lần cập nhật P, ví dụ wandb.log. Có thể là None.
    y chỉ dùng để theo dõi độ đo, KHÔNG dùng trong huấn luyện.
    Trả về (y_pred, history) với history là list các dict {"iter", "acc", "nmi", "ari"}.
    """
    # TODO, theo các bước:
    # (1) Khởi tạo model.cluster_layer.centers từ embedding z = encode(model.ae, x)
    # (2) Lặp ite = 0 .. maxiter-1:
    #     - Mỗi update_interval vòng: tính Q toàn bộ (predict_q), P = target_distribution(Q),
    #       y_pred mới = argmax Q, ghi độ đo vào history / on_update,
    #       dừng nếu tỉ lệ điểm đổi cụm < tol
    #     - Lấy một batch, tính loss = recon_weight * MSE + gamma * KL(P || Q), cập nhật
    raise NotImplementedError


# =============================================================================
# Phần 3. Hàm gọn để chạy một thí nghiệm (dùng trong notebook)
# =============================================================================
def run_idec(x, y, cfg, ae_state, gamma=None, recon_weight=1.0, init="kmeans",
             seed=0, device="cpu", maxiter=None, on_update=None):
    """Tạo IDEC từ trọng số AE đã pretrain (ae_state) rồi huấn luyện.

    Mỗi lần gọi đều nạp lại AE từ ae_state, nên các thí nghiệm không ảnh hưởng nhau.
    Ví dụ:  run_idec(x, y, cfg, ae_state)                    -> IDEC
            run_idec(x, y, cfg, ae_state, gamma=1.0,
                     recon_weight=0.0)                        -> DEC
    Trả về (dict độ đo, y_pred, model).
    """
    torch.manual_seed(seed)
    ae = AutoEncoder(x.shape[1], cfg["hidden_dims"])
    ae.load_state_dict(ae_state)
    model = IDEC(ae, cfg["n_clusters"], embed_dim=cfg["hidden_dims"][-1])
    y_pred, _ = train_idec(
        model, x, y,
        gamma=cfg["gamma"] if gamma is None else gamma,
        recon_weight=recon_weight, optimizer=cfg["optimizer"], lr=cfg["lr"],
        batch_size=cfg["batch_size"], update_interval=cfg["update_interval"],
        tol=cfg["tol"], maxiter=maxiter or cfg["maxiter"], init=init,
        seed=seed, device=device, on_update=on_update)
    return evaluate(y, y_pred), y_pred, model


def load_or_pretrain(x, cfg, path, epochs=None, device="cpu"):
    """Nạp trọng số AE từ file nếu đã có, chưa có thì pretrain rồi lưu lại.

    Nhờ vậy pretrain (bước lâu nhất) chỉ chạy một lần cho mỗi tập dữ liệu và seed,
    các notebook sau dùng lại được. Trả về state_dict của AE.
    """
    if os.path.exists(path):
        print("Đã có AE pretrain, nạp từ", path)
        return torch.load(path, map_location="cpu")
    ae = AutoEncoder(x.shape[1], cfg["hidden_dims"])
    pretrain_autoencoder(ae, x, epochs=epochs or cfg["pretrain_epochs"],
                         batch_size=cfg["batch_size"], lr=cfg["pretrain_lr"], device=device)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {k: v.cpu() for k, v in ae.state_dict().items()}
    torch.save(state, path)
    print("Đã lưu AE pretrain vào", path)
    return state


def compare_methods(x, y, cfg, ae_state, seed=0, device="cpu", maxiter=None):
    """Chạy 4 phương pháp của bảng kết quả chính, trả về dict {tên: độ đo}.

        k-means      : k-means trên dữ liệu gốc x
        AE+k-means   : k-means trên embedding z của AE đã pretrain
        DEC          : bỏ loss tái tạo (recon_weight = 0, gamma = 1)
        IDEC         : đầy đủ (recon_weight = 1, gamma = 0.1)
    """
    k = cfg["n_clusters"]
    results = {}

    y_pred = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(x)
    results["k-means"] = evaluate(y, y_pred)

    ae = AutoEncoder(x.shape[1], cfg["hidden_dims"])
    ae.load_state_dict(ae_state)
    z = encode(ae.to(device), x, device=device)
    y_pred = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(z)
    results["AE+k-means"] = evaluate(y, y_pred)

    results["DEC"], _, _ = run_idec(x, y, cfg, ae_state, gamma=1.0, recon_weight=0.0,
                                    seed=seed, device=device, maxiter=maxiter)
    results["IDEC"], _, _ = run_idec(x, y, cfg, ae_state, seed=seed, device=device,
                                     maxiter=maxiter)
    for name, scores in results.items():
        print(f"{name:<12} {scores}")
    return results
