"""Mô hình IDEC: autoencoder + lớp phân cụm + vòng huấn luyện.

1) Autoencoder (AE) học cách NÉN rồi GIẢI NÉN dữ liệu:
       encoder: x (784 chiều) -> z (10 chiều)       # "embedding"
       decoder: z (10 chiều)  -> x_bar (784 chiều)  # dựng lại x

2) IDEC huấn luyện đồng thời:  L = recon_weight * L_r + gamma * L_c
   - L_r (MSE tái tạo): giữ cấu trúc cục bộ của dữ liệu trong không gian z.
   - L_c = KL(P || Q): kéo các điểm về gần tâm cụm của nó.
   IDEC: recon_weight = 1, gamma = 0.1.
   DEC : recon_weight = 0, gamma = 1 (bài báo, Eq. 6: gamma = 1 và L_r = 0 thì về DEC).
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
        """Tạo encoder và decoder đối xứng.

        input_dim: số chiều d của dữ liệu đầu vào.
        hidden_dims: số nơ-ron của các lớp encoder; phần tử cuối là số chiều embedding z.
                     Decoder dùng cùng các kích thước theo thứ tự ngược lại.
        """
        super().__init__()
        enc_dim = [input_dim] + list(hidden_dims)
        dec_dim = enc_dim[::-1]

        self.encoder = self._build(enc_dim)
        self.decoder = self._build(dec_dim)

    @staticmethod
    def _build(dims):
        """Tạo chuỗi Linear (+ ReLU) theo danh sách số chiều; lớp cuối không có ReLU."""
        layers = []
        n_layers = len(dims) - 1
        for i in range(n_layers):
            layers.append(nn.Linear(dims[i],dims[i+1]))
            if i < n_layers -1:                               # thêm ReLU khi KHÔNG phải lớp cuối
                layers.append(nn.ReLU())
        return nn.Sequential(*layers)
    
    def forward(self, x):
        """Trả về (z, x_bar)."""
        z = self.encoder(x)
        x_bar = self.decoder(z)
        return z, x_bar


def make_loader(x, batch_size, shuffle):
    """Bọc mảng numpy thành DataLoader của PyTorch."""
    x_tensor = torch.from_numpy(np.asarray(x, dtype=np.float32))
    dataset = torch.utils.data.TensorDataset(x_tensor)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def pretrain_autoencoder(ae, x, epochs=200, batch_size=256, lr=0.001, device="cpu"):
    """Bước 1 của IDEC: huấn luyện AE chỉ với loss tái tạo (MSE). Trả về ae."""
    ae.to(device)
    optimizer = torch.optim.Adam(ae.parameters(), lr=lr)
    loader = make_loader(x, batch_size, shuffle=True)

    for epoch in range(epochs):
        total = 0.0
        for (xb,) in loader:
            xb = xb.to(device)
            _, x_bar = ae(xb)                      # chỉ cần x_bar, bỏ qua z
            loss = F.mse_loss(xb, x_bar)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"  pretrain epoch {epoch:3d}  loss tái tạo = {total / len(x):.5f}")
    return ae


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
        """Khởi tạo các tâm cụm bằng 0; sau đó gán lại bằng tâm của k-means trước khi huấn luyện.

        n_clusters: số cụm K.
        embed_dim: số chiều của embedding z.
        alpha: bậc tự do của phân phối Student's t, bài báo dùng 1.
        """
        super().__init__()
        self.alpha = alpha
        self.centers = nn.Parameter(torch.zeros(n_clusters, embed_dim))

    def forward(self, z):
        """z: (n, embed_dim) -> q: (n, n_clusters), mỗi dòng có tổng bằng 1."""
        diff = z.unsqueeze(1) - self.centers.unsqueeze(0)       # (n, K, d)
        dist = torch.sum(diff ** 2, dim=2)                      # (1) (n, K): ||z_i - mu_j||^2
        q = (1.0 + dist / self.alpha) ** (-(self.alpha + 1) / 2)  # (2) Student's t
        q = q / q.sum(dim=1, keepdim=True)                      # (3) chuẩn hóa: mỗi dòng có tổng = 1
        return q

def target_distribution(q):
    """Phân phối mục tiêu P:  p_ij = (q_ij^2 / f_j) chuẩn hóa theo j,  với f_j = sum_i q_ij."""
    f = q.sum(dim=0)                                  # (1) (K,): độ lớn mềm của mỗi cụm
    weight = q ** 2 / f                               # (2) bình phương để làm sắc, chia f để cân bằng cụm
    return weight / weight.sum(dim=1, keepdim=True)   # (3) chuẩn hóa theo dòng


class IDEC(nn.Module):
    """Autoencoder (đã pretrain) nối với lớp phân cụm; forward trả về (x_bar, q)."""

    def __init__(self, autoencoder, n_clusters, embed_dim=10):
        """Ghép autoencoder đã pretrain với một lớp phân cụm mới.

        autoencoder: AutoEncoder đã nạp trọng số pretrain; decoder được giữ lại để tính L_r.
        n_clusters: số cụm K.
        embed_dim: số chiều embedding, phải khớp với lớp cuối của encoder.
        """
        super().__init__()
        self.ae = autoencoder
        self.cluster_layer = ClusteringLayer(n_clusters, embed_dim)

    def forward(self, x):
        """Trả về (x_bar, q)."""
        z, x_bar = self.ae(x)              # cho x đi qua autoencoder
        q = self.cluster_layer(z)                     # cho z đi qua lớp phân cụm
        return x_bar, q


@torch.no_grad()
def predict_q(model, x, batch_size=1024, device="cpu"):
    """Tính Q (tensor) cho toàn bộ dữ liệu."""
    model.eval()
    qs = [model(xb.to(device))[1].cpu() for (xb,) in make_loader(x, batch_size, shuffle=False)]
    model.train()
    return torch.cat(qs)


def train_idec(model, x, y, gamma=0.1, recon_weight=1.0, optimizer="adam", lr=0.001,
               momentum=0.99, batch_size=256, update_interval=140, tol=0.001, maxiter=20000,
               init="kmeans", seed=0, device="cpu", on_update=None):
    """Bước 2 của IDEC: huấn luyện đồng thời phân cụm và autoencoder.

    init:      "kmeans" (như bài báo) hoặc "random" (ablation tự thiết kế).
    optimizer: "adam" hoặc "sgd" (SGD dùng momentum, IDEC: 0.99, DEC gốc: 0.9).
    on_update: hàm nhận dict độ đo mỗi lần cập nhật P, ví dụ wandb.log. Có thể là None.
    y chỉ dùng để theo dõi độ đo, KHÔNG dùng trong huấn luyện.
    Trả về (y_pred, history) với history là list các dict {"iter", "acc", "nmi", "ari"}.
    """
    model.to(device)
    n_clusters = model.cluster_layer.centers.shape[0]

    # (A) Khởi tạo tâm cụm trên embedding của AE đã pretrain
    z = encode(model.ae, x, device=device)
    if init == "kmeans":
        kmeans = KMeans(n_clusters=n_clusters, n_init=20, random_state=seed)
        y_pred = kmeans.fit_predict(z)                         # chạy k-means trên z, lấy nhãn
        centers = kmeans.cluster_centers_                        # tâm cụm k-means tìm được
    else:  # "random": chọn ngẫu nhiên K điểm làm tâm (dùng cho ablation)
        idx = np.random.RandomState(seed).choice(len(z), n_clusters, replace=False)
        centers = z[idx]
        y_pred = ((z[:, None, :] - centers[None]) ** 2).sum(axis=2).argmin(axis=1)
    model.cluster_layer.centers.data = torch.tensor(centers, dtype=torch.float32, device=device)
    print(f"  Khởi tạo ({init}):", evaluate(y, y_pred))

    # (B) Optimizer
    if optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)

    x_all = torch.from_numpy(np.asarray(x, dtype=np.float32))
    n = len(x_all)
    n_batches = int(np.ceil(n / batch_size))
    history = []
    p_all = None

    for ite in range(int(maxiter)):
        # (C) Mỗi update_interval vòng: tính lại P, ghi độ đo, kiểm tra hội tụ
        if ite % update_interval == 0:
            q_all = predict_q(model, x, device=device)
            p_all = target_distribution(q_all)                      # P từ Q
            y_pred_new = q_all.argmax(dim=1).numpy()                  # cụm có q lớn nhất của mỗi điểm (numpy)

            scores = evaluate(y, y_pred_new)
            history.append({"iter": ite, **scores})
            print(f"  iter {ite:5d}  {scores}")
            if on_update is not None:
                on_update({"iter": ite, **scores})

            delta_label = np.mean(y_pred_new != y_pred)               # tỉ lệ điểm đổi cụm so với lần trước
            y_pred = y_pred_new
            if ite > 0 and delta_label < tol:
                print(f"  Dừng: delta_label = {delta_label:.5f} < tol = {tol}")
                break

        # (D) Một bước huấn luyện trên batch kế tiếp
        b = ite % n_batches
        idx = slice(b * batch_size, min((b + 1) * batch_size, n))
        xb = x_all[idx].to(device)
        pb = p_all[idx].to(device)

        x_bar, qb = model(xb)
        loss_c = F.kl_div(qb.log(), pb, reduction="batchmean")   # KL(P || Q)
        loss_r = F.mse_loss(x_bar, xb)                         # loss tái tạo
        loss = recon_weight * loss_r + gamma * loss_c                                    # tổng loss của IDEC

        opt.zero_grad()
        loss.backward()
        opt.step()

    return y_pred, history


# =============================================================================
# Phần 3. Hàm gọn để chạy một thí nghiệm (dùng trong notebook)
# =============================================================================
def run_idec(x, y, cfg, ae_state, gamma=None, recon_weight=1.0, init="kmeans",
             seed=0, device="cpu", maxiter=None, on_update=None,
             optimizer=None, lr=None, momentum=None):
    """Tạo IDEC từ trọng số AE đã pretrain (ae_state) rồi huấn luyện.

    Mỗi lần gọi đều nạp lại AE từ ae_state, nên các thí nghiệm không ảnh hưởng nhau.
    Ví dụ:  run_idec(x, y, cfg, ae_state)                    -> IDEC
            run_idec(x, y, cfg, ae_state, gamma=1.0,
                     recon_weight=0.0, optimizer="sgd",
                     lr=0.01, momentum=0.9)                   -> DEC (cấu hình gốc)
    optimizer, lr, momentum: None thì lấy theo cfg (cấu hình IDEC của tập dữ liệu).
    Trả về (dict độ đo, y_pred, model).
    """
    torch.manual_seed(seed)
    ae = AutoEncoder(x.shape[1], cfg["hidden_dims"])
    ae.load_state_dict(ae_state)
    model = IDEC(ae, cfg["n_clusters"], embed_dim=cfg["hidden_dims"][-1])
    y_pred, _ = train_idec(
        model, x, y,
        gamma=cfg["gamma"] if gamma is None else gamma,
        recon_weight=recon_weight,
        optimizer=cfg["optimizer"] if optimizer is None else optimizer,
        lr=cfg["lr"] if lr is None else lr,
        momentum=cfg["momentum"] if momentum is None else momentum,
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


def compare_methods(x, y, cfg, ae_state, seed=0, device="cpu", maxiter=None, on_update=None):
    """Chạy 4 phương pháp của bảng kết quả chính.

        k-means      : k-means trên dữ liệu gốc x
        AE+k-means   : k-means trên embedding z của AE đã pretrain
        DEC          : bỏ loss tái tạo (recon_weight = 0, gamma = 1, theo Eq. 6 của bài),
                       optimizer như code DEC gốc: SGD lr 0.01, momentum 0.9 (cfg["dec_*"])
        IDEC         : đầy đủ (recon_weight = 1, gamma = cfg["gamma"] = 0.1)

    Trả về (results, models): results = {tên: độ đo}, models = {"DEC": model, "IDEC": model}
    để notebook dùng lại model đã huấn luyện (vẽ t-SNE) thay vì huấn luyện lại.
    on_update: hàm nhận (tên phương pháp, dict độ đo) mỗi lần cập nhật P, dùng để log
               đường cong huấn luyện của DEC và IDEC lên W&B. Có thể là None.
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

    def _cb(name):
        """Gắn tên phương pháp vào on_update; trả về None nếu không log."""
        return None if on_update is None else (lambda scores: on_update(name, scores))

    models = {}
    results["DEC"], _, models["DEC"] = run_idec(x, y, cfg, ae_state, gamma=1.0, recon_weight=0.0,
                                                seed=seed, device=device, maxiter=maxiter,
                                                on_update=_cb("DEC"),
                                                optimizer=cfg["dec_optimizer"], lr=cfg["dec_lr"],
                                                momentum=cfg["dec_momentum"])
    results["IDEC"], _, models["IDEC"] = run_idec(x, y, cfg, ae_state, seed=seed, device=device,
                                                  maxiter=maxiter, on_update=_cb("IDEC"))
    for name, scores in results.items():
        print(f"{name:<12} {scores}")
    return results, models
