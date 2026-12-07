"""Autoencoder dạng fully-connected dùng trong DEC/IDEC.

Autoencoder (AE) là mạng nơ-ron học cách NÉN rồi GIẢI NÉN dữ liệu:
    encoder: x (784 chiều) -> z (10 chiều)      # biểu diễn nén, gọi là "embedding"
    decoder: z (10 chiều)  -> x_bar (784 chiều) # cố gắng dựng lại x
Ví dụ: một ảnh số "7" được nén thành 10 con số. Nếu từ 10 con số đó dựng lại
được ảnh gần giống ảnh gốc thì 10 con số đã giữ được thông tin quan trọng.
Phân cụm trên z (10 chiều) dễ hơn nhiều so với trên x (784 chiều).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(dims, last_activation):
    """Tạo chuỗi Linear + ReLU. Lớp cuối có ReLU hay không tùy last_activation."""
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        is_last = i == len(dims) - 2
        if not is_last or last_activation:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class AutoEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dims=(500, 500, 2000, 10)):
        super().__init__()
        enc_dims = [input_dim] + list(hidden_dims)   # [d, 500, 500, 2000, 10]
        dec_dims = enc_dims[::-1]                    # [10, 2000, 500, 500, d]
        # Theo bài: lớp embedding và lớp đầu ra là tuyến tính (không có ReLU)
        self.encoder = _mlp(enc_dims, last_activation=False)
        self.decoder = _mlp(dec_dims, last_activation=False)

    def forward(self, x):
        z = self.encoder(x)
        x_bar = self.decoder(z)
        return z, x_bar


def make_loader(x, batch_size, shuffle):
    x_tensor = torch.from_numpy(np.asarray(x, dtype=np.float32))
    dataset = torch.utils.data.TensorDataset(x_tensor)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def pretrain_autoencoder(ae, x, epochs=200, batch_size=256, lr=0.001, device="cpu"):
    """Bước 1 của IDEC: huấn luyện AE chỉ với loss tái tạo (MSE)."""
    ae.to(device)
    optimizer = torch.optim.Adam(ae.parameters(), lr=lr)
    loader = make_loader(x, batch_size, shuffle=True)

    for epoch in range(epochs):
        total = 0.0
        for (xb,) in loader:
            xb = xb.to(device)
            _, x_bar = ae(xb)
            loss = F.mse_loss(x_bar, xb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"  pretrain epoch {epoch:3d}  loss tái tạo = {total / len(x):.5f}")
    return ae


@torch.no_grad()
def encode(ae, x, batch_size=1024, device="cpu"):
    """Lấy embedding z cho toàn bộ dữ liệu (dùng cho AE + k-means, t-SNE)."""
    ae.eval()
    zs = [ae.encoder(xb.to(device)).cpu() for (xb,) in make_loader(x, batch_size, shuffle=False)]
    ae.train()
    return torch.cat(zs).numpy()
