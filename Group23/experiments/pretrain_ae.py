"""Bước 1: pretrain autoencoder và lưu trọng số.

Ví dụ:
    python experiments/pretrain_ae.py --dataset mnist
    python experiments/pretrain_ae.py --dataset digits --epochs 20   # chạy thử
"""
from _common import base_parser

import torch

from src.autoencoder import AutoEncoder, pretrain_autoencoder
from src.datasets import load_dataset
from src.utils import ae_weight_path, get_config, get_device, set_seed


def main():
    parser = base_parser("Pretrain autoencoder")
    parser.add_argument("--epochs", type=int, default=None, help="Mặc định 200 theo bài")
    args = parser.parse_args()

    cfg = get_config(args.dataset)
    epochs = args.epochs or cfg["pretrain_epochs"]
    set_seed(args.seed)
    device = get_device()

    x, _ = load_dataset(args.dataset, n_samples=args.n_samples, seed=args.seed)
    ae = AutoEncoder(x.shape[1], cfg["hidden_dims"])
    pretrain_autoencoder(ae, x, epochs=epochs, batch_size=cfg["batch_size"],
                         lr=cfg["pretrain_lr"], device=device)

    path = ae_weight_path(args.dataset, args.seed)
    torch.save(ae.state_dict(), path)
    print("Đã lưu trọng số AE vào", path)


if __name__ == "__main__":
    main()
