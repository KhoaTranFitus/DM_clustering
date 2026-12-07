"""Các phương pháp so sánh: k-means, AE + k-means, DEC.

    - k-means:       chạy k-means trực tiếp trên dữ liệu gốc x
    - AE + k-means:  chạy k-means trên embedding z của AE đã pretrain
    - DEC:           IDEC nhưng bỏ loss tái tạo (recon_weight = 0, gamma = 1)

Cần chạy pretrain_ae.py trước (cho AE + k-means và DEC).
Ví dụ:
    python experiments/run_baselines.py --dataset mnist
"""
from _common import base_parser

import torch
from sklearn.cluster import KMeans

from src.autoencoder import AutoEncoder, encode
from src.datasets import load_dataset
from src.metrics import evaluate
from src.utils import ae_weight_path, append_result, get_config, get_device, set_seed

from run_idec import run


def main():
    args = base_parser("Chạy các baseline").parse_args()
    cfg = get_config(args.dataset)
    set_seed(args.seed)
    x, y = load_dataset(args.dataset, n_samples=args.n_samples, seed=args.seed)
    k = cfg["n_clusters"]

    def save(method, scores):
        print(f"{method}: {scores}")
        append_result({"dataset": args.dataset, "method": method, "seed": args.seed, **scores},
                      path="results/main.csv")

    # 1) k-means trên dữ liệu gốc
    y_pred = KMeans(n_clusters=k, n_init=20, random_state=args.seed).fit_predict(x)
    save("k-means", evaluate(y, y_pred))

    # 2) AE + k-means
    ae = AutoEncoder(x.shape[1], cfg["hidden_dims"])
    ae.load_state_dict(torch.load(ae_weight_path(args.dataset, args.seed), map_location="cpu"))
    z = encode(ae.to(get_device()), x, device=get_device())
    y_pred = KMeans(n_clusters=k, n_init=20, random_state=args.seed).fit_predict(z)
    save("AE+k-means", evaluate(y, y_pred))

    # 3) DEC = bỏ loss tái tạo
    scores, *_ = run(args.dataset, args.seed, gamma=1.0, recon_weight=0.0,
                     n_samples=args.n_samples, maxiter=args.maxiter)
    save("DEC", scores)


if __name__ == "__main__":
    main()
