"""Bước 2: chạy IDEC từ autoencoder đã pretrain.

Ví dụ:
    python experiments/run_idec.py --dataset mnist
    python experiments/run_idec.py --dataset digits --maxiter 300   # chạy thử
Kết quả được ghi vào results/main.csv và results/<dataset>_idec_seed<s>.npz
(npz chứa embedding z, nhãn dự đoán, nhãn thật để vẽ t-SNE trong notebook).
"""
from _common import base_parser

import numpy as np
import torch

from src.autoencoder import AutoEncoder, encode
from src.datasets import load_dataset
from src.idec import IDEC, train_idec
from src.metrics import evaluate
from src.utils import ae_weight_path, append_result, get_config, get_device, set_seed


def run(dataset, seed=0, gamma=None, recon_weight=1.0, n_samples=None, maxiter=None):
    """Chạy IDEC (recon_weight=1) hoặc DEC (recon_weight=0). Trả về (độ đo, model, x, y)."""
    cfg = get_config(dataset)
    gamma = cfg["gamma"] if gamma is None else gamma
    set_seed(seed)
    device = get_device()

    x, y = load_dataset(dataset, n_samples=n_samples, seed=seed)
    ae = AutoEncoder(x.shape[1], cfg["hidden_dims"])
    ae.load_state_dict(torch.load(ae_weight_path(dataset, seed), map_location="cpu"))

    model = IDEC(ae, cfg["n_clusters"], embed_dim=cfg["hidden_dims"][-1])
    y_pred, _ = train_idec(
        model, x, y, gamma=gamma, recon_weight=recon_weight,
        optimizer=cfg["optimizer"], lr=cfg["lr"], batch_size=cfg["batch_size"],
        update_interval=cfg["update_interval"], tol=cfg["tol"],
        maxiter=maxiter or cfg["maxiter"], seed=seed, device=device)
    return evaluate(y, y_pred), model, x, y, y_pred


def main():
    parser = base_parser("Chạy IDEC")
    parser.add_argument("--gamma", type=float, default=None, help="Mặc định 0.1 theo bài")
    args = parser.parse_args()

    scores, model, x, y, y_pred = run(args.dataset, args.seed, args.gamma,
                                      n_samples=args.n_samples, maxiter=args.maxiter)
    print("Kết quả IDEC:", scores)
    append_result({"dataset": args.dataset, "method": "IDEC", "seed": args.seed, **scores},
                  path="results/main.csv")

    z = encode(model.ae, x, device=get_device())
    np.savez(f"results/{args.dataset}_idec_seed{args.seed}.npz", z=z, y_pred=y_pred, y=y)


if __name__ == "__main__":
    main()
