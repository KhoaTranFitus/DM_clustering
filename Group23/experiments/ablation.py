"""Thí nghiệm ablation (phân tích ảnh hưởng từng thành phần):

    1) Đổi gamma (trọng số loss phân cụm): xem gamma nào cho kết quả tốt nhất.
       gamma nhỏ -> ưu tiên giữ cấu trúc (giống AE + k-means);
       gamma lớn -> ưu tiên phân cụm (giống DEC).
    2) Bỏ loss tái tạo (recon_weight = 0): chính là DEC, để thấy vai trò của L_r.

Ví dụ:
    python experiments/ablation.py --dataset mnist
    python experiments/ablation.py --dataset usps --gammas 0.01 0.1 1
Kết quả ghi vào results/ablation.csv
"""
from _common import base_parser

from src.utils import append_result

from run_idec import run


def main():
    parser = base_parser("Ablation cho IDEC")
    parser.add_argument("--gammas", type=float, nargs="+", default=[0.01, 0.05, 0.1, 0.5, 1.0])
    args = parser.parse_args()

    def save(setting, gamma, scores):
        append_result({"dataset": args.dataset, "setting": setting, "gamma": gamma,
                       "seed": args.seed, **scores}, path="results/ablation.csv")

    for gamma in args.gammas:
        print(f"\n=== IDEC với gamma = {gamma} ===")
        scores, *_ = run(args.dataset, args.seed, gamma=gamma,
                         n_samples=args.n_samples, maxiter=args.maxiter)
        save("IDEC", gamma, scores)

    print("\n=== Bỏ loss tái tạo (DEC) ===")
    scores, *_ = run(args.dataset, args.seed, gamma=1.0, recon_weight=0.0,
                     n_samples=args.n_samples, maxiter=args.maxiter)
    save("no_recon", 1.0, scores)


if __name__ == "__main__":
    main()
