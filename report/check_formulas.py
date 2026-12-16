"""Kiểm tra bằng số các công thức và mệnh đề trong phần Phương pháp của báo cáo.

Chạy:  python -X utf8 report/check_formulas.py     (chỉ cần numpy)
Mỗi dòng in ra một phép kiểm; chương trình dừng với AssertionError nếu có phép nào sai.
"""
import numpy as np


def sim(z, mu):
    """u_ij = 1 / (1 + ||z_i - mu_j||^2), kích thước (n, K)."""
    return 1 / (1 + ((z[:, None] - mu[None]) ** 2).sum(-1))


def soft_assign(z, mu):
    """Q: chuẩn hóa u_ij theo từng dòng."""
    u = sim(z, mu)
    return u / u.sum(1, keepdims=True)


def target(q):
    """P: q^2 / f_j rồi chuẩn hóa theo từng dòng."""
    w = q ** 2 / q.sum(0)
    return w / w.sum(1, keepdims=True)


def kl(p, q):
    """KL(P || Q), cộng trên mọi mẫu và mọi cụm."""
    return (p * np.log(p / q)).sum()


def numeric_grad(func, a, h=1e-6):
    """Đạo hàm của func tại a bằng sai phân trung tâm."""
    g = np.zeros_like(a)
    for i in np.ndindex(a.shape):
        hi, lo = a.copy(), a.copy()
        hi[i] += h
        lo[i] -= h
        g[i] = (func(hi) - func(lo)) / (2 * h)
    return g


def pairwise_dist(a):
    """Ma trận khoảng cách Euclid giữa mọi cặp dòng của a."""
    return np.linalg.norm(a[:, None] - a[None], axis=-1)


rng = np.random.default_rng(0)
n, e, K = 40, 5, 4
z, mu = rng.normal(size=(n, e)), rng.normal(size=(K, e))
q = soft_assign(z, mu)
p = target(q)                      # P được giữ cố định khi lấy đạo hàm

# 1) Gradient của L_c theo z và mu
diff = z[:, None] - mu[None]       # z_i - mu_j
coef = (sim(z, mu) * (p - q))[..., None]
grad_z = 2 * (coef * diff).sum(1)
grad_mu = -2 * (coef * diff).sum(0)
err_z = abs(grad_z - numeric_grad(lambda a: kl(p, soft_assign(a, mu)), z)).max()
err_mu = abs(grad_mu - numeric_grad(lambda a: kl(p, soft_assign(z, a)), mu)).max()
assert max(err_z, err_mu) < 1e-6
print(f"Gradient: sai số lớn nhất theo z = {err_z:.1e}, theo mu = {err_mu:.1e}")

# 2) Ví dụ 4 điểm, 2 cụm trong báo cáo
q_ex = np.array([[.9, .1], [.6, .4], [.7, .3], [.2, .8]])
p_ex = target(q_ex)[:, 0]
assert np.allclose(p_ex, [.982, .600, .784, .040], atol=5e-4)
print("Ví dụ: f =", q_ex.sum(0), " cột 1 của P =", p_ex.round(3))

# 3) Mệnh đề 1: p = q * r / r_bar; tín hiệu kéo khi K = 2 và hai cụm cân bằng
r = q / q.sum(0)
assert np.allclose(p, q * r / (q * r).sum(1, keepdims=True))
t = np.linspace(0.5, 1, 100001)
force = t * (1 - t) * (2 * t - 1) / (t ** 2 + (1 - t) ** 2)
assert np.allclose(force, t ** 2 / (t ** 2 + (1 - t) ** 2) - t)
print(f"Mệnh đề 1: p - q = {force[0]:.1f} tại q = 0.5, lớn nhất tại q = {t[force.argmax()]:.3f}")

# 4) Mệnh đề 2: cận dưới khoảng cách trong z, thử với decoder ReLU ngẫu nhiên
A, C = rng.normal(size=(e, 20)), rng.normal(size=(20, 30))
x_hat = np.maximum(z @ A, 0) @ C
x = x_hat + 0.1 * rng.normal(size=x_hat.shape)
lip = np.linalg.norm(A, 2) * np.linalg.norm(C, 2)      # cận trên của hằng số Lipschitz
eps = np.linalg.norm(x - x_hat, axis=1)
assert (pairwise_dist(z) >= (pairwise_dist(x) - eps[:, None] - eps[None]) / lip - 1e-12).all()
print("Mệnh đề 2: cận dưới đúng với mọi cặp điểm")

# 5) Mệnh đề 3: mọi tâm trùng nhau thì L_c = 0
q_same = soft_assign(z, np.repeat(mu[:1], K, axis=0))
assert abs(kl(target(q_same), q_same)) < 1e-12
print("Mệnh đề 3: L_c = 0 khi các tâm trùng nhau")

# 6) Điểm lưỡng lự giữa cụm lớn (700) và cụm nhỏ (300)
w = np.array([.5, .5]) ** 2 / np.array([700, 300])
assert np.allclose(w / w.sum(), [.3, .7])
print("Cụm lệch kích thước: q = (0.5, 0.5) -> p =", (w / w.sum()).round(2))
