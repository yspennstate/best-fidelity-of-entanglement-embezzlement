"""T_n^K (T_n - beta) = 0 with K = ceil(log_m n), and lambda_max(H_n) <= cos(theta_K). Pure Python."""
import math


def apply_t(v, m):
    s = 1.0 / math.sqrt(m)
    return [v[(r + m - 1) // m - 1] * s for r in range(1, len(v) + 1)]


def top_h(n, m, steps=4000):
    s = 1.0 / math.sqrt(m)
    v = [1.0] * n
    lam = 0.0
    for _ in range(steps):
        tv = apply_t(v, m)
        av = [0.0] * n
        for r in range(1, n + 1):
            av[(r + m - 1) // m - 1] += v[r - 1] * s
        w = [(a + b) / 2 + c for a, b, c in zip(tv, av, v)]  # H + 1, so the top eigenvalue dominates
        norm = math.sqrt(sum(x * x for x in w))
        lam = norm / math.sqrt(sum(x * x for x in v)) - 1
        v = [x / norm for x in w]
    return lam


def cos_theta(k, m):
    beta = 1.0 / math.sqrt(m)
    lo, hi = 1e-9, math.pi / (k + 1)
    for _ in range(100):
        mid = (lo + hi) / 2
        f = 2 * (math.cos(mid) - beta) * math.sin((k + 1) * mid) - (1 - beta * beta) * math.sin(k * mid)
        lo, hi = (mid, hi) if f > 0 else (lo, mid)
    return math.cos((lo + hi) / 2)


worst_id, worst_gap, cases = 0.0, 1.0, 0
for m in (2, 3, 5):
    for n in range(2, 41):
        k = 0
        while m ** k < n:
            k += 1
        for i in range(n):
            v = [1.0 if j == i else 0.0 for j in range(n)]
            w = [a - b / math.sqrt(m) for a, b in zip(apply_t(v, m), v)]
            for _ in range(k):
                w = apply_t(w, m)
            worst_id = max(worst_id, max(abs(x) for x in w))
        gap = cos_theta(k, m) - top_h(n, m, 1500)
        worst_gap = min(worst_gap, gap)
        cases += 1
print("cases", cases, "largest entry of T^K(T-beta)", worst_id, "smallest cos(theta_K) - lambda_max", worst_gap)
