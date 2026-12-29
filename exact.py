"""Optimal fidelity for embezzling a maximally entangled state of rank m with a catalyst of Schmidt rank n.

Three computations: the full n x n matrix (power iteration), the (K+1) Jacobi matrix for n = m^K,
and the trigonometric equation. Also a random search over decreasing spectra, which must stay below.
"""
import math

import numpy as np


def full(n, m, sweeps=20000):
    parent = np.arange(n) // m
    v = np.ones(n) / math.sqrt(n)
    lam = 0.0
    for it in range(sweeps):
        tv = v[parent] / math.sqrt(m)
        tt = np.bincount(parent, weights=v, minlength=n) / math.sqrt(m)
        w = 0.5 * (tv + tt) + v            # shift by 1 so power iteration finds the top eigenvalue
        norm = np.linalg.norm(w)
        w /= norm
        if it % 100 == 99 and abs(norm - 1 - lam) < 1e-13:
            break
        lam, v = norm - 1, w
    return norm - 1


def jacobi(K, m):
    b = 1 / math.sqrt(m)
    J = np.zeros((K + 1, K + 1))
    J[0, 0] = b
    for k in range(K):
        J[k, k + 1] = J[k + 1, k] = 0.5 * (math.sqrt(1 - b * b) if k == 0 else 1.0)
    return float(np.linalg.eigvalsh(J)[-1])


def equation(K, m):
    b = 1 / math.sqrt(m)
    f = lambda t: 2 * (math.cos(t) - b) * math.sin((K + 1) * t) - (1 - b * b) * math.sin(K * t)
    lo, hi = 1e-9, math.acos(b) if K == 0 else min(math.pi / (K + 1), math.acos(b))
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return math.cos(lo)


def overlap(p, m):
    n = len(p)
    q = np.sort(p)[::-1]
    return float(np.sum(np.sqrt(q * q[np.arange(n) // m] / m)))


if __name__ == "__main__":
    print(" m   K        n     full matrix    Jacobi        equation      cos(pi/(K+2/(1-b)))")
    for m in (2, 3, 5):
        for K in (1, 2, 4, 8, 12):
            n = m ** K
            if n > 200000:
                continue
            b = 1 / math.sqrt(m)
            print("%2d %3d %8d  %.10f  %.10f  %.10f  %.8f"
                  % (m, K, n, full(n, m), jacobi(K, m), equation(K, m), math.cos(math.pi / (K + 2 / (1 - b)))))
    rng = np.random.default_rng(0)
    for n, m, K in ((8, 2, 3), (9, 3, 2), (16, 2, 4)):
        best = 0.0
        for trial in range(4000):
            p = rng.dirichlet(np.ones(n) * (0.3 if trial % 2 else 1.0))
            best = max(best, overlap(p, m))
        step, p = 0.3, np.ones(n) / n
        cur = overlap(p, m)
        for trial in range(60000):
            cand = p * np.exp(step * rng.standard_normal(n))
            cand /= cand.sum()
            val = overlap(cand, m)
            if val > cur:
                p, cur = cand, val
            if trial % 2000 == 1999:
                step *= 0.85
        print("search n=%d m=%d: random %.8f  local search %.8f  Jacobi %.8f" % (n, m, best, cur, jacobi(K, m)))
    print("large K, m=2: (1-F) log2(n)^2 / (pi^2/2) with K shifted by 2/(1-b):")
    for K in (10, 100, 1000, 3000):
        F = jacobi(K, 2)
        print("  K=%5d  (1-F)*K^2/(pi^2/2)=%.5f  (1-F)*(K+6.8284)^2/(pi^2/2)=%.6f"
              % (K, (1 - F) * K * K / (math.pi ** 2 / 2), (1 - F) * (K + 2 / (1 - 2 ** -0.5)) ** 2 / (math.pi ** 2 / 2)))
