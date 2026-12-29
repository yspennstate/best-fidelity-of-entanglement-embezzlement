"""Best catalyst for a target that is not maximally entangled, by alternating maximisation.

F(v) = sum_r v_r beta_r(v), beta = the n largest of v_i sqrt(mu_j). For a fixed choice of which pairs (i, j) are
among the n largest (and their order) F is a quadratic form in v with non-negative entries, so one step of
v -> normalised (A v + A^T v) with that choice, then re-sorting, never decreases F.
"""
import math
import sys

import numpy as np


def step(v, root):
    n = len(v)
    cand = np.outer(root, v).ravel()
    top = np.argsort(-cand, kind="stable")[:n]
    j, i = np.divmod(top, n)
    f = float(np.dot(v, cand[top]))
    g = v * 0.0
    g += cand[top]                                   # A v
    g += np.bincount(i, weights=root[j] * v, minlength=n)  # A^T v
    w = 0.5 * g + 0.02 * v
    w = np.sort(np.abs(w))[::-1]
    return w / np.linalg.norm(w), f


def optimise(v, root, tol=1e-13, iters=200000):
    f_old = 0.0
    for it in range(iters):
        v, f = step(v, root)
        if it % 50 == 0:
            if f - f_old < tol:
                break
            f_old = f
    return v, f


def window(n):
    i = np.arange(1, n + 1, dtype=float)
    v = np.sin(math.pi * (np.log(i) + 2.0) / (math.log(n) + 4.0)) / np.sqrt(i)
    return v / np.linalg.norm(v)


def value(v, root):
    n = len(v)
    cand = np.outer(root, v).ravel()
    cand = -np.sort(-cand)[:n]
    return float(np.dot(v, cand))


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    for mu in ((0.5, 0.5), (0.8, 0.2), (0.95, 0.05)):
        root = np.sqrt(np.array(mu))
        S = -sum(x * math.log(x) for x in mu)
        print("target", mu, "S = %.4f" % S, flush=True)
        for K in (5, 7, 9, 11, 13):
            n = 2 ** K
            w = window(n)
            best, f = optimise(w.copy(), root)
            if K <= 9:
                for _ in range(3):
                    r = np.sort(rng.random(n) ** 2 / np.sqrt(np.arange(1, n + 1)))[::-1]
                    other, g = optimise(r / np.linalg.norm(r), root)
                    if g > f:
                        best, f = other, g
            ref = math.pi ** 2 * S * S / 2
            print("  n=2^%-2d  1-F window %.6f  optimised %.6f   sqrt(ref/(1-F)) - ln n = %.3f"
                  % (K, 1 - value(w, root), 1 - f, math.sqrt(ref / (1 - f)) - math.log(n)), flush=True)
