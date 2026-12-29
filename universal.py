"""One catalyst for every target: p_i proportional to sin^2(pi (ln i + 2)/(ln n + 4)) / i.

Exact overlap (sorted Schmidt spectra) for several targets, against the van Dam-Hayden catalyst 1/i.
The last column is (1-F) (ln n + c)^2 / (pi^2 S^2 / 2), which should tend to 1.
"""
import math

import numpy as np


def catalyst(n, window):
    i = np.arange(1, n + 1, dtype=float)
    p = 1.0 / i
    if window:
        p *= np.sin(math.pi * (np.log(i) + 2.0) / (math.log(n) + 4.0)) ** 2
    return p / p.sum()


def overlap(p, mu):
    n = len(p)
    b = np.concatenate([p * x for x in mu])
    b.sort()
    top = b[::-1][:n]
    return float(np.sum(np.sqrt(top * p)))


def entropy(mu):
    return -sum(x * math.log(x) for x in mu)


if __name__ == "__main__":
    targets = {"ebit": (0.5, 0.5), "(0.8,0.2)": (0.8, 0.2), "(0.5,0.3,0.2)": (0.5, 0.3, 0.2), "flat 5": (0.2,) * 5}
    for name, mu in targets.items():
        S = entropy(mu)
        print("target %s, S=%.4f" % (name, S))
        for K in (10, 14, 18, 22):
            n = 2 ** K
            win = 1 - overlap(catalyst(n, True), mu)
            vdh = 1 - overlap(catalyst(n, False), mu)
            L = math.log(n)
            print("  n=2^%-2d  1-F window %.6f   1-F vDH %.6f   (1-F)L^2/(pi^2S^2/2) window %.4f"
                  % (K, win, vdh, win * L * L / (math.pi ** 2 * S * S / 2)), flush=True)
