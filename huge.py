"""The same overlaps for catalysts of rank up to 2^400, with the spectrum stored in blocks.

Ranks below 2^16 are kept one by one; above that, geometric blocks of relative width h with one value each.
"""
import math

import numpy as np

from universal import entropy


def blocks(lnn, window, h=2e-3, head=2 ** 16):
    i = np.arange(1, head + 1, dtype=float)
    tail_edges = np.exp(np.arange(math.log(head), lnn, h))
    tail_edges = np.append(tail_edges, math.exp(lnn))
    lo, hi = tail_edges[:-1], tail_edges[1:]
    mid = np.sqrt(lo * hi)
    count = np.concatenate([np.ones(head), hi - lo])
    at = np.concatenate([i, mid])
    value = 1.0 / at
    if window:
        value *= np.sin(math.pi * (np.log(at) + 2.0) / (lnn + 4.0)) ** 2
    value /= np.sum(value * count)
    return value, count


def overlap(value, count, mu):
    vb = np.concatenate([value * x for x in mu])
    cb = np.tile(count, len(mu))
    order = np.argsort(-vb, kind="stable")
    vb, cb = vb[order], cb[order]
    end_a, end_b = np.cumsum(count), np.cumsum(cb)
    n = end_a[-1]
    ends = np.union1d(end_a, end_b[end_b < n])
    width = np.diff(np.concatenate([[0.0], ends]))
    ia = np.minimum(np.searchsorted(end_a, ends, side="left"), len(value) - 1)
    ib = np.minimum(np.searchsorted(end_b, ends, side="left"), len(vb) - 1)
    return float(np.sum(np.sqrt(value[ia] * vb[ib]) * width))


if __name__ == "__main__":
    for name, mu in (("(0.8,0.2)", (0.8, 0.2)), ("ebit", (0.5, 0.5)), ("(0.5,0.3,0.2)", (0.5, 0.3, 0.2)), ("flat 5", (0.2,) * 5)):
        S = entropy(mu)
        print("target", name)
        for K in (22, 40, 100, 200, 400):
            lnn = K * math.log(2)
            win = 1 - overlap(*blocks(lnn, True), mu)
            vdh = 1 - overlap(*blocks(lnn, False), mu)
            print("  n=2^%-3d  window ratio %.4f   1-F vDH times ln n / S = %.4f"
                  % (K, win * lnn ** 2 / (math.pi ** 2 * S * S / 2), vdh * lnn / S), flush=True)
