"""Larger ranks for the non-flat test, each warm-started from the previous size."""
import math
import time

import numpy as np

from nonflat import optimise, value, window


def stretch(v, n):
    """Carry a catalyst to rank n at fixed u = ln i / ln rank, keeping the profile of v^2 i."""
    old = len(v)
    u_old = np.log(np.arange(1, old + 1)) / math.log(old)
    g = v * np.sqrt(np.arange(1, old + 1))
    i = np.arange(1, n + 1, dtype=float)
    w = np.interp(np.log(i) / math.log(n), u_old, g) / np.sqrt(i)
    w = np.sort(w)[::-1]
    return w / np.linalg.norm(w)


if __name__ == "__main__":
    for mu in ((0.5, 0.5), (0.95, 0.05), (0.8, 0.2)):
        root = np.sqrt(np.array(mu))
        S = -sum(x * math.log(x) for x in mu)
        ref = math.pi ** 2 * S * S / 2
        print("target", mu, flush=True)
        v = window(2 ** 9)
        prev = None
        for K in (9, 11, 13, 15, 17):
            t0 = time.time()
            n = 2 ** K
            start = stretch(v, n) if prev else v
            v, f = optimise(start, root, tol=(1 - value(start, root)) * 2e-7, iters=20000)
            ex = math.sqrt(ref / (1 - f)) - math.log(n)
            slope = "" if prev is None else "  slope %.3f" % (1 + (ex - prev) / (2 * math.log(2)))
            prev = ex
            print("  n=2^%-2d 1-F %.7f  excess %.3f%s   (%.0f s)" % (K, 1 - f, ex, slope, time.time() - t0), flush=True)
            np.save("v_%02d_%d.npy" % (round(mu[0] * 100), K), v)
            if time.time() - t0 > 150:
                break
