"""1 - F*(n, m) for every n, from a weighted tree with O(log^2 n) vertices.

Usage: python tree.py n m
"""
import math
import sys
from bisect import bisect_left


def optimum_gap(n, m):
    """1 minus the largest eigenvalue of (T_n + T_n^*)/2."""
    marks = {0, n}
    floors, x = [], n
    while x:
        floors.append(x)
        x //= m
    ceils, x = [n], n
    while x > 1:
        x = -(-x // m)
        ceils.append(x)
    for x in floors + ceils:
        while x <= n:
            marks.add(x)
            x *= m
    b = sorted(marks)
    size = [hi - lo for lo, hi in zip(b, b[1:])]
    parent, weight2 = [0], [0.0]
    for k in range(1, len(size)):
        q = bisect_left(b, -(-b[k + 1] // m)) - 1
        parent.append(q)
        weight2.append(0.25 * (size[k] / (m * size[q])))
    beta = 1.0 / math.sqrt(m)

    def above(gap):
        """True if 1 - gap exceeds the largest eigenvalue: all pivots positive."""
        lam = 1.0 - gap
        acc = [0.0] * len(size)
        for k in range(len(size) - 1, 0, -1):
            d = lam - acc[k]
            if d <= 0.0:
                return False
            acc[parent[k]] += weight2[k] / d
        return lam - beta - acc[0] > 0.0

    lo, hi = 0.0, 1.0 - beta
    while hi - lo > 4e-16:
        mid = 0.5 * (lo + hi)
        if above(mid):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


if __name__ == "__main__":
    print(optimum_gap(int(sys.argv[1]), int(sys.argv[2])))
