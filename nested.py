import math
import numpy as np
N = 2 ** 20
i = np.arange(1, N + 1)
u = np.zeros(N)
x = i.copy()
b = 0.5
while x.any():
    u += b * (x & 1)
    x >>= 1
    b /= 2
f2 = np.sin(math.pi * (np.log(1 / u) + 2) / (np.log(i) + 4)) ** 2 / u
for mu in ((0.5, 0.5), (0.8, 0.2)):
    for n in (2 ** 8, 1500, 2 ** 13, 100003, 777777, 2 ** 20):
        v = np.sqrt(np.sort(f2[:n])[::-1] / f2[:n].sum())
        beta = np.sort(np.concatenate([v * math.sqrt(m) for m in mu]))[::-1][:n]
        err = 1 - float(v @ beta)
        print(mu, n, round(err, 5), "err*ln^2 n =", round(err * math.log(n) ** 2, 3))
