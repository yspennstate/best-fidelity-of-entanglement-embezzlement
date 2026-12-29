"""Regular families (coefficients that do not depend on n): the rate S/(2 ln n) and who reaches it."""
import math

import numpy as np

from figures import BLUE, GREEN, GREY, ORANGE, RED, plt, save
from huge import overlap
from universal import catalyst, entropy, overlap as exact_overlap

WEIGHTS = {
    "one": lambda t: np.ones_like(t),
    "loglog": lambda t: np.log(t + 3.0),
    "ramp": lambda t: np.minimum(1.0, ((t + 2.0) / 40.0) ** 2),
}


def spectrum(lnn, weight, h=5e-4, head=2 ** 16):
    """p_i = weight(ln i)/i, kept rank by rank below 2^16 and in geometric blocks above."""
    i = np.arange(1, head + 1, dtype=float)
    edges = np.append(np.exp(np.arange(math.log(head), lnn, h)), math.exp(lnn))
    lo, hi = edges[:-1], edges[1:]
    mid = np.sqrt(lo * hi)
    count = np.concatenate([np.ones(head), hi - lo])
    at = np.concatenate([i, mid])
    value = WEIGHTS[weight](np.log(at)) / at
    value /= np.sum(value * count)
    return value, count


def first_rank_sum(m, terms=10 ** 6):
    r = np.arange(1, terms + 1, dtype=float)
    return float(np.sum((r ** -0.5 - (m * np.ceil(r / m)) ** -0.5) ** 2))


if __name__ == "__main__":
    c2 = first_rank_sum(2)
    print("c for one ebit %.5f, limit of (1-F) ln n for 1/i: %.5f, bound S/2: %.5f"
          % (c2, (math.log(2) + c2) / 2, math.log(2) / 2))
    Ks = [10, 16, 25, 40, 65, 100, 160, 250, 400]
    for name, mu in (("ebit", (0.5, 0.5)), ("(0.8,0.2)", (0.8, 0.2))):
        S = entropy(mu)
        rows = {w: [] for w in WEIGHTS}
        print("target", name)
        for K in Ks:
            lnn = K * math.log(2)
            for w in WEIGHTS:
                rows[w].append((1 - overlap(*spectrum(lnn, w), mu)) * lnn / S)
            print("  n=2^%-3d  (1-F) ln n / S: 1/i %.4f   ln(ln i+3)/i %.4f   ramp %.4f"
                  % (K, rows["one"][-1], rows["loglog"][-1], rows["ramp"][-1]), flush=True)
        if name == "ebit":
            for w, c, lab in (("one", ORANGE, "$1/i$ (van Dam-Hayden)"), ("loglog", BLUE, "$\\ln(\\ln i+3)/i$"),
                              ("ramp", GREEN, "slow ramp $/i$")):
                plt.semilogx(Ks, rows[w], "o-", ms=4, color=c, label=lab)
            win = []
            for K in (10, 12, 14, 16, 18, 20):
                n = 2 ** K
                win.append((1 - exact_overlap(catalyst(n, True), mu)) * math.log(n) / S)
            plt.semilogx((10, 12, 14, 16, 18, 20), win, "s--", ms=4, color=RED, label="sine window (depends on $n$)")
            plt.axhline(0.5, color=GREY, lw=1.2)
            plt.text(Ks[-1], 0.485, "bound for regular families", ha="right", va="top", color=GREY, fontsize=9)
            plt.ylim(0, 1.55)
            plt.xticks([10, 20, 40, 100, 200, 400], ["10", "20", "40", "100", "200", "400"])
            plt.minorticks_off()
            plt.xlabel("$\\log_2 n$")
            plt.ylabel("$(1-F)\\,\\ln n\\,/\\,S$")
            plt.legend(fontsize=9)
            save("regular")
