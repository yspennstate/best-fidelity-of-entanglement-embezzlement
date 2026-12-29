"""All figures of the paper on optimal embezzlement. Run: python figures.py [name ...]"""
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from exact import equation, full, jacobi, overlap as flat_overlap
from huge import blocks, overlap as block_overlap
from universal import catalyst, entropy, overlap as target_overlap

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figs")
BLUE, ORANGE, GREEN, RED, GREY = "#1f5f99", "#d9772b", "#3a8a4a", "#b03a3a", "#8a8a8a"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "figure.figsize": (6.2, 3.4), "savefig.bbox": "tight"})
ALL = []


def figure(fn):
    ALL.append(fn)
    return fn


def save(name):
    os.makedirs(OUT, exist_ok=True)
    plt.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close("all")


def jmatrix(K, m):
    b = 1 / math.sqrt(m)
    J = np.zeros((K + 1, K + 1))
    J[0, 0] = b
    for k in range(K):
        J[k, k + 1] = J[k + 1, k] = 0.5 * (math.sqrt(1 - b * b) if k == 0 else 1.0)
    return J


def top_vector(K, m):
    w, v = np.linalg.eigh(jmatrix(K, m))
    x = v[:, -1]
    return x * np.sign(x.sum())


def level_sizes(K, m):
    return [1] + [m ** k - m ** (k - 1) for k in range(1, K + 1)]


def optimal_spectrum(K, m):
    x = top_vector(K, m)
    return np.concatenate([np.full(s, x[k] ** 2 / s) for k, s in enumerate(level_sizes(K, m))])


def box(ax, x, y, w, h, text, color):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, lw=1.4, color=color))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color)


def blank(w=6.2, h=3.0):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.axis("off")
    return ax


@figure
def task():
    ax = blank()
    box(ax, 0, 1.2, 2.2, 1.1, "Alice\ncatalyst $A$\ntarget $A'$", BLUE)
    box(ax, 5.8, 1.2, 2.2, 1.1, "Bob\ncatalyst $B$\ntarget $B'$", ORANGE)
    ax.plot([2.2, 5.8], [2.05, 2.05], color=GREEN, lw=2)
    ax.text(4, 2.2, "shared catalyst $\\xi$", ha="center", color=GREEN)
    ax.text(4, 1.5, "local unitaries only,\nno communication", ha="center", color=GREY)
    ax.text(4, 0.35, "$\\xi\\otimes|00\\rangle\\ \\ \\longrightarrow\\ \\ \\approx\\ \\xi\\otimes$ a new entangled pair", ha="center")
    ax.set_xlim(-0.2, 8.2)
    ax.set_ylim(0, 2.6)
    save("task")


@figure
def circuit():
    ax = blank(6.2, 3.2)
    names = ["target $A'$", "$q_{K-1}$", "$q_{K-2}$", "$\\vdots$", "$q_1$", "$q_0$"]
    ys = [5, 4, 3, 2, 1, 0]
    order_out = ["$q_0$ (new half pair)", "0", "$q_{K-1}$", "$\\vdots$", "$q_2$", "$q_1$"]
    for y, n, o in zip(ys, names, order_out):
        ax.text(-0.3, y, n, ha="right", va="center")
        ax.text(6.3, y, o, ha="left", va="center", color=GREEN if y == 5 else "black")
    for y in ys[:-1]:
        ax.add_patch(FancyArrowPatch((0, y), (6, y - 1), arrowstyle="-", connectionstyle="arc3,rad=0", color=BLUE, lw=1.2))
    ax.add_patch(FancyArrowPatch((0, 0), (6, 5), arrowstyle="-", color=ORANGE, lw=1.6))
    ax.set_xlim(-2.2, 9)
    ax.set_ylim(-0.6, 5.6)
    save("circuit")


@figure
def matrixT():
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.0))
    for ax, (n, m) in zip(axes, ((16, 2), (27, 3))):
        T = np.zeros((n, n))
        for r in range(n):
            T[r, r // m] = 1 / math.sqrt(m)
        ax.imshow(T, cmap="Blues")
        ax.set_title("$n=%d,\\ m=%d$" % (n, m))
        ax.set_xlabel("$i$")
        ax.set_ylabel("$r$")
    plt.tight_layout()
    save("matrixT")


@figure
def levels():
    ax = blank(6.2, 2.4)
    x = 0.0
    for k, s in enumerate([1, 1, 2, 4, 8, 16]):
        w = s * 0.25
        ax.add_patch(Rectangle((x, 0), w, 0.8, color=plt.cm.Blues(0.3 + 0.12 * k)))
        ax.text(x + w / 2, -0.25, "$L_%d$" % k, ha="center")
        ax.text(x + w / 2, 0.95, str(s), ha="center", color=GREY)
        if k:
            ax.add_patch(FancyArrowPatch((x - 0.1, 1.25), (x + w / 2, 1.25), arrowstyle="->", mutation_scale=9, color=ORANGE))
        x += w + 0.08
    ax.text(x / 2, 1.55, "$T$ carries the uniform vector of one level to that of the next", ha="center", color=ORANGE)
    ax.set_xlim(-0.3, x + 0.1)
    ax.set_ylim(-0.5, 1.8)
    save("levels")


@figure
def chain():
    ax = blank(6.2, 2.0)
    for k in range(7):
        ax.add_patch(Circle((k, 0), 0.11, color=BLUE))
        ax.text(k, -0.38, "$u_%d$" % k if k < 6 else "$u_K$", ha="center")
        if k < 6:
            ax.plot([k + 0.11, k + 0.89], [0, 0], color="black", lw=1.2)
            if k:
                ax.text(k + 0.5, 0.1, "$1/2$", ha="center", fontsize=9)
    ax.text(0.5, -0.16, "$c/2$", ha="center", fontsize=9, color=RED)
    ax.add_patch(Circle((0, 0.31), 0.2, fill=False, color=ORANGE, lw=1.4))
    ax.text(0.35, 0.42, "$\\beta=m^{-1/2}$", color=ORANGE, va="center")
    ax.text(3.2, 0.55, "$c=\\sqrt{1-\\beta^2}$", color=RED, ha="center")
    ax.set_xlim(-0.5, 6.5)
    ax.set_ylim(-0.6, 0.75)
    ax.set_aspect("equal")
    save("chain")


@figure
def spectrumJ():
    for K, c in ((6, BLUE), (14, ORANGE), (30, GREEN)):
        w = np.linalg.eigvalsh(jmatrix(K, 2))[::-1]
        plt.plot(np.arange(len(w)) / len(w), w, "o", ms=3, color=c, label="$K=%d$" % K)
    plt.xlabel("eigenvalue number / $(K+1)$")
    plt.ylabel("eigenvalue of $J_K$")
    plt.legend()
    save("spectrumJ")


@figure
def rootfig():
    b = 2 ** -0.5
    t = np.linspace(0.001, 0.75, 600)
    for K, c in ((3, BLUE), (6, ORANGE), (12, GREEN)):
        f = 2 * (np.cos(t) - b) * np.sin((K + 1) * t) - (1 - b * b) * np.sin(K * t)
        plt.plot(t, f, color=c, label="$K=%d$" % K)
        theta = math.acos(equation(K, 2))
        plt.plot([theta], [0], "o", color=c)
    plt.axhline(0, color=GREY, lw=0.8)
    plt.xlabel("$\\theta$")
    plt.ylabel("$2(\\cos\\theta-\\beta)\\sin(K+1)\\theta-(1-\\beta^2)\\sin K\\theta$")
    plt.legend()
    save("rootfig")


@figure
def sines():
    for K, c in ((6, BLUE), (14, ORANGE), (40, GREEN)):
        x = top_vector(K, 2)
        plt.plot(np.arange(K + 1) / K, x * math.sqrt(K), "o-", ms=3, color=c, label="$K=%d$" % K)
    plt.xlabel("level $k/K$")
    plt.ylabel("$x_k\\sqrt{K}$")
    plt.legend()
    save("sines")


@figure
def catalysts():
    K = 12
    n = 2 ** K
    i = np.arange(1, n + 1)
    vdh = (1.0 / i) / np.sum(1.0 / i)
    plt.loglog(i, vdh, color=GREY, label="van Dam-Hayden, $p_i\\propto 1/i$")
    plt.loglog(i, optimal_spectrum(K, 2), color=BLUE, label="optimal")
    plt.loglog(i, catalyst(n, True), color=ORANGE, label="sine window")
    plt.xlabel("$i$")
    plt.ylabel("$p_i$")
    plt.legend()
    save("catalysts")


@figure
def profile():
    for K, c in ((14, BLUE), (60, GREEN)):
        x = top_vector(K, 2)
        plt.plot(np.arange(K + 1) / K, x ** 2 * K, "o", ms=3, color=c, label="optimal, $K=%d$" % K)
    n = 2 ** 14
    i = np.arange(1, n + 1)
    for p, c, lab in ((catalyst(n, True), ORANGE, "sine window, $n=2^{14}$"),
                      ((1.0 / i) / np.sum(1.0 / i), GREY, "van Dam-Hayden, $n=2^{14}$")):
        cum = np.cumsum(p)
        u = np.log(i) / math.log(n)
        grid = np.linspace(0, 1, 25)
        mass = np.interp(grid, u, cum)
        plt.plot(0.5 * (grid[1:] + grid[:-1]), np.diff(mass) / np.diff(grid), color=c, label=lab)
    u = np.linspace(0, 1, 200)
    plt.plot(u, 2 * np.sin(math.pi * u) ** 2, "--", color="black", label="$2\\sin^2\\pi u$")
    plt.xlabel("$u=\\ln i/\\ln n$")
    plt.ylabel("probability per unit of $u$")
    plt.legend(fontsize=9)
    save("profile")


@figure
def fidelity():
    for m, c in ((2, BLUE), (3, ORANGE), (5, GREEN)):
        K = np.arange(1, 26)
        plt.plot(K * math.log2(m), [jacobi(int(k), m) for k in K], "o-", ms=3, color=c, label="optimal, $m=%d$" % m)
    qs = np.arange(1, 19)
    plt.plot(qs, [target_overlap(catalyst(2 ** int(q), False), (0.5, 0.5)) for q in qs], "--", color=GREY, label="van Dam-Hayden, $m=2$")
    plt.xlim(0, 30)
    plt.xlabel("$\\log_2 n$ (catalyst qubits per side)")
    plt.ylabel("fidelity $F$")
    plt.legend()
    save("fidelity")


@figure
def infidelity():
    K = np.unique(np.round(np.logspace(0.3, 3, 28)).astype(int))
    plt.loglog(K, [1 - jacobi(int(k), 2) for k in K], "o", ms=3, color=BLUE, label="optimal")
    plt.loglog(K, math.pi ** 2 / (2 * (K + 2 / (1 - 2 ** -0.5)) ** 2), color=BLUE, lw=1, label="$\\pi^2/2(K+6.83)^2$")
    qs = [10, 20, 40, 80, 160, 320]
    plt.loglog(qs, [1 - block_overlap(*blocks(q * math.log(2), False), (0.5, 0.5)) for q in qs], "s", color=GREY, label="van Dam-Hayden")
    plt.loglog(K, 0.57 / K, "--", color=GREY, lw=1, label="$0.57/K$")
    plt.xlabel("$K=\\log_2 n$")
    plt.ylabel("$1-F$ for one ebit")
    plt.legend()
    save("infidelity")


@figure
def constant():
    K = np.unique(np.round(np.logspace(0.5, 3.2, 30)).astype(int))
    for m, c in ((2, BLUE), (3, ORANGE), (5, GREEN)):
        plt.semilogx(K, [(1 - jacobi(int(k), m)) * k * k / (math.pi ** 2 / 2) for k in K], color=c, label="$m=%d$" % m)
    plt.axhline(1, color=GREY, lw=0.8)
    plt.xlabel("$K=\\log_m n$")
    plt.ylabel("$(1-F^*)K^2/(\\pi^2/2)$")
    plt.legend()
    save("constant")


@figure
def shift():
    K = np.arange(3, 60)
    for m, c in ((2, BLUE), (3, ORANGE), (5, GREEN)):
        eff = [math.pi / math.acos(jacobi(int(k), m)) - k for k in K]
        plt.plot(K, eff, color=c, label="$m=%d$" % m)
        plt.axhline(2 / (1 - m ** -0.5), color=c, lw=0.8, ls="--")
    plt.xlabel("$K$")
    plt.ylabel("$\\pi/\\theta_K-K$")
    plt.legend(loc="center right", bbox_to_anchor=(1.0, 0.56))
    save("shift")


@figure
def alln():
    ns = np.arange(2, 260)
    plt.plot(ns, [full(int(n), 2, sweeps=4000) for n in ns], color=BLUE, label="largest eigenvalue for every $n$")
    pows = [2, 4, 8, 16, 32, 64, 128, 256]
    plt.plot(pows, [jacobi(int(math.log2(n)), 2) for n in pows], "o", color=ORANGE, label="$n=2^K$, formula")
    plt.xlabel("$n$")
    plt.ylabel("$F^*(n,2)$")
    plt.legend()
    save("alln")


@figure
def vectorfull():
    for n, c in ((256, BLUE), (384, ORANGE)):
        parent = np.arange(n) // 2
        v = np.ones(n) / math.sqrt(n)
        for _ in range(6000):
            w = 0.5 * (v[parent] + np.bincount(parent, weights=v, minlength=n)) / math.sqrt(2) + v
            v = w / np.linalg.norm(w)
        plt.loglog(np.arange(1, n + 1), v ** 2, color=c, label="$n=%d$" % n)
    plt.xlabel("$i$")
    plt.ylabel("optimal $p_i$")
    plt.legend()
    save("vectorfull")


@figure
def random():
    rng = np.random.default_rng(3)
    n = 32
    vals = []
    for t in range(6000):
        alpha = (0.2, 0.6, 2.0)[t % 3]
        vals.append(flat_overlap(rng.dirichlet(np.ones(n) * alpha), 2))
    plt.hist(vals, bins=60, color=GREY, label="random catalysts")
    for val, c, lab in ((jacobi(5, 2), BLUE, "optimum"), (target_overlap(catalyst(n, False), (0.5, 0.5)), ORANGE, "van Dam-Hayden"),
                        (1 / math.sqrt(2), RED, "no catalyst")):
        plt.axvline(val, color=c, label=lab)
    plt.xlabel("fidelity, $n=32$, one ebit")
    plt.ylabel("number of samples")
    plt.legend()
    save("random")


@figure
def rankspectra():
    K = 5
    p = optimal_spectrum(K, 2)
    n = len(p)
    r = np.arange(1, n + 1)
    plt.step(r, np.sqrt(np.sort(p)[::-1]), where="mid", color=BLUE, label="catalyst, $\\alpha_r$")
    q = np.sort(np.concatenate([p / 2, p / 2]))[::-1]
    plt.step(np.arange(1, 2 * n + 1), np.sqrt(q), where="mid", color=ORANGE, label="catalyst and pair, $\\beta_r$")
    plt.axvline(n + 0.5, color=GREY, lw=0.8)
    plt.yscale("log")
    plt.xlabel("rank $r$")
    plt.ylabel("Schmidt coefficient")
    plt.legend()
    save("rankspectra")


@figure
def universalratio():
    Ks = [16, 22, 30, 40, 70, 100, 200, 400]
    for mu, c, lab in (((0.5, 0.5), BLUE, "one ebit"), ((0.8, 0.2), ORANGE, "(0.8, 0.2)"),
                       ((0.5, 0.3, 0.2), GREEN, "(0.5, 0.3, 0.2)"), ((0.2,) * 5, RED, "rank 5, flat")):
        S = entropy(mu)
        ratio = []
        for K in Ks:
            lnn = K * math.log(2)
            ratio.append((1 - block_overlap(*blocks(lnn, True, h=5e-4), mu)) * lnn ** 2 / (math.pi ** 2 * S * S / 2))
        plt.semilogx(Ks, ratio, "o-", color=c, label=lab)
    plt.axhline(1, color=GREY, lw=0.8)
    plt.xticks([20, 40, 100, 200, 400], ["20", "40", "100", "200", "400"])
    plt.minorticks_off()
    plt.xlabel("$\\log_2 n$")
    plt.ylabel("$(1-F)\\,\\ln^2 n\\,/\\,(\\pi^2S^2/2)$")
    plt.legend()
    save("universalratio")


@figure
def universalerror():
    Ks = [8, 12, 16, 20, 40, 80, 160]
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 4.6), sharex=True)
    for ax, (mu, lab) in zip(axes.ravel(), (((0.5, 0.5), "one ebit"), ((0.8, 0.2), "(0.8, 0.2)"),
                                            ((0.5, 0.3, 0.2), "(0.5, 0.3, 0.2)"), ((0.2,) * 5, "rank 5, flat"))):
        for window, c, name in ((True, BLUE, "window"), (False, GREY, "vDH")):
            ax.loglog(Ks, [1 - block_overlap(*blocks(K * math.log(2), window), mu) for K in Ks], "o-", ms=3, color=c, label=name)
        ax.set_title(lab, fontsize=10)
    axes[0, 0].legend()
    for ax in axes[1]:
        ax.set_xlabel("$\\log_2 n$")
    for ax in axes[:, 0]:
        ax.set_ylabel("$1-F$")
    plt.tight_layout()
    save("universalerror")


def sorted_surprisals(K, mu):
    n = 2 ** K
    p = catalyst(n, True)
    b = np.sort(np.concatenate([p * x for x in mu]))[::-1][:n]
    return n, p, b


@figure
def displacement():
    S = entropy((0.8, 0.2))
    for K, c in ((14, BLUE), (20, ORANGE)):
        n, p, b = sorted_surprisals(K, (0.8, 0.2))
        x = np.log(p / b)
        r = np.arange(1, n + 1)
        ell = math.log(n) + 4
        u = (np.log(r) + 2) / ell
        pick = np.unique(np.round(np.logspace(1, math.log10(n - 1), 500)).astype(int))
        plt.plot(u[pick], x[pick] * ell, ".", ms=2.5, color=c, label="$n=2^{%d}$" % K)
    u = np.linspace(0.1, 0.9, 200)
    plt.plot(u, 2 * math.pi * S / np.tan(math.pi * u), color="black", lw=1, label="$2\\pi S\\cot\\pi u$")
    plt.ylim(-10, 10)
    plt.xlabel("$u=(\\ln r+2)/(\\ln n+4)$")
    plt.ylabel("$x_r\\,(\\ln n+4)$")
    plt.legend()
    save("displacement")


@figure
def budget():
    K = 20
    n, p, b = sorted_surprisals(K, (0.5, 0.5))
    part = 0.5 * (np.sqrt(p) - np.sqrt(b)) ** 2
    ell = math.log(n) + 4
    u = (np.log(np.arange(1, n + 1)) + 2) / ell
    grid = np.linspace(2 / ell, (math.log(n) + 2) / ell, 41)
    mass = np.interp(grid, u, np.cumsum(part))
    plt.bar(grid[:-1], np.diff(mass) / np.diff(grid), width=np.diff(grid), align="edge", color=BLUE, label="exact, $n=2^{20}$")
    t = np.linspace(grid[0], grid[-1], 200)
    S = math.log(2)
    plt.plot(t, (math.pi * S / ell) ** 2 * np.cos(math.pi * t) ** 2, color=ORANGE, label="$(\\pi S/\\ell)^2\\cos^2\\pi u$")
    plt.xlabel("$u=(\\ln r+2)/\\ell$, $\\ell=\\ln n+4$")
    plt.ylabel("contribution to $1-F$ per unit of $u$")
    plt.legend()
    save("budget")


@figure
def windows():
    u = np.linspace(0.0005, 0.9995, 2000)
    shapes = {"$\\sin^2$": np.sin(math.pi * u) ** 2, "$\\sin^4$": np.sin(math.pi * u) ** 4,
              "$u^2(1-u)^2$": (u * (1 - u)) ** 2, "$u(1-u)$": u * (1 - u), "triangle": np.minimum(u, 1 - u)}
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.2, 2.9))
    values = []
    for (name, w), c in zip(shapes.items(), (BLUE, ORANGE, GREEN, RED, GREY)):
        du = u[1] - u[0]
        w = w / (w.sum() * du)
        left.plot(u, w, color=c, label=name)
        J = float(np.sum(np.gradient(w, du) ** 2 / w) * du)
        values.append(J / (4 * math.pi ** 2))
    left.set_xlabel("$u$")
    left.legend(fontsize=8)
    right.bar(range(len(values)), np.minimum(values, 3), color=(BLUE, ORANGE, GREEN, RED, GREY))
    right.set_xticks(range(len(values)), list(shapes), fontsize=8, rotation=30)
    right.set_ylabel("$J/4\\pi^2$ (cut at 3)")
    plt.tight_layout()
    save("windows")


@figure
def capacity():
    rng = np.random.default_rng(5)
    mu = (0.5, 0.5)
    S = entropy(mu)

    def point(p):
        p = np.sort(p)[::-1]
        b = np.sort(np.concatenate([p * x for x in mu]))[::-1]
        a = np.concatenate([p, np.zeros(len(b) - len(p))])
        h = math.sqrt(max(0.0, 2 - 2 * float(np.sum(np.sqrt(a * b)))))
        r = (a + b) / 2
        s = -np.log(r[r > 0])
        V = float(np.sum(r[r > 0] * (s - np.sum(r[r > 0] * s)) ** 2))
        return V, h

    pts = []
    for n in (8, 32, 128, 512, 2048):
        for alpha in (0.1, 0.5, 2.0):
            for _ in range(25):
                pts.append(point(rng.dirichlet(np.ones(n) * alpha)))
        pts.append(point(catalyst(n, True)))
        pts.append(point(catalyst(n, False)))
    V, h = np.array(pts).T
    plt.semilogy(V, h, ".", ms=3, color=GREY, label="random and structured catalysts")
    v = np.linspace(V.min(), V.max(), 300)
    plt.semilogy(v, np.sqrt(v + S) - np.sqrt(v), color=RED, label="least $h$ allowed by the bound")
    plt.xlabel("variance of surprisal $W$ of the mean spectrum")
    plt.ylabel("$h=\\sqrt{2(1-F)}$")
    plt.legend()
    save("capacity")


@figure
def capacitygrowth():
    Ks = np.arange(4, 21)
    for window, c, lab in ((True, BLUE, "sine window"), (False, GREY, "van Dam-Hayden")):
        vals = []
        for K in Ks:
            p = catalyst(2 ** int(K), window)
            s = -np.log(p)
            vals.append(float(np.sum(p * (s - np.sum(p * s)) ** 2)) / math.log(2 ** int(K)) ** 2)
        plt.plot(Ks, vals, "o-", ms=3, color=c, label=lab)
    plt.axhline(1 / 12 - 1 / (2 * math.pi ** 2), color=BLUE, ls="--", lw=0.8)
    plt.axhline(1 / 12, color=GREY, ls="--", lw=0.8)
    plt.xlabel("$\\log_2 n$")
    plt.ylabel("$C/\\ln^2 n$")
    plt.legend()
    save("capacitygrowth")


@figure
def qubits():
    eps = np.logspace(-1.3, -4, 60)
    b = 2 ** -0.5
    plt.loglog(eps, math.pi / np.sqrt(2 * eps) - 2 / (1 - b), color=BLUE, label="optimal")
    plt.loglog(eps, 0.5 * 1.13 / eps, color=GREY, label="van Dam-Hayden (about $0.57/(1-F)$)")
    plt.gca().invert_xaxis()
    plt.xlabel("allowed infidelity $1-F$")
    plt.ylabel("catalyst qubits per side")
    plt.legend()
    save("qubits")


@figure
def noisy():
    K = np.arange(0, 21)
    F = np.array([jacobi(int(k), 2) if k else 2 ** -0.5 for k in K])
    for p, c in ((0.0, "black"), (0.001, BLUE), (0.005, ORANGE), (0.02, GREEN)):
        val = F ** 2 * (1 - p) ** (2 * K)
        plt.plot(K, val, "o-", ms=3, color=c, label="error per swap %g" % p)
    plt.xlabel("catalyst qubits per side $K$")
    plt.ylabel("$F^2(1-p)^{2K}$")
    plt.legend()
    save("noisy")


@figure
def amplitudes():
    fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.4), sharey=True)
    for ax, K in zip(axes, (2, 4, 8)):
        x = top_vector(K, 2)
        ax.bar(range(K + 1), x, color=BLUE)
        ax.set_title("$K=%d$, $F=%.3f$" % (K, jacobi(K, 2)), fontsize=10)
        ax.set_xlabel("pairs level $k$")
    axes[0].set_ylabel("$x_k$")
    plt.tight_layout()
    save("amplitudes")


@figure
def rankm():
    ebits = np.arange(1, 9)
    for eps, c in ((0.01, BLUE), (0.001, ORANGE)):
        need = []
        for e in ebits:
            m = 2 ** int(e)
            K = 1
            while 1 - jacobi(K, m) > eps:
                K += 1
            need.append(K * e)
        plt.plot(ebits, need, "o-", color=c, label="optimal, $1-F\\leq$ %g" % eps)
        plt.plot(ebits, math.pi / math.sqrt(2 * eps) * ebits, "--", color=c, lw=0.8)
    plt.xlabel("ebits borrowed, $\\log_2 m$")
    plt.ylabel("catalyst qubits per side")
    plt.legend()
    save("rankm")


if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or fn.__name__ in want:
            fn()
            print(fn.__name__, flush=True)
