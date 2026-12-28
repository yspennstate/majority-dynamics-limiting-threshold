"""Simulation figures for majority dynamics on a torus.

Compiles sim.cpp, runs it and writes PDF figures to ../figs.  Raw output is kept
in ../data and reused.  Needs Python 3 with numpy and matplotlib and a C++17
compiler.  The file code/STOP stops the run before the next simulation.
The figures are illustrations; no statement in the paper depends on them.
"""
import os
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "..", "figs")
DATA = os.path.join(HERE, "..", "data")
SIM = os.path.join(HERE, "sim")
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "axes.linewidth": 0.6,
                     "lines.linewidth": 1.1, "lines.markersize": 3.5})
CMAP = ListedColormap(["#f2efe9", "#1f4e79"])
COLORS = ["#1f4e79", "#b4471f", "#3b7a3b", "#7a3b7a", "#777777"]


def sim(*args):
    name = "_".join(str(a) for a in args)
    path = os.path.join(DATA, name + ".txt")
    if not os.path.exists(path):
        if os.path.exists(os.path.join(HERE, "STOP")):
            raise SystemExit("stopped: the file code/STOP exists")
        out = subprocess.run([SIM] + [str(a) for a in args], check=True,
                             capture_output=True, text=True).stdout
        with open(path + ".part", "w") as fh:
            fh.write(out)
        os.replace(path + ".part", path)
    with open(path) as fh:
        return fh.read().split("\n")


def save(fig, name):
    fig.savefig(os.path.join(FIGS, name + ".pdf"), bbox_inches="tight",
                metadata={"CreationDate": None})
    plt.close(fig)


def grid(line, L):
    return np.array([c == "1" for c in line], dtype=float).reshape(L, L)


def snapshots():
    L = 96
    out = sim("snap", L, 0.55, 11)
    fig, axes = plt.subplots(1, 4, figsize=(6.4, 1.8))
    for ax, line, lab in zip(axes, out[:4], ["$t=0$", "$t=0.5$", "$t=1.5$", r"$t=\infty$"]):
        ax.imshow(grid(line, L), cmap=CMAP, interpolation="nearest")
        ax.set_title(lab)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(w_pad=0.5)
    save(fig, "snapshots")


def enhanced():
    L = 14
    out = sim("snap", L, 0.52, 5)
    first, last = grid(out[0], L), grid(out[3], L)
    diags = [tuple(map(int, s.split())) for s in out[4:] if s.strip()]
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 3.0))
    for ax, conf, lab, with_graph in ((axes[0], first, "initial spins and $\\mathcal{G}_\\infty$", True),
                                      (axes[1], last, "limiting spins", False)):
        for x in range(L):
            for y in range(L):
                for dx, dy in ((1, 0), (0, 1)):
                    a, b = x + dx, y + dy
                    if a < L and b < L and conf[x, y] == conf[a, b] == 1:
                        ax.plot([y, b], [x, a], color="#1f4e79", lw=2.0, zorder=1)
        if with_graph:
            for u, v in diags:
                ux, uy, vx, vy = u // L, u % L, v // L, v % L
                if abs(ux - vx) == 1 and abs(uy - vy) == 1 and first[ux, uy] == 1:
                    ax.plot([uy, vy], [ux, vx], color="#b4471f", lw=1.6, zorder=2)
        xs, ys = np.meshgrid(range(L), range(L), indexing="ij")
        ax.scatter(ys.ravel(), xs.ravel(), s=26, c=conf.ravel(), cmap=CMAP, vmin=0, vmax=1,
                   edgecolors="#333333", linewidths=0.6, zorder=3)
        ax.set_title(lab)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.axis("off")
    fig.tight_layout()
    save(fig, "enhanced")


def crossing_times():
    M, reps = 64, 400
    ps = [0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58, 0.59, 0.60, 0.62]
    res = np.array([[float(a) for a in sim("cross", M, reps, p)[0].split()] for p in ps])
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for j, lab in enumerate(["$t=0$", "$t=0.5$", "$t=1$", "$t=2$", r"$t=\infty$"]):
        ax.plot(ps, res[:, j], marker="os^dv"[j], color=COLORS[j], label=lab,
                ls="--" if j == 3 else "-")
    ax.set_xlabel("initial density $p$")
    ax.set_ylabel("crossing probability")
    ax.legend(frameon=False)
    save(fig, "crossing_times")


def crossing_sizes():
    ps = [0.47, 0.48, 0.49, 0.495, 0.50, 0.505, 0.51, 0.52, 0.53, 0.54]
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for j, (M, reps) in enumerate(((16, 2000), (32, 1500), (64, 1000), (128, 400))):
        ys = [float(sim("cross", M, reps, p)[0].split()[-1]) for p in ps]
        ax.plot(ps, ys, marker="os^d"[j], color=COLORS[j], label="$M=%d$" % M)
    ax.set_xlabel("initial density $p$")
    ax.set_ylabel(r"crossing probability at $t=\infty$")
    ax.legend(frameon=False)
    save(fig, "crossing_sizes")


def decay(mode, name, ps, Rs, reps, ylabel):
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for j, p in enumerate(ps):
        xs, ys, es = [], [], []
        for R in Rs:
            hit, n = map(int, sim(mode, R, reps, p)[0].split())
            if hit == 0:
                continue
            q = hit / n
            xs.append(R)
            ys.append(q)
            es.append(2 * np.sqrt(q * (1 - q) / n))
        ax.errorbar(xs, ys, yerr=es, marker="os^d"[j], color=COLORS[j], label="$p=%g$" % p, capsize=2)
    ax.set_yscale("log")
    ax.set_xlabel("radius $R$")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
    save(fig, name)


def flips():
    ps = [0.05 * k for k in range(1, 20)]
    ys = [float(sim("exact", 64, round(p, 2), 100)[0].split()[5]) for p in ps]
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    q = np.linspace(0, 1, 200)
    ax.plot(q, 2 * q * (1 - q), color=COLORS[1], label="bound $2p(1-p)$")
    ax.plot(ps, ys, "o", color=COLORS[0], label="flips per site, $64\\times64$ torus")
    ax.set_xlabel("initial density $p$")
    ax.set_ylabel("mean number of flips")
    ax.legend(frameon=False)
    save(fig, "flips")


def main():
    os.makedirs(FIGS, exist_ok=True)
    os.makedirs(DATA, exist_ok=True)
    subprocess.run(["c++", "-std=c++17", "-O2", "-o", SIM, os.path.join(HERE, "sim.cpp")], check=True)
    snapshots()
    enhanced()
    crossing_times()
    crossing_sizes()
    decay("arm", "arm", (0.55, 0.6, 0.65, 0.7), (4, 8, 16, 32), 2000,
          "probability of a zero arm")
    decay("decouple", "decouple", (0.5, 0.55, 0.6), (4, 6, 8, 10, 12), 4000,
          "probability of a change")
    flips()
    print("figures written")


if __name__ == "__main__":
    main()
