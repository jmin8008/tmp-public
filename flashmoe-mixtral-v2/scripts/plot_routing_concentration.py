#!/usr/bin/env python3
"""
Routing-concentration figure: cumulative expert-usage coverage (Lorenz-style)
for Mixtral 8x7B vs Qwen3-30B-A3B, averaged over layers.

x = fraction of experts pinned per layer (sorted by usage, descending)
y = cumulative share of expert selections covered
uniform routing => diagonal; concentrated routing => bows above diagonal.

Inputs:
  Mixtral: results/routing_bylayer_pre.csv  (e0_freq..e7_freq per layer)
  Qwen:    results/routing_qwen.csv.gz      (long format, phase=pre)
Output: results/routing_concentration.png
"""
import csv, gzip, math, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")

def mixtral_curve():
    # per-layer 8 freqs -> sorted desc cumulative; average over layers
    curves = []
    with open(os.path.join(RES, "routing_bylayer_pre.csv")) as f:
        for d in csv.DictReader(f):
            fr = sorted([float(d[f"e{e}_freq"]) for e in range(8)], reverse=True)
            curves.append(np.cumsum(fr))
    C = np.array(curves)              # [layers, 8]
    y = C.mean(0)
    x = np.arange(1, 9) / 8.0
    return np.concatenate([[0], x]), np.concatenate([[0], y]), 0.12

def qwen_curve():
    NE = 128
    cnt = defaultdict(lambda: np.zeros(NE))   # layer -> counts
    with gzip.open(os.path.join(RES, "routing_qwen.csv.gz"), "rt") as f:
        for d in csv.DictReader(f):
            if d["phase"] != "pre":
                continue
            cnt[int(d["layer"])][int(d["expert"])] += 1
    curves = []
    for L, c in cnt.items():
        fr = np.sort(c / c.sum())[::-1]
        curves.append(np.cumsum(fr))
    C = np.array(curves)
    y = C.mean(0)
    x = np.arange(1, NE + 1) / NE
    return np.concatenate([[0], x]), np.concatenate([[0], y]), 0.61

def main():
    mx, my, mg = mixtral_curve()
    qx, qy, qg = qwen_curve()

    plt.figure(figsize=(5.2, 4.0))
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="uniform routing")
    plt.plot(mx, my, "-o", color="#d62728", ms=3, lw=1.8,
             label=f"Mixtral 8$\\times$7B (8 exp, Gini {mg:.2f})")
    plt.plot(qx, qy, "-", color="#1f77b4", lw=2.0,
             label=f"Qwen3-30B-A3B (128 exp, Gini {qg:.2f})")
    # mark Qwen top-16/128 (=0.125) coverage
    i16 = np.argmin(np.abs(qx - 16/128))
    plt.plot([qx[i16]], [qy[i16]], "o", color="#1f77b4", ms=6)
    plt.annotate(f"top-16 experts (1.9 GB)\n$\\to$ {qy[i16]*100:.0f}% of reads",
                 xy=(qx[i16], qy[i16]), xytext=(0.18, 0.55),
                 fontsize=8, color="#1f77b4",
                 arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.8))
    plt.xlabel("fraction of experts pinned per layer (sorted by usage)")
    plt.ylabel("cumulative share of expert selections")
    plt.title("Expert-routing concentration (prefill, per-layer mean)")
    plt.legend(loc="lower right", fontsize=8)
    plt.grid(alpha=0.3)
    plt.xlim(0, 1); plt.ylim(0, 1)
    plt.tight_layout()
    out = os.path.join(RES, "routing_concentration.png")
    plt.savefig(out, dpi=150)
    print("wrote", out)

if __name__ == "__main__":
    main()
