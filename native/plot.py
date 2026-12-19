"""Render the benchmark from the published JSON and paired estimates."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

root = Path(__file__).parent / "results"
data = json.loads((root / "summary.json").read_text())
rows = data["timing"]["1000000"]
v = data["variance_study"]
batches = [json.loads(line) for line in (root / "variance.jsonl").read_text().splitlines()]
plain = np.array([r["stats"][1] for r in batches if r["antithetic"] == 0])
paired = np.array([r["stats"] for r in batches if r["antithetic"] == 1])
cv = paired[:, 1] - v["slopes"]["1"]["asian"] * (paired[:, 2] - v["controls"]["geometric"])
ink = "#132743"
slate = "#4c6380"
sea = "#007766"
grid = "#dce6ee"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": slate,
        "xtick.color": slate,
        "ytick.color": slate,
        "axes.edgecolor": grid,
    }
)
fig = plt.figure(figsize=(13.2, 5.9), facecolor="white")


def title(x, y, s, sz=12, bold=False, color=ink):
    fig.text(x, y, s, size=sz, weight="bold" if bold else "normal", color=color)


title(0.037, 0.895, "Option pricing and delta hedging in parallel", 21, True)
title(
    0.037,
    0.834,
    "252 daily observations per path     /     Intel Core Ultra 9 285     /     NVIDIA GeForce RTX 5090",
    11,
    False,
    slate,
)
title(0.037, 0.728, "Time to simulate 1 million paths", 14, True)
title(0.56, 0.728, "Arithmetic Asian call price", 14, True)
ax = fig.add_axes([0.155, 0.275, 0.32, 0.37])
b = fig.add_axes([0.61, 0.275, 0.34, 0.37])
for a in (ax, b):
    a.spines[["top", "right", "left"]].set_visible(False)
    a.tick_params(axis="both", length=0, pad=7)
    a.set_axisbelow(True)
labels = ["CPU, FP64", "GPU, FP64", "CPU, mixed", "GPU, mixed", "CPU, FP32", "GPU, FP32"]
keys = ["tiled_fp64", "gpu_fp64", "tiled_mixed", "gpu_mixed", "tiled_fp32", "gpu_fp32"]
times = [rows[key]["median_ms"] for key in keys]
ax.grid(axis="x", color=grid, linewidth=0.9)
ax.barh(np.arange(6), times, height=0.59, color=[slate, sea] * 3)
ax.set_yticks(np.arange(6), labels)
ax.set_xlim(0, max(times) * 1.27)
ax.invert_yaxis()
for i, t in enumerate(times):
    ax.annotate(
        f"{t:.2f}", xy=(t, i), xytext=(5, 0), textcoords="offset points", va="center", weight="bold"
    )
ax.set_xlabel("Median time in milliseconds, 21 trials", labelpad=9)
b.grid(axis="y", color=grid, linewidth=0.9)
b.scatter(range(1, 65), plain, s=15, color=slate, label="Plain Monte Carlo", alpha=0.87)
b.plot(
    range(1, 65),
    cv,
    marker="o",
    markersize=3,
    linewidth=1.4,
    color=sea,
    label="Antithetic + control",
)
b.set_xlim(0, 65)
b.set_xticks([1, 16, 32, 48, 64])
b.yaxis.set_major_formatter(FuncFormatter(lambda val, pos: f"{val:.2f}"))
b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=9)
b.set_xlabel("Independent seed, 100,000 paths per estimate", labelpad=9)
factor = 1 / np.sqrt(v["asian"]["combined"]["variance_ratio_to_plain"])
title(
    0.037,
    0.088,
    "Left    Each run includes random draws, three hedge strategies and expected shortfall. Allocations and warm-up are excluded.",
    10,
    False,
    slate,
)
title(
    0.037,
    0.043,
    f"Right   Combining the two variance reduction methods reduced the sample standard deviation by a factor of {factor:.1f} across 64 seeds.",
    10,
    False,
    slate,
)
fig.savefig(root / "comparison.png", dpi=150)
