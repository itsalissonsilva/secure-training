"""Regenerate the write-up's figures without importing the trainer or a key."""
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"


def predictions():
    report = json.loads((HERE / "check-result.json").read_text(encoding="utf-8"))
    changed = report["variants"]["rounded_0"]["changes"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.1), layout="constrained")
    for ax, record in zip(axes, changed, strict=True):
        truth = record["truth"]
        other = record["before"] if record["after"] == truth else record["after"]
        for label, color, marker in [(truth, "#1f77b4", "o"), (other, "#d55e00", "s")]:
            y = [v[label] for v in record["distances"]]
            ax.plot([0, 1], y, color=color, lw=2.4, marker=marker, ms=7, label=f"Class {label}")
            ax.annotate(f"{y[0]:.2f}", (0, y[0]), (-9, 0), textcoords="offset points",
                        va="center", ha="right", color=color, fontsize=11)
            ax.annotate(f"{y[1]:.2f}", (1, y[1]), (9, 0), textcoords="offset points",
                        va="center", ha="left", color=color, fontsize=11)
        ax.set_title(f'Sample {record["row"]} (true class {truth})', fontsize=13, pad=32)
        ax.set_xticks([0, 1], ["Original", "Rounded"])
        ax.set_xlim(-.26, 1.26)
        ax.margins(y=.16)
        ax.grid(axis="y", alpha=.24)
        ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1))
    axes[0].set_ylabel("Distance to class center", fontsize=11)
    fig.savefig(FIGURES / "secure-distances.png", dpi=160)
    plt.close(fig)


def timing():
    with (HERE / "timings.csv").open(encoding="ascii", newline="") as data:
        rows = list(csv.DictReader(data))
    fig, ax = plt.subplots(figsize=(9, 3.9), layout="constrained")
    for field, color, label in [("once_ns", "#1f77b4", "Verify once per batch"),
                                ("per_row_ns", "#d55e00", "Verify for each row")]:
        times = sorted(int(r[field]) / 1e6 for r in rows)
        ranks = [100 * i / len(times) for i in range(1, len(times) + 1)]
        ax.step([0, *times, 100], [0, *ranks, 100], where="post", lw=2, color=color, label=label)
        ax.scatter(median(times), 50, color=color, zorder=4, s=38)
        ax.annotate(f"{median(times):.3f} ms", (median(times), 50), xytext=(14, -4),
                    textcoords="offset points", color=color, fontsize=11)
    ax.set(xlabel="Elapsed time for 34 predictions (ms)", ylabel="Batches completed (%)",
           title="Time to verify and predict, 100 paired runs", xlim=(0, 100), ylim=(-3, 105))
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks(range(0, 101, 10))
    ax.grid(alpha=.23)
    ax.legend(loc="lower right", framealpha=1)
    fig.savefig(FIGURES / "secure-timing.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    predictions()
    timing()
