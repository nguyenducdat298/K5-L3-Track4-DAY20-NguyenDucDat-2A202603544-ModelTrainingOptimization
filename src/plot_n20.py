"""Figures for REPORT.md from runs/*/results.csv and eval_val.json (LocateAnything-Vision head, VOC2007).

    python src/plot_n20.py --chosen l2
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
FIG = ROOT / "figures"
COLORS = ["#2b6cb0", "#c05621", "#2f855a", "#6b46c1", "#b83280", "#718096", "#d69e2e"]


def rows(run):
    with open(RUNS / run / "results.csv") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chosen", required=True)
    a = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    runs = sorted(p.name for p in RUNS.iterdir() if (p / "results.csv").exists())

    fig, ax = plt.subplots(1, 4, figsize=(20, 4.2))
    for i, r in enumerate(runs):
        d = rows(r)
        ep = [x["epoch"] for x in d]
        c = COLORS[i % len(COLORS)]
        ax[0].plot(ep, [x["train_loss"] for x in d], c=c, label=r)
        ax[1].plot(ep, [x["val_f1_50"] for x in d], c=c, label=r)
        ax[2].plot(ep, [x["val_recall"] for x in d], c=c, label=r)
        ax[3].plot(ep, [x["lr"] for x in d], c=c, label=r)
    for x, t in zip(ax, ["train loss (focal+L1+GIoU)", "val F1@IoU0.5 (conf 0.35)", "val recall (conf 0.35)", "learning rate"]):
        x.set_title(t); x.set_xlabel("epoch"); x.grid(alpha=.3)
    ax[0].set_yscale("log"); ax[3].set_yscale("log")
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "n20_curves.png", dpi=110)

    fig, ax = plt.subplots(figsize=(8, 4))
    vals = [json.loads((RUNS / r / "eval_val.json").read_text()) for r in runs]
    xs = range(len(runs))
    ax.bar([x - .2 for x in xs], [v["f1_50"] for v in vals], .4, label="F1@0.5", color=COLORS[0])
    ax.bar([x + .2 for x in xs], [v["recall"] for v in vals], .4, label="recall", color=COLORS[1])
    ax.set_xticks(list(xs)); ax.set_xticklabels(runs, rotation=20)
    ax.set_title("val (200 ảnh), conf 0.35, checkpoint tốt nhất theo val F1"); ax.legend(); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(RUNS / "val_bars.png", dpi=110)

    ch = f"{a.chosen}_s0"
    cv = json.loads((RUNS / ch / "eval_val.json").read_text())["curves"]
    thr = json.loads((RUNS / ch / "threshold.json").read_text())["chosen"]["conf"] if (RUNS / ch / "threshold.json").exists() else None
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, c in zip(["precision", "recall", "f1"], COLORS):
        ax.plot(cv["conf"], cv[k], c=c, label=k)
    ax.axvline(0.25, ls=":", c="gray", label="0.25 mặc định")
    if thr is not None:
        ax.axvline(thr, ls="--", c="k", label=f"chọn trên val {thr}")
    ax.set_xlabel("ngưỡng confidence"); ax.set_title(f"{ch}: P/R/F1 theo ngưỡng (val)"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "threshold.png", dpi=110)
    print("wrote figures/n20_curves.png, runs/val_bars.png, figures/threshold.png")


if __name__ == "__main__":
    main()
