"""Render matched force and model-work comparisons from audited CSVs."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent
DIR = ROOT / "speed_results"
BLUE = "#11777b"
GRAY = "#8e9dae"
DARK = "#172e46"
RED = "#ba4527"


def curve(ax, name, title):
    for source, case, color in [
        ("peak_results", name, GRAY),
        ("speed_results", "fast_" + name, BLUE),
    ]:
        trial = ROOT / source / case
        data = [json.loads(line) for line in (trial / "trace.jsonl").read_text().splitlines()]
        calls = data[-1]["calls"]
        for label in dict.fromkeys(r["label"] for r in data if "step" in r):
            for climb in (False, True):
                rows = [
                    r for r in data if "step" in r and r["label"] == label and r["climb"] == climb
                ]
                if not rows:
                    continue
                x = [r["calls"] for r in rows]
                y = [r["fmax"] for r in rows]
                ax.plot(x, y, ls="-" if climb else ":", lw=2.2, color=color)
                if climb and len(x) > 1:
                    ax.scatter(x[0], y[0], s=24, color=color, zorder=3)
        ax.scatter(x[-1], y[-1], s=40, color=color, ec="white", lw=0.9, zorder=3)
        ax.annotate(
            str(calls),
            (x[-1], y[-1]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=10,
            color=color,
            fontweight="bold",
        )
    ax.axhline(0.05, color=RED, ls="--", lw=1.1)
    ax.set_yscale("log")
    ax.set_ylim(0.03, 5)
    ax.set_xlim(0, 207)
    ax.set_yticks([0.05, 0.2, 1.0, 4.0], ["0.05", "0.2", "1", "4"])
    ax.minorticks_off()
    ax.set_title(title, loc="left", color=DARK, pad=8, fontsize=12, fontweight="bold")
    ax.set_ylabel("Max force (eV/Å)", fontsize=10)
    ax.set_xlabel("Cumulative model calls", fontsize=10)
    ax.grid(axis="y", color="#e4eaef", lw=0.65)


def main():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#cad2d8",
            "axes.labelcolor": DARK,
            "ytick.color": DARK,
            "xtick.color": DARK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "ytick.major.pad": 6,
        }
    )
    with (DIR / "comparison.csv").open() as f:
        rows = {r["case"]: r for r in csv.DictReader(f)}
    names = {
        "auto": "Guided O₂ + H",
        "mix_cold": "Clean O₂ + H",
        "mix_lat": "O₂ + H with H",
        "heldout": "O₂ + H with O₂ and H",
        "dense_motion": "OOH motion, 0–4",
        "oo_pair": "O + O coupling",
        "oxygen_hop": "O₂ hop",
        "oxygen_hop_h": "O₂ hop with H",
        "h_hop": "H hop with H",
        "ooh_other": "Far-side O₂ + H",
    }
    fig = plt.figure(figsize=(13, 7.4))
    gs = fig.add_gridspec(
        2,
        2,
        left=0.165,
        right=0.968,
        bottom=0.16,
        top=0.8,
        wspace=0.29,
        hspace=0.57,
        width_ratios=[1.25, 1],
    )
    ax = fig.add_subplot(gs[:, 0])
    for i, name in enumerate(names):
        for k, color, y, passed in [
            ("prior_calls", GRAY, i - 0.14, "prior_force"),
            ("calls", BLUE, i + 0.14, "force"),
        ]:
            r = rows[name]
            n = int(r[k])
            ax.barh(y, n, color=color, height=0.205)
            failed = r[passed] == "False"
            ax.text(
                n + 4,
                y,
                str(n) + (" ×" if failed else ""),
                va="center",
                color=RED if failed else DARK,
                fontsize=9,
            )
    ax.set_yticks(np.arange(len(names)), names.values())
    ax.set_xlim(0, 318)
    ax.set_ylim(9.55, -0.55)
    ax.grid(axis="x", color="#e4eaef")
    ax.set_axisbelow(True)
    ax.set_xlabel("Total model calls per case", labelpad=10)
    ax.set_title(
        "Cost including retries and failed attempts",
        loc="left",
        pad=11,
        color=DARK,
        fontsize=12,
        fontweight="bold",
    )
    curve(fig.add_subplot(gs[0, 1]), "dense_motion", "OOH motion after pinning image 4")
    curve(fig.add_subplot(gs[1, 1]), "oo_pair", "O + O with two successive splits")
    fig.text(
        0.027, 0.931, "Force convergence on Pd(111)", fontsize=21, fontweight="bold", color=DARK
    )
    fig.text(
        0.027,
        0.884,
        "10 matched paths    /    UMA-S-1p2, OC20    /    0.05 eV/Å target    /    280-call cap per path",
        fontsize=11,
        color=DARK,
    )
    fig.legend(
        handles=[
            Line2D([], [], lw=5, color=c, label=t) for c, t in [(GRAY, "Prior"), (BLUE, "Fast")]
        ],
        loc="upper right",
        bbox_to_anchor=(0.978, 0.965),
        ncol=2,
        frameon=False,
        fontsize=12,
    )
    fig.text(
        0.028,
        0.061,
        "×   Force target missed.   Dotted lines show ordinary NEB, solid lines show CI-NEB. Gaps include independent minimum relaxations.",
        color=DARK,
        fontsize=10,
    )
    fig.text(
        0.028,
        0.031,
        "Labels include final midpoint probes. The H hop meets the force target but lacks a positive peak.",
        color=DARK,
        fontsize=10,
    )
    fig.savefig(DIR / "speed.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
