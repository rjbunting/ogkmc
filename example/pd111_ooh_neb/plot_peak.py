"""Compare matched Pd(111) searches using the audited local results."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from compare_peak import log

ROOT = Path(__file__).resolve().parent / "peak_results"


def draw(root):
    with (root / "comparison.csv").open() as f:
        runs = {row["job"]: row for row in csv.DictReader(f)}
    blue, orange, green, red, grey = "#1F589A", "#B85A02", "#06715C", "#A42A52", "#586477"
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.titlepad": 14,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.2))
    fig.subplots_adjust(left=0.123, right=0.98, bottom=0.105, top=0.924, hspace=0.51, wspace=0.35)
    a, b, c, d = axes.flat
    for ax in (a, c, d):
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.19)
    a.set_title("A   Only images 0–4 are retained", loc="left")
    rows = log(root / "dense_motion")
    e = np.array(rows[0]["energies"])
    rel = e - e[0]
    valley = next(r for r in rows if r.get("accepted"))
    a.axvspan(0, 4, color=green, alpha=0.06)
    a.plot(range(4, 9), rel[4:], marker="o", ls="--", color=grey, lw=1.5, label="Skipped")
    a.plot(range(5), rel[:5], marker="o", color=blue, lw=2, label="Selected")
    y = valley["energy"] - e[0]
    a.plot([4, 4], [rel[4], y], color=green, ls=":")
    a.scatter(4, y, s=55, color=green, zorder=4, marker="D", label="Fixed minimum")
    a.annotate("Peak", xy=(2, rel[2]), xytext=(2, 0.274), ha="center", weight="bold", color=blue)
    a.set(
        xticks=range(9),
        xlabel="Image on the initial OOH band",
        ylabel="Relative energy (eV)",
        ylim=(-0.055, 0.312),
    )
    a.legend(frameon=False, fontsize=9, loc="upper right")
    b.set_title("B   Cost of split paths", loc="left")
    pairs = [
        ("heldout", "O₂ + H, crowded"),
        ("auto", "O₂ + H, clean"),
        ("dense_motion", "OOH motion"),
        ("oo_pair", "O + O"),
        ("ooh_other", "O₂ + H, other"),
    ]
    x = np.arange(len(pairs))
    b.set_axisbelow(True)
    b.grid(axis="x", alpha=0.19)
    for disp, key, col, title in [
        (-0.17, "original_calls", "#B9C7D5", "Full search"),
        (0.17, "calls", green, "Peak only"),
    ]:
        bars = b.barh(
            x + disp, [int(runs[k][key]) for k, _ in pairs], height=0.32, color=col, label=title
        )
        b.bar_label(bars, padding=4, fontsize=9)
    b.set(
        yticks=x,
        yticklabels=[title for _, title in pairs],
        xlim=(0, 422),
        xlabel="UMA evaluations, including failures",
    )
    b.invert_yaxis()
    b.legend(frameon=False, ncol=2, fontsize=9, loc="lower right", bbox_to_anchor=(1.0, 1.0))
    c.set_title("C   Switching to climbing-image NEB", loc="left")
    for job, col, name in [
        ("mix_cold", blue, "Original switch"),
        ("late_mix_cold", orange, "Delayed switch"),
        ("focus_mix_cold", green, "Delayed + 2 images"),
    ]:
        steps = [r for r in log(root / job) if "step" in r]
        c.plot(
            [r["calls"] for r in steps], [r["fmax"] for r in steps], color=col, lw=1.65, label=name
        )
        for r in steps:
            if r["climb"] and not r["step"]:
                c.scatter(r["calls"], r["fmax"], s=46, marker="^", zorder=4, color=col)
    c.axhline(0.05, color="#333", ls="--", lw=1)
    c.set(
        yscale="log",
        xlabel="UMA evaluations for clean coupling from IDPP",
        ylabel="Maximum force (eV/Å)",
        ylim=(0.018, 19),
    )
    c.legend(frameon=False, fontsize=9, loc="upper right")
    c.text(0.03, 0.04, "▲   First CI evaluation", fontsize=8.5, transform=c.transAxes)
    d.set_title("D   Convergence on the original 0–4 segment", loc="left")
    for job, col, name in [
        ("dense_motion", grey, "Original switch"),
        ("late_dense_motion", orange, "Delayed"),
        ("focus_dense_motion", blue, "Delayed + 2 images"),
        ("retain_soft_dense_motion", green, "Retained peak, smaller steps"),
    ]:
        steps = [r for r in log(root / job) if "step" in r and r["label"] == "AP"]
        d.plot(
            [r["calls"] for r in steps], [r["fmax"] for r in steps], color=col, lw=1.65, label=name
        )
        r = steps[-1]
        passed = runs[job]["selected_pass"] == "True"
        d.scatter(r["calls"], r["fmax"], marker="o" if passed else "x", color=col, s=38, zorder=4)
    d.axhline(0.05, color="#333", ls="--", lw=1)
    d.set(
        yscale="log",
        xlabel="UMA evaluations including the minimum search",
        ylabel="Maximum force (eV/Å)",
        ylim=(0.017, 17),
    )
    d.legend(frameon=False, fontsize=9, loc="upper right")
    d.text(
        0.03,
        0.04,
        "●   Force pass only, saddle rejected      ×   Unresolved",
        fontsize=8.5,
        transform=d.transAxes,
    )
    fig.savefig(root / "peak.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    draw(ROOT)
