"""Render the two stalled climbs and their final midpoint profiles."""

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from audit import HERE, distances, energy, load_path, summarize

ROOT = HERE / "rescue_results"
INK = "#193449"
TEAL = "#007a75"
COPPER = "#ae4a24"
GRAY = "#677988"


def panels(ax, profile, job, title):
    folder = ROOT / job
    result, [leaf] = summarize(folder)
    label = leaf["segment"]
    events = [
        json.loads(line)
        for line in (folder / "trace.jsonl").read_text().splitlines()
        if json.loads(line).get("label") == label
    ]
    restart = next(i for i, r in enumerate(events) if "peak_restart" in r)
    cost = events[restart]["calls"]
    for group, color in ((events[:restart], GRAY), (events[restart:], TEAL)):
        rows = [r for r in group if r.get("phase") == "climb"]
        ax.plot(
            [r["calls"] for r in rows], [r["fmax"] for r in rows], ".-", lw=1.8, ms=4, color=color
        )
    local = [r for r in events if "local_step" in r]
    if local:
        ax.plot(
            [r["calls"] for r in local],
            [max(r["reflected"], r["physical"]) for r in local],
            lw=1.4,
            ls="--",
            color=COPPER,
        )
    ax.axvline(cost, ls=":", color=GRAY, lw=1.2)
    ax.axhline(0.05, ls="--", color=INK, lw=1)
    ax.set_yscale("log")
    ax.set_ylim(0.025, 3)
    ax.set_xlim(0, result["evaluations"] + 5)
    ax.set_yticks([0.05, 0.1, 0.5, 1, 2], ["0.05", "0.1", "0.5", "1", "2"])
    ax.minorticks_off()
    ax.set_xlabel("Cumulative model evaluations")
    ax.set_title(
        title + f"   /   {result['evaluations']} calls",
        fontsize=12,
        loc="left",
        pad=10,
        weight="bold",
    )
    path = load_path(folder, label)
    e = energy(path)
    probe = np.array(next(r["probe_energies"] for r in events if "probe_energies" in r))
    s = np.r_[0.0, np.cumsum([np.linalg.norm(distances(a, b)) for a, b in zip(path, path[1:])])]
    arc = np.interp(np.arange(len(probe)) / 2, np.arange(len(s)), s / s[-1])
    profile.plot(arc, probe - e[0], lw=1.6, color=TEAL)
    profile.scatter(arc[::2], e - e[0], s=42, color=TEAL, zorder=4)
    profile.scatter(
        arc[1::2], probe[1::2] - e[0], s=38, facecolor="white", edgecolor=TEAL, lw=1.6, zorder=4
    )
    profile.set_xlabel("Fraction of selected path length")
    profile.set_title(
        f"Peak separation  {leaf['pair_peak']:.3f} Å   /   {leaf['checks']}",
        color=INK if leaf["checks"] == "pass" else COPPER,
        fontsize=11,
        loc="left",
        pad=8,
    )
    profile.margins(y=0.15)
    profile.axhline(0, color=GRAY, lw=0.8, alpha=0.6)


def main():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.edgecolor": GRAY,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.9))
    fig.subplots_adjust(left=0.09, right=0.98, wspace=0.22, hspace=0.58, bottom=0.15, top=0.82)
    fig.text(0.09, 0.94, "Recovering two stalled climbs on Pd(111)", size=17, weight="bold")
    handles = [
        Line2D([], [], color=c, lw=2, ls=ls, label=name)
        for name, c, ls in (
            ("Initial CI band", GRAY, "-"),
            ("Peak alone", COPPER, "--"),
            ("Rechecked CI band", TEAL, "-"),
            ("Force target", INK, "--"),
        )
    ]
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.08, 0.924), frameon=False, ncol=4
    )
    panels(axes[0, 0], axes[1, 0], "ooh_other", "Far-side OO–H")
    panels(axes[0, 1], axes[1, 1], "pair20", "O + O")
    axes[0, 0].set_ylabel("Maximum force (eV/Å)")
    axes[1, 0].set_ylabel("Relative energy (eV)")
    for a in axes.flat:
        a.set_axisbelow(True)
        a.grid(axis="y", color="#dae0e5", lw=0.7)
    fig.text(
        0.09,
        0.036,
        "Filled points are band images. Open points are midpoint checks. Gaps in the force traces include ordinary NEB and probes.",
        size=9,
        color=GRAY,
    )
    fig.savefig(ROOT / "recovery.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
