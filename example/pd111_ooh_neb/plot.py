"""Plot the benchmark using only archived single-point data and traces."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from audit import distances, energy, load_path


def trace(folder):
    return [json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()]


def arc(images):
    steps = [np.linalg.norm(distances(a, b)) for a, b in zip(images, images[1:])]
    s = np.r_[0, np.cumsum(steps)]
    return s / s[-1]


def plot(root):
    blue, orange, green, red, grey = "#1F589A", "#B85A02", "#06715C", "#A42A52", "#586477"
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "axes.titlepad": 13,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.45))
    fig.subplots_adjust(left=0.063, right=0.985, bottom=0.19, top=0.83, wspace=0.33)
    for ax in axes:
        ax.grid(axis="y", alpha=0.17)
        ax.set_axisbelow(True)
    a, b, c = axes
    a.set_title("A   Convergence with a neighboring H", loc="left")
    for job, name, color in [
        ("baseline", "Example FIRE, k=5", grey),
        ("fire2", "Faster FIRE, k=2", orange),
        ("lb5", "L-BFGS, k=5", red),
        ("lb2", "L-BFGS, k=2", blue),
        ("mix_lat", "Anderson, k=3", green),
    ]:
        rows = [r for r in trace(root / job) if "step" in r]
        x = [r["calls"] for r in rows]
        y = [r["fmax"] for r in rows]
        a.plot(x, y, color=color, lw=1.75, label=name)
        a.scatter(x[-1], y[-1], marker="o" if y[-1] <= 0.05 else "x", color=color, s=24)
    a.axhline(0.05, color="#222222", ls="--", lw=1)
    a.text(5, 0.036, "0.05 target", fontsize=8)
    a.set(yscale="log", xlabel="UMA evaluations", ylabel="Maximum force (eV/Å)", ylim=(0.022, 60))
    a.legend(frameon=False, loc="upper right", fontsize=8, handlelength=1.6)
    b.set_title("B   Resolving the OOH rearrangement", loc="left")
    rows = trace(root / "dense_motion")
    e = np.asarray(rows[0]["energies"])
    b.plot(np.arange(len(e)), e - e[0], color=orange, marker="o", lw=1.6, label="Midpoints added")
    b.plot(
        np.arange(len(e))[::2],
        e[::2] - e[0],
        color=blue,
        marker="o",
        ls="--",
        lw=1.5,
        label="Coarse band",
    )
    for j, r in enumerate(r for r in rows if r.get("accepted") and r["label"] == "A"):
        v = r["valley"]
        y = r["energy"] - e[0]
        b.plot([v, v], [e[v] - e[0], y], color=green, ls=":", lw=1.4)
        b.scatter(
            v, y, s=54, color=green, zorder=4, marker="D", label="Relaxed minima" if not j else None
        )
    b.set(
        xlabel="Image index on refined band",
        ylabel="Energy from local OOH minimum (eV)",
        ylim=(-0.07, 0.30),
    )
    b.legend(frameon=False, loc="upper right", fontsize=8)
    c.set_title("C   O₂* + H* → OOH* on Pd(111)", loc="left")
    for job, label, name, color, marker in [
        ("heldout", "AL", "O₂ + H neighbors", red, "s"),
        ("mix_cold", "A", "No neighbors", blue, "o"),
        ("mix_lat", "A", "H neighbor", green, "^"),
    ]:
        images = load_path(root / job, label)
        e = energy(images)
        s = arc(images)
        peak = np.argmax(e)
        c.plot(
            s,
            e - e[0],
            color=color,
            lw=1.6,
            marker=marker,
            ms=5,
            label=f"{name}  {e[peak] - e[0]:.3f} eV",
        )
    c.axhline(0, color=grey, lw=0.7)
    c.set(
        xlabel="Fraction of segment arc length",
        ylabel="Energy from local reactants (eV)",
        ylim=(-0.55, 1.24),
    )
    c.legend(frameon=False, loc="upper left", fontsize=8)
    fig.savefig(root / "convergence.png", dpi=175)
    plt.close(fig)
    if (root / "clean.extxyz").exists():
        plot_chain(root)


def plot_chain(root):
    images = load_path(root, "clean")
    e = energy(images)
    e -= e[0]
    s = arc(images)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 3.55))
    fig.subplots_adjust(left=0.073, right=0.98, bottom=0.17, top=0.83, wspace=0.26)
    for ax, title in [(a, "A   Complete Pd(111) path"), (b, "B   Adsorbed OOH motion")]:
        ax.set_title(title, loc="left")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        ax.set_xlabel("Fraction of full path length")
        for j, c in enumerate(["#1F589A", "#B85A02", "#06715C", "#A42A52"]):
            if ax == b and j == 0:
                continue
            i = 4 * j
            block = slice(i, i + 5)
            ax.plot(s[block], e[block], color=c, lw=1.8, marker="o", ms=4)
            k = i + np.argmax(e[block])
            if (ax == a and j == 0) or ax == b:
                label = f"+{e[k] - e[i]:.3f} eV"
                ax.annotate(
                    label,
                    (s[k], e[k]),
                    xytext=(0, 10),
                    textcoords="offset points",
                    ha="center",
                    color=c,
                    fontsize=9,
                )
        anchors = [0, 4, 8, 12, 16] if ax == a else [4, 8, 12, 16]
        ax.scatter(s[anchors], e[anchors], marker="D", color="#222831", s=30, zorder=3)
    a.set(ylabel="Energy from O₂* + H* (eV)", ylim=(-0.18, 0.82))
    b.set(ylim=(-0.14, 0.21))
    a.legend([a.collections[-1]], ["Relaxed minima"], loc="upper right", frameon=False)
    fig.savefig(root / "clean.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    plot(parser.parse_args().root)
