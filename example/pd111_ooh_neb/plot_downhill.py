"""Show how the paired releases affect total work and the local OO–H barrier."""

from pathlib import Path
import csv
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
NAVY, TEAL = "#163652", "#007a6b"


def main():
    out = HERE / "reuse_results"
    with (out / "comparison.csv").open() as f:
        data = next(r for r in csv.DictReader(f) if r["case"] == "ooh_other")
    if data["checks"] != "pass" or data["prior_checks"] != "pass":
        raise ValueError("Both runs must pass the final checks")
    plt.rcParams.update(
        {
            "text.color": NAVY,
            "axes.labelcolor": NAVY,
            "xtick.color": NAVY,
            "ytick.color": NAVY,
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.1), gridspec_kw={"width_ratios": [1, 1.12]})
    fig.subplots_adjust(left=0.068, right=0.976, bottom=0.24, top=0.73, wspace=0.27)
    fig.text(
        0.038,
        0.89,
        "OO–H on Pd(111)    /    Downhill checks on the selected segment",
        weight="bold",
        size=16,
    )
    a.set_title("Evaluations per pair of relaxations", loc="left", weight="bold", size=11, pad=11)
    b.set_title("CI band and midpoint energies", loc="left", weight="bold", size=11, pad=11)
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe8ee")
        ax.tick_params(length=0, pad=5)
    categories = ["Discovery", "First check", "Second check"]
    for prefix, preset, color, offset, marker in [
        ("prior_", "adaptive", NAVY, -0.185, "o"),
        ("", "reuse", TEAL, 0.185, "s"),
    ]:
        values = [int(v) for v in data[prefix + "pairs"].split()]
        n = len(values)
        total = int(data[prefix + "downhill"])
        if n > len(categories) or sum(values) != total:
            raise ValueError("Check release count")
        bars = a.bar(
            [i + offset for i in range(n)],
            values,
            color=color,
            width=0.335,
            label=f"{preset.capitalize()}   {total}",
        )
        a.bar_label(bars, padding=3, weight="bold", color=color)
        if n == 2:
            a.text(2 + offset, 1.5, "0", ha="center", size=10, color=color, weight="bold")
        log = HERE / (("early" if prefix else "reuse") + "_results") / "ooh_other/trace.jsonl"
        records = [json.loads(line) for line in log.read_text().splitlines()]
        mesh = next(r["probe_energies"] for r in reversed(records) if "probe_energies" in r)
        x = [i / 2 for i in range(len(mesh))]
        y = [v - mesh[0] for v in mesh]
        b.plot(
            x,
            y,
            color=color,
            ls="--" if prefix else "-",
            lw=1.6,
            marker=marker,
            markevery=2,
            ms=7,
            mfc="white" if prefix else color,
            label=f"{preset.capitalize()}   {max(y):.4f} eV",
        )
        b.scatter(x[1::2], y[1::2], s=14, c=color)
    a.set(xticks=range(3), xticklabels=categories, ylim=(0, 56), yticks=range(0, 51, 10))
    b.set(
        xticks=range(5),
        xticklabels=["0", "1", "2", "3", "4"],
        ylim=(-0.625, 0.625),
        yticks=[-0.5, -0.25, 0, 0.25, 0.5],
        ylabel="Energy from local reactant (eV)",
    )
    b.axhline(0, lw=0.65, color="#abbac6", zorder=0)
    for ax in (a, b):
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            ncol=2,
            frameon=False,
            handlelength=1.65,
            fontsize=9.6,
        )
    fig.savefig(out / "downhill.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
