"""Plot the timing experiments and an audited cost breakdown."""

import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent


def rows(filename):
    with (HERE / filename).open() as f:
        return list(csv.DictReader(f))


def main():
    timing = rows("early_trials/timing.csv")
    data = next(r for r in rows("early_results/comparison.csv") if r["case"] == "ooh_other")
    starts = list(map(int, data["flank_start_calls"].split()))
    before = int(data["prior_total"])
    base = int(data["prior_search"])
    after = int(data["calls"])
    old_relax = sum(
        int(r["relax"])
        for r in rows("flank_results/routes.csv")
        if r["job"] in ("neighbor_cold", "neighbor_product")
    )
    check = next(r for r in rows("flank_results/verified.csv") if r["job"] == "neighbor_product")
    old_relax += before - int(check["route_total"])
    new_relax = int(data["flank_calls"])
    x = [int(r["start_calls"]) for r in timing]
    y = [1000 * float(r["left_delta_eV"]) for r in timing]
    navy = "#19324a"
    teal = "#00786c"
    orange = "#c56124"
    plt.rcParams.update(
        {
            "text.color": navy,
            "axes.labelcolor": navy,
            "xtick.color": navy,
            "ytick.color": navy,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "font.size": 10,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.6, 3.65), gridspec_kw={"width_ratios": [1, 1.12]})
    fig.subplots_adjust(left=0.096, right=0.965, top=0.76, bottom=0.25, wspace=0.35)
    fig.text(
        0.035, 0.915, "OO–H on Pd(111)   /   When to update the endpoints", size=16, weight="bold"
    )
    a.set_title("Reactant energy after release", loc="left", fontsize=11, weight="bold", pad=9)
    a.axhline(0, color="#a3b2bf", lw=0.9)
    a.set_axisbelow(True)
    a.grid(axis="y", color="#e2e9ed")
    a.scatter(x, y, c=[teal if v < -25 else navy for v in y], s=39, zorder=3)
    a.axvline(starts[0], color=teal, ls=":", lw=1)
    a.annotate(
        f"Selected at {starts[0]}",
        (starts[0], -76),
        xytext=(-8, 0),
        textcoords="offset points",
        ha="right",
        color=teal,
        weight="bold",
    )
    a.set(
        xlabel="Model evaluations before release",
        ylabel="Change from fixed reactant (meV)",
        ylim=(-172, 36),
        xlim=(0, 180),
        xticks=[9, 48, 86, 116, 169],
        yticks=[-150, -100, -50, 0],
    )
    b.set_title("End-to-end cost by operation", loc="left", fontsize=11, weight="bold", pad=9)
    totals = [before, after]
    left = [0, 0]
    for values, color, label in [
        ([base, starts[0]], navy, "Initial search"),
        ([old_relax, new_relax], orange, "All releases"),
        ([before - base - old_relax, after - starts[0] - new_relax], teal, "Rebuilds"),
    ]:
        bars = b.barh([1, 0], values, left=left, height=0.57, color=color, label=label)
        b.bar_label(bars, labels=values, label_type="center", color="white", weight="bold")
        left = [v + n for v, n in zip(left, values)]
    b.set_yticks([1, 0], ["Previous", "Adaptive"])
    b.set(xlim=(0, max(totals) * 1.13), ylim=(-0.55, 1.55))
    for i, v in enumerate(totals):
        b.text(v + 6, 1 - i, str(v), va="center", weight="bold")
    b.tick_params(axis="y", length=0)
    b.xaxis.set_major_locator(MaxNLocator(5))
    b.legend(
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.49, -0.13),
        frameon=False,
        fontsize=9,
        handlelength=1.2,
    )
    fig.text(
        0.036,
        0.032,
        "Each point is a separate trial. Costs include all downhill relaxations and midpoint probes.",
        size=9,
        color="#536b7d",
    )
    fig.savefig(HERE / "early_results/timing.png", dpi=170)


if __name__ == "__main__":
    main()
