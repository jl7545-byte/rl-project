"""Generate camera-ready PDF figures from the saved evaluation outputs."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch, Rectangle


GROUPS = (
    ("lambda_zero_reserve_off", r"$\lambda=0$, off"),
    ("lambda_zero_reserve_on", r"$\lambda=0$, on"),
    ("lambda_positive_reserve_off", r"$\lambda=.6$, off"),
    ("lambda_positive_reserve_on", r"$\lambda=.6$, on"),
)
SETTINGS = (("main", "6 kWh battery"), ("small_battery", "3.5 kWh battery"))
COLORS = ("#202020", "#0072B2", "#D55E00", "#009E73")


def _save(fig, path, *, tight=True):
    fig.savefig(path, bbox_inches="tight" if tight else None, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def _cost_comparison(summary, bootstrap, out):
    policies = (("reserve_rule", "Reserve rule (day CI)"), *GROUPS)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), sharex=True, sharey=True, layout="constrained")
    for ax, (setting, title) in zip(axes, SETTINGS, strict=True):
        cohorts = summary["settings"][setting]["cohorts"]
        for i, (policy, _) in enumerate(policies):
            key = f"{policy}_vs_tariff"
            for subset, metric, shift, color, marker, label in (
                ("normal", "adjusted_bill_mean_delta", -0.13, COLORS[1], "o", "Normal mean"),
                ("spike", "adjusted_bill_p90_delta", 0.13, COLORS[2], "s", "Spike P90"),
            ):
                if policy == "reserve_rule":
                    stat = bootstrap["settings"][setting][subset]["mean_delta" if subset == "normal" else "p90_delta"]
                    center = stat["estimate"]
                    lo, hi = stat["ci95"]
                    ax.hlines(i + shift, lo, hi, color=color, linewidth=1)
                    ax.plot([lo, hi], [i + shift] * 2, linestyle="none", marker="|", color=color, markersize=4)
                    ax.plot(center, i + shift, color=color, marker=marker, label=label)
                    continue
                stats = cohorts[f"test/{subset}"]["contrasts"][key][metric]
                ax.errorbar(stats["mean"], i + shift, xerr=stats["sd"], color=color, marker=marker,
                            linestyle="none", capsize=2, label=label if i == 0 else None)
        ax.axvline(0, color="0.5", linestyle="--", linewidth=1)
        ax.set(title=title, xlabel="Adjusted bill vs. tariff ($/day)", yticks=range(len(policies)),
               yticklabels=[label for _, label in policies])
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, loc="best")
    _save(fig, out / "cost_tradeoff.pdf")


def _learning_curves(summary, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), sharey=True, layout="constrained")
    for ax, (setting, title) in zip(axes, SETTINGS, strict=True):
        for (policy, label), color in zip(GROUPS, COLORS, strict=True):
            groups = summary["settings"][setting]["training"]
            values = [[p["mean_operating_cost"] for p in agent["groups"][policy]["curve"]] for agent in groups]
            epochs = range(1, len(values[0]) + 1)
            center = [mean(epoch) for epoch in zip(*values, strict=True)]
            bands = [stdev(epoch) for epoch in zip(*values, strict=True)]
            ax.plot(epochs, center, color=color, label=label)
            ax.fill_between(epochs, [c - s for c, s in zip(center, bands, strict=True)],
                            [c + s for c, s in zip(center, bands, strict=True)], color=color, alpha=0.12)
        ax.set(title=title, xlabel="Training epoch", xticks=list(epochs))
    axes[0].set_ylabel("Exploratory operating cost ($/day)")
    axes[1].legend(frameon=False, fontsize=8)
    _save(fig, out / "learning_curves.pdf")


def _example_trace(traces, out):
    trace = traces["small_battery"]
    fig, (price_ax, soc_ax) = plt.subplots(2, 1, figsize=(4.8, 3.4), sharex=True, layout="constrained")
    window = slice(14, 21)
    for name, label, color in zip(
        ("tariff", "reserve_rule", "lambda_positive_reserve_on", "perfect_foresight"),
        ("Tariff", "Reserve rule", r"SARSA $\lambda=.6$, reserve on", "Oracle"), COLORS, strict=True,
    ):
        hours = trace["policies"][name][window]
        t = [p["hour"] for p in hours]
        soc_ax.plot(t, [p["soc_after_kwh"] for p in hours], marker=".", color=color, label=label)
    price_ax.step(t, [p["price_per_kwh"] for p in hours], where="post", color=COLORS[0])
    for ax in (price_ax, soc_ax):
        ax.axvspan(16, 18, color="0.85", zorder=-1)
    price_ax.set(title=f"First alerted joint spike: {trace['day_id']}", ylabel="Tariff ($/kWh)")
    soc_ax.set(xlabel="Decision hour; shaded = alert window", ylabel="Post-action SoC (kWh)", xticks=t)
    soc_ax.legend(frameon=False, fontsize=8, loc="best")
    _save(fig, out / "example_trace.pdf")


def _reserve_grid(grid, out):
    styles = {
        "worthwhile": ("#b9dfd4", None, ">1¢ benefit"),
        "harmful": ("#f7c4a8", None, ">1¢ cost"),
        "negligible": ("#eeeeee", None, "Within ±1¢"),
        "inconclusive": ("#fff3d4", "///", "Inconclusive"),
    }
    arms = grid["capacities"]
    levels = grid["manifest"]["alert_levels"]
    # Fixed geometry keeps the grid aligned without renderer-dependent autosizing.
    fig = plt.figure(figsize=(3.5, 2.85))
    ax = fig.add_axes((0.20, 0.36, 0.77, 0.54))
    gap_ax = fig.add_axes((0.20, 0.22, 0.77, 0.11))
    ax.set(title="All-day operating savings (¢/day)",
           ylabel="Spike risk gap (pp)", ylim=(len(levels) - 0.5, -0.5),
           yticks=range(len(levels)), yticklabels=[
               f"{100 * level['spike_risk_gap']:.0f}" + ("*" if level["p_alert_high"] == 0.8 else "")
               for level in reversed(levels)
           ], xticks=[])
    ax.title.set_fontsize(9)
    ax.yaxis.label.set_fontsize(8)
    gap_ax.set(ylim=(-0.5, 0.5), yticks=[0], yticklabels=["Oracle gap"],
               xticks=range(len(arms)), xticklabels=[f"{arm['capacity_kwh']:g}" for arm in arms],
               xlabel="Battery capacity (kWh)")
    gap_ax.xaxis.label.set_fontsize(8)

    def box(axis, x, y, value, color, hatch=None, signed=False):
        axis.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=color,
                                 edgecolor="#929292" if hatch else "white", linewidth=0.6, hatch=hatch))
        if hatch:
            axis.add_patch(Rectangle((x - 0.32, y - 0.24), 0.64, 0.48, facecolor=color, edgecolor="none"))
        cents = round(100 * value, 1) or 0.0
        axis.text(x, y, f"{cents:+.1f}" if signed and cents else f"{cents:.1f}", ha="center",
                  va="center", fontsize=7.5)

    for x, arm in enumerate(arms):
        for y, cell in enumerate(reversed(arm["cells"])):
            color, hatch, _ = styles[cell["classification"]]
            box(ax, x, y, cell["operating_savings"]["estimate"], color, hatch, signed=True)
        box(gap_ax, x, 0, arm["tariff_minus_oracle"]["estimate"], "#e2eaf4")
    for axis in (ax, gap_ax):
        axis.set_xlim(-0.5, len(arms) - 0.5)
        axis.tick_params(length=0, pad=2, labelsize=7.5)
        for spine in axis.spines.values():
            spine.set_visible(False)
    fig.legend(
        handles=[Patch(facecolor=color, hatch=hatch, edgecolor="#929292", label=label)
                 for color, hatch, label in styles.values()],
        loc="lower center", bbox_to_anchor=(0.5, 0.025), ncol=4, frameon=False,
        handlelength=1, columnspacing=0.65, fontsize=6.7,
    )
    _save(fig, out / "reserve_value.pdf", tight=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--reserve-only", action="store_true", help="Plot only the reserve-value grid.")
    args = parser.parse_args()
    out = args.results / "figures"
    out.mkdir(exist_ok=True)
    grid = args.results / "reserve_value.json"
    if args.reserve_only or grid.is_file():
        _reserve_grid(json.loads(grid.read_text(encoding="utf-8")), out)
    if args.reserve_only:
        return
    summary = json.loads((args.results / "summary.json").read_text(encoding="utf-8"))
    traces = json.loads((args.results / "traces.json").read_text(encoding="utf-8"))
    bootstrap = json.loads((args.results / "day_bootstrap.json").read_text(encoding="utf-8"))
    _cost_comparison(summary, bootstrap, out)
    _learning_curves(summary, out)
    _example_trace(traces, out)


if __name__ == "__main__":
    main()
