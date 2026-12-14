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


def _convergence_and_ood(convergence, dqn, deployment, out):
    """Two-panel figure: (a) 3.5 kWh greedy convergence; (b) OOD $0.75/kWh price shock."""
    fig, (conv_ax, ood_ax) = plt.subplots(
        1, 2, figsize=(7.1, 2.75), layout="constrained", gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    # Panel (a): 3.5 kWh greedy test spike-day bill vs. tariff across epochs 1..50
    st_conv = convergence["settings"]["small_battery"]
    t_spk = st_conv["cohorts"]["test/spike"]["metrics"]["tariff"]["adjusted_bill_mean"]["mean"]
    r_spk = st_conv["cohorts"]["test/spike"]["metrics"]["reserve_rule"]["adjusted_bill_mean"]["mean"] - t_spk
    dqn_st = dqn["settings"]["small_battery"]
    dqn_on_spk = dqn_st["cohorts"]["test/spike"]["contrasts"]["dqn_reserve_on_vs_tariff"]["adjusted_bill_mean_delta"]["mean"]

    for (policy, label), color in zip(GROUPS, COLORS, strict=True):
        snaps = st_conv["milestones"][policy]
        xs = [s["epoch"] for s in snaps]
        ys = [s["test_spike_adj_mean"]["mean"] - t_spk for s in snaps]
        sds = [s["test_spike_adj_mean"]["sd"] for s in snaps]
        conv_ax.plot(xs, ys, color=color, marker="o", markersize=2.8, linewidth=1.2, label=f"SARSA {label}")
        conv_ax.fill_between(
            xs, [y - s for y, s in zip(ys, sds, strict=True)],
            [y + s for y, s in zip(ys, sds, strict=True)], color=color, alpha=0.10,
        )

    conv_ax.axhline(0.0, color="0.55", linestyle=":", linewidth=0.9)
    conv_ax.axhline(r_spk, color="#CC79A7", linestyle="--", linewidth=1.2, label="Reserve rule (-$0.169)")
    conv_ax.axhline(dqn_on_spk, color="#56B4E9", linestyle="-.", linewidth=1.3, label="DQN 20ep / Oracle (-$0.231)")
    conv_ax.axvline(8, color="0.65", linestyle=":", linewidth=0.9)
    conv_ax.text(8.8, 0.34, "8 ep", fontsize=7, color="0.4")
    conv_ax.set(
        title="(a) 3.5 kWh convergence (spike days)",
        xlabel="SARSA training epoch",
        ylabel="Spike bill vs. tariff ($/day)",
        xlim=(0, 52),
        ylim=(-0.28, 0.45),
    )
    conv_ax.legend(frameon=False, fontsize=6.4, loc="upper right", ncol=1)

    # Panel (b): Unseen $0.75/kWh deployment pool (84 affected days, negative is cheaper)
    labels = ("6 kWh", "3.5 kWh")
    raw_vals, fb_vals, dqn_vals = [], [], []
    for setting in ("main", "small_battery"):
        dep_arm = deployment["settings"][setting]["lambda_positive_reserve_on"]["strong_price"]["contrasts"]
        fb_vs_tar = dep_arm["fallback_vs_tariff"]["adjusted_bill_mean_delta"]["mean"]
        fb_vs_orig = dep_arm["fallback_vs_original"]["adjusted_bill_mean_delta"]["mean"]
        raw_vals.append(fb_vs_tar - fb_vs_orig)
        fb_vals.append(fb_vs_tar)
        dqn_vals.append(
            dqn["settings"][setting]["deployment_price_shock"]["dqn_reserve_on"]["vs_tariff"]["adjusted_bill_mean_delta"]["mean"]
        )

    x_pos = [0.0, 1.0]
    width = 0.24
    b1 = ood_ax.bar([x - width for x in x_pos], raw_vals, width=width, color="#D55E00", label="SARSA (0% disch.)")
    b2 = ood_ax.bar(x_pos, fb_vals, width=width, color="#E69F00", label="SARSA + Fallback (90.3%)")
    b3 = ood_ax.bar([x + width for x in x_pos], dqn_vals, width=width, color="#0072B2", label="DQN, no fallback (100%)")
    ood_ax.axhline(0.0, color="0.4", linestyle="--", linewidth=0.9)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            offset = 0.04 if h >= 0 else -0.05
            ood_ax.text(
                bar.get_x() + bar.get_width() / 2, h + offset, f"{h:+.2f}",
                ha="center", va="bottom" if h >= 0 else "top", fontsize=6.6,
            )
    ood_ax.set(
        title="(b) Unseen $0.75/kWh price shock",
        ylabel="Affected-day bill vs. tariff ($/day)",
        xticks=x_pos,
        xticklabels=labels,
        ylim=(-0.92, 2.20),
    )
    ood_ax.legend(frameon=False, fontsize=6.6, loc="upper right")
    _save(fig, out / "convergence_and_ood.pdf")


def _convergence_appendix(convergence, dqn, out):
    """Appendix figure: Reward, TD Loss, and epsilon-greedy Policy Entropy for SARSA and Double DQN."""
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.15), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.08, wspace=0.06, hspace=0.08)

    sarsa_series = (
        ("small_battery", "lambda_zero_reserve_off", "3.5 kWh: λ=0, off", "#0072B2", "-"),
        ("small_battery", "lambda_positive_reserve_on", "3.5 kWh: λ=0.6, on", "#D55E00", "-"),
        ("main", "lambda_zero_reserve_off", "6 kWh: λ=0, off", "#0072B2", "--"),
        ("main", "lambda_positive_reserve_on", "6 kWh: λ=0.6, on", "#D55E00", "--"),
    )
    sarsa_panels = (
        ("mean_learning_return", "SARSA: Training Return", "Return vs. idle ($/day)"),
        ("mean_squared_td_error", "SARSA: Mean Sq. TD Error", "Mean $\\delta_t^2$ (diagnostic)"),
        ("mean_policy_entropy", "SARSA: Policy Entropy", "Entropy (nats)"),
    )
    for col, (metric_key, title, ylabel) in enumerate(sarsa_panels):
        ax = axes[0, col]
        for setting, policy, label, color, ls in sarsa_series:
            curve = convergence["settings"][setting]["curves"][policy]
            xs = [p["epoch"] for p in curve]
            ys = [p[metric_key]["mean"] for p in curve]
            sds = [p[metric_key]["sd"] for p in curve]
            ax.plot(xs, ys, color=color, linestyle=ls, linewidth=1.15, label=label)
            ax.fill_between(
                xs, [y - s for y, s in zip(ys, sds, strict=True)],
                [y + s for y, s in zip(ys, sds, strict=True)], color=color, alpha=0.10,
            )
        ax.axvline(8, color="0.65", linestyle=":", linewidth=0.9)
        ax.set_title(title, fontsize=9.0)
        ax.set_xlabel("Epoch", fontsize=8.0)
        ax.set_ylabel(ylabel, fontsize=8.0)
        ax.tick_params(labelsize=7.5)
        if col == 0:
            ax.legend(frameon=False, fontsize=6.4, loc="lower right")

    dqn_series = (
        ("small_battery", "dqn_reserve_off", "3.5 kWh: DQN off", "#0072B2", "-"),
        ("small_battery", "dqn_reserve_on", "3.5 kWh: DQN on", "#009E73", "-"),
        ("main", "dqn_reserve_off", "6 kWh: DQN off", "#0072B2", "--"),
        ("main", "dqn_reserve_on", "6 kWh: DQN on", "#009E73", "--"),
    )
    dqn_panels = (
        ("mean_learning_return", "Double DQN: Training Return", "Return vs. idle ($/day)"),
        ("mean_huber_loss", "Double DQN: Huber Loss", "Mean Huber loss"),
        ("mean_policy_entropy", "Double DQN: Policy Entropy", "Entropy (nats)"),
    )
    for col, (metric_key, title, ylabel) in enumerate(dqn_panels):
        ax = axes[1, col]
        for setting, arm, label, color, ls in dqn_series:
            curve = dqn["settings"][setting]["curves"][arm]
            xs = [p["epoch"] for p in curve]
            ys = [p[metric_key]["mean"] for p in curve]
            sds = [p[metric_key]["sd"] for p in curve]
            ax.plot(xs, ys, color=color, linestyle=ls, marker=".", markersize=2.5, linewidth=1.15, label=label)
            ax.fill_between(
                xs, [y - s for y, s in zip(ys, sds, strict=True)],
                [y + s for y, s in zip(ys, sds, strict=True)], color=color, alpha=0.12,
            )
        ax.set_title(title, fontsize=9.0)
        ax.set_xlabel("Epoch", fontsize=8.0)
        ax.set_ylabel(ylabel, fontsize=8.0)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.tick_params(labelsize=7.5)
        if col == 0:
            ax.legend(frameon=False, fontsize=6.4, loc="lower right")
    _save(fig, out / "convergence_appendix.pdf")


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
    conv_path = args.results / "sarsa_convergence.json"
    dqn_path = args.results / "dqn_results.json"
    dep_path = args.results / "deployment_comparison.json"
    if conv_path.is_file() and dqn_path.is_file() and dep_path.is_file():
        conv = json.loads(conv_path.read_text(encoding="utf-8"))
        dqn = json.loads(dqn_path.read_text(encoding="utf-8"))
        dep = json.loads(dep_path.read_text(encoding="utf-8"))
        _convergence_and_ood(conv, dqn, dep, out)
        _convergence_appendix(conv, dqn, out)


if __name__ == "__main__":
    main()
