"""Audit tabular policy actions at held-out prices outside its training bins."""

import argparse
import json
from bisect import bisect_right
from pathlib import Path

from .controllers import rollout
from .evaluate import SEEDS, SETTINGS, _write_json
from .sarsa import PRICE_BINS, Sarsa, encode
from .scenarios import SPIKE_HOURS, Event, Variant, generate_split
from .train import restore_policies


def audit(root: Path) -> dict:
    training_bins = {
        bisect_right(PRICE_BINS, hour.price_per_kwh)
        for day in generate_split("train") for hour in day.hours
    }
    days = [
        day for day in generate_split("stress")
        if day.variant is Variant.STRONG_SPIKE and day.event in (Event.PRICE, Event.JOINT)
    ]
    report = {"training_price_bins": sorted(training_bins), "price_bin_edges": PRICE_BINS,
              "n_price_bearing_strong_spike_days": len(days), "settings": {}}
    for setting in SETTINGS:
        counts = {"decisions": 0, "outside_training_price_bins": 0, "idle": 0,
                  "outside_training_price_bins_and_idle": 0}
        for seed in SEEDS:
            checkpoint = json.loads((root / "checkpoints" / f"{setting}-seed{seed}.json").read_text(encoding="utf-8"))
            battery, policies = restore_policies(checkpoint["artifact"])
            for policy in policies.values():
                if not isinstance(policy, Sarsa):
                    continue
                for day in days:
                    _, history = rollout(day.hours, policy, battery)
                    for hour in SPIKE_HOURS:
                        record = history[hour]
                        outside = encode(record.observation)[2] not in training_bins
                        idle = record.action_kwh == 0
                        counts["decisions"] += 1
                        counts["outside_training_price_bins"] += outside
                        counts["idle"] += idle
                        counts["outside_training_price_bins_and_idle"] += outside and idle
        report["settings"][setting] = counts
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    _write_json(args.results / "support_audit.json", audit(args.results))


if __name__ == "__main__":
    main()
