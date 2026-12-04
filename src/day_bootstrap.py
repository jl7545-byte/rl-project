"""Paired test-day uncertainty for the deterministic reserve rule."""

import argparse
import csv
import gzip
from pathlib import Path
from random import Random
from statistics import mean

from .evaluate import SEEDS, SETTINGS, _write_json, quantile


RESAMPLES = 10_000
SEED = 6811


def paired_bootstrap(pairs, *, resamples=RESAMPLES, seed=SEED):
    """Each pair is (tariff, reserve) for the same day. Negative deltas are cheaper."""
    n = len(pairs)
    if not n or resamples < 1:
        raise ValueError("Bootstrap requires observations and positive resamples.")
    tariff, reserve = zip(*pairs, strict=True)
    deltas = [r - t for t, r in pairs]
    estimates = {
        "mean_delta": mean(deltas), "p90_delta": quantile(list(reserve), 0.9) - quantile(list(tariff), 0.9),
        "savings_percent": 100 * -mean(deltas) / mean(tariff),
    }
    rng = Random(seed)
    draws = {name: [] for name in estimates}
    for _ in range(resamples):
        indexes = rng.choices(range(n), k=n)
        t = [tariff[i] for i in indexes]
        r = [reserve[i] for i in indexes]
        delta = sum(deltas[i] for i in indexes) / n
        draws["mean_delta"].append(delta)
        draws["p90_delta"].append(quantile(r, 0.9) - quantile(t, 0.9))
        draws["savings_percent"].append(100 * -delta / (sum(t) / n))
    return {
        "days": n, "tariff_mean": mean(tariff), "reserve_mean": mean(reserve),
        **{name: {"estimate": value, "ci95": [quantile(draws[name], p) for p in (0.025, 0.975)]}
           for name, value in estimates.items()},
    }


def analyze(path: Path) -> dict:
    by_setting = {setting: {} for setting in SETTINGS}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["split"] != "test" or int(row["seed"]) != SEEDS[0] or row["policy"] not in ("tariff", "reserve_rule"):
                continue
            day = by_setting[row["setting"]].setdefault(row["day_id"], {"event": row["event"]})
            if day["event"] != row["event"] or row["policy"] in day:
                raise ValueError("Inconsistent test-day pairing.")
            day[row["policy"]] = float(row["adjusted_bill"])
    settings = {}
    for setting, rows in by_setting.items():
        if len(rows) != 500:
            raise ValueError(f"{setting}: expected 500 test-day pairs.")
        cohorts = {}
        for row in rows.values():
            event = row["event"]
            keys = ("all", "normal") if event == "normal" else ("all", "spike", event)
            for key in keys:
                cohorts.setdefault(key, []).append((row["tariff"], row["reserve_rule"]))
        settings[setting] = {key: paired_bootstrap(pairs) for key, pairs in cohorts.items()}
    return {"resamples": RESAMPLES, "seed": SEED, "method": "paired percentile bootstrap", "settings": settings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    _write_json(args.results / "day_bootstrap.json", analyze(args.results / "episodes.csv.gz"))


if __name__ == "__main__":
    main()
