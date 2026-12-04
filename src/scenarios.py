"""Reproducible synthetic days and paired stress variants for BatteryEnv."""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from enum import Enum
from math import isfinite
from pathlib import Path
from random import Random

from .env import Alert, HOURS_PER_DAY, HourInput


VERSION = "synthetic-v1"
BASE_LOAD_KWH = (
    0.5, 0.4, 0.4, 0.4, 0.5, 0.6, 0.8, 1.2, 1.1, 0.8, 0.7, 0.7,
    0.9, 0.8, 0.8, 0.9, 1.3, 1.6, 2.0, 1.8, 1.4, 1.1, 0.8, 0.6,
)
BASE_PRICE = (0.12,) * 7 + (0.20,) * 9 + (0.30,) * 5 + (0.20,) * 3
ALERT_HOURS = (16, 17)
SPIKE_HOURS = (18, 19)


class Event(str, Enum):
    NORMAL = "normal"
    PRICE = "price_spike"
    LOAD = "load_spike"
    JOINT = "joint_spike"


class Variant(str, Enum):
    STANDARD = "standard"
    STRONG_SPIKE = "strong_spike"
    NOISY_ALERT = "noisy_alert"


@dataclass(frozen=True)
class SplitSpec:
    name: str
    seed: int
    days: int
    variants: tuple[Variant, ...] = (Variant.STANDARD,)


SPLITS = (
    SplitSpec("train", 101, 1200),
    SplitSpec("validation", 202, 300),
    SplitSpec("test", 303, 500),
    SplitSpec("stress", 404, 200, tuple(Variant)),
)


@dataclass(frozen=True)
class ScenarioConfig:
    high_risk_probability: float = 0.30
    alert_probability_high: float = 0.80
    alert_probability_low: float = 0.20
    event_probability_high: float = 0.70
    event_probability_low: float = 0.10
    noisy_alert_probability_high: float = 0.60
    noisy_alert_probability_low: float = 0.40
    price_spike: float = 0.30
    load_spike_kwh: float = 1.0
    strong_spike_multiplier: float = 1.5

    def __post_init__(self) -> None:
        values = asdict(self)
        if any(not isfinite(v) or not 0 <= v <= 1 for k, v in values.items() if "probability" in k):
            raise ValueError("Probabilities must be in [0, 1].")
        if any(not isfinite(v) or v < 0 for v in (self.price_spike, self.load_spike_kwh)):
            raise ValueError("Spike increments must be finite and nonnegative.")
        if not isfinite(self.strong_spike_multiplier) or self.strong_spike_multiplier < 1:
            raise ValueError("Strong spike multiplier must be finite and at least 1.")


DEFAULT_CONFIG = ScenarioConfig()


@dataclass(frozen=True)
class Scenario:
    """Offline metadata and the separate environment input (`hours`)."""

    day_id: str
    base_day_id: str
    split: str
    split_seed: int
    variant: Variant
    event: Event
    version: str
    hours: tuple[HourInput, ...]


def _stream(split: SplitSpec, index: int, component: str) -> Random:
    key = f"{VERSION}:{split.name}:{split.seed}:{index}:{component}".encode("utf-8")
    return Random(int.from_bytes(hashlib.sha256(key).digest(), "big"))


def _alert(high_risk: bool, draw: float, variant: Variant, config: ScenarioConfig) -> Alert:
    """A pre-event signal: neither the event nor any realized load/price is an input."""
    if variant == Variant.NOISY_ALERT:
        probability = config.noisy_alert_probability_high if high_risk else config.noisy_alert_probability_low
    else:
        probability = config.alert_probability_high if high_risk else config.alert_probability_low
    return Alert.ALERT if draw < probability else Alert.NO_ALERT


def _event(high_risk: bool, occurrence: float, kind: float, config: ScenarioConfig) -> Event:
    probability = config.event_probability_high if high_risk else config.event_probability_low
    if occurrence >= probability:
        return Event.NORMAL
    return (Event.PRICE, Event.LOAD, Event.JOINT)[int(kind * 3)]


def generate_split(name: str, config: ScenarioConfig = DEFAULT_CONFIG) -> tuple[Scenario, ...]:
    """Generate one split by base day; variants reuse all draws from that base day."""
    split = next((candidate for candidate in SPLITS if candidate.name == name), None)
    if split is None:
        raise ValueError(f"Unknown scenario split: {name!r}")
    return generate_scenarios(split, config)


def generate_scenarios(split: SplitSpec, config: ScenarioConfig = DEFAULT_CONFIG) -> tuple[Scenario, ...]:
    """Generate an explicitly specified pool without adding it to the original splits."""
    scenarios = []
    for index in range(split.days):
        baseline = _stream(split, index, "load")
        scale = 0.85 + 0.30 * baseline.random()
        loads = tuple(max(0.10, load * scale - 0.15 + 0.30 * baseline.random()) for load in BASE_LOAD_KWH)
        high_risk = _stream(split, index, "background").random() < config.high_risk_probability
        alert_draw = _stream(split, index, "alert").random()
        alerts = tuple(_alert(high_risk, alert_draw, variant, config) for variant in split.variants)
        event_stream = _stream(split, index, "event")
        event = _event(high_risk, event_stream.random(), event_stream.random(), config)

        base_id = f"{split.name}-{index:04d}"
        for variant, alert in zip(split.variants, alerts):
            multiplier = config.strong_spike_multiplier if variant == Variant.STRONG_SPIKE else 1.0
            price_delta = config.price_spike * multiplier if event in (Event.PRICE, Event.JOINT) else 0.0
            load_delta = config.load_spike_kwh * multiplier if event in (Event.LOAD, Event.JOINT) else 0.0
            hours = tuple(
                HourInput(
                    price_per_kwh=BASE_PRICE[hour] + (price_delta if hour in SPIKE_HOURS else 0.0),
                    load_kwh=loads[hour] + (load_delta if hour in SPIKE_HOURS else 0.0),
                    alert=alert if hour in ALERT_HOURS else Alert.NOT_APPLICABLE,
                )
                for hour in range(HOURS_PER_DAY)
            )
            scenarios.append(Scenario(
                f"{base_id}/{variant.value}", base_id, split.name, split.seed, variant, event, VERSION, hours,
            ))
    return tuple(scenarios)


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def build_manifest() -> dict:
    """Freeze v1 membership, configuration and exact hourly data via per-split hashes."""
    pools = {}
    for split in SPLITS:
        digest = hashlib.sha256()
        for day in generate_split(split.name):
            record = [day.day_id, day.event.value, [
                [hour.price_per_kwh, hour.load_kwh, hour.alert.value] for hour in day.hours
            ]]
            digest.update(_json_bytes(record) + b"\n")
        pools[split.name] = {
            "base_days": split.days,
            "episodes": split.days * len(split.variants),
            "seed": split.seed,
            "variants": [variant.value for variant in split.variants],
            "sha256": digest.hexdigest(),
        }
    return {"version": VERSION, "config": asdict(DEFAULT_CONFIG), "splits": pools}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write-manifest", type=Path, help="Create a new manifest without overwriting one.")
    group.add_argument("--verify-manifest", type=Path, help="Check all generated data against a frozen manifest.")
    args = parser.parse_args()
    manifest = build_manifest()
    if args.write_manifest:
        with args.write_manifest.open("x", encoding="utf-8", newline="\n") as file:
            json.dump(manifest, file, indent=2, sort_keys=True, allow_nan=False)
            file.write("\n")
    elif json.loads(args.verify_manifest.read_text(encoding="utf-8")) != manifest:
        parser.exit(1, f"Scenario data differs from the frozen manifest: {args.verify_manifest}\n")
    else:
        print(f"Verified {VERSION}: {sum(pool['episodes'] for pool in manifest['splits'].values())} episodes.")


if __name__ == "__main__":
    main()
