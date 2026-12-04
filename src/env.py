"""Single-household battery dispatch with one-hour decisions and no export."""

from dataclasses import dataclass
from enum import Enum
from math import fsum, isfinite
from typing import Iterable


HOURS_PER_DAY = 24
_TOL = 1e-9


class Alert(Enum):
    NOT_APPLICABLE = "not_applicable"
    NO_ALERT = "no_alert"
    ALERT = "alert"


@dataclass(frozen=True)
class HourInput:
    """Only information known at the start of this hour."""

    price_per_kwh: float
    load_kwh: float
    alert: Alert = Alert.NOT_APPLICABLE

    def __post_init__(self) -> None:
        for value in (self.price_per_kwh, self.load_kwh):
            if not isfinite(value) or value < 0:
                raise ValueError("Price and load must be finite and nonnegative.")
        if not isinstance(self.alert, Alert):
            raise ValueError("Alert must be an Alert value.")


@dataclass(frozen=True)
class BatteryConfig:
    capacity_kwh: float = 6.0
    initial_soc_kwh: float = 3.0
    max_charge_kw: float = 2.5
    max_discharge_kw: float = 2.5
    charge_efficiency: float = 0.95
    discharge_efficiency: float = 0.95
    action_deltas_kwh: tuple[float, ...] = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
    wear_cost_per_kwh: float = 0.02
    terminal_value_per_kwh: float = 0.20

    def __post_init__(self) -> None:
        nonnegative = (
            self.capacity_kwh, self.initial_soc_kwh, self.max_charge_kw,
            self.max_discharge_kw, self.wear_cost_per_kwh, self.terminal_value_per_kwh,
        )
        if any(not isfinite(value) or value < 0 for value in nonnegative):
            raise ValueError("Capacity, initial charge, power and cost parameters must be finite and nonnegative.")
        if self.initial_soc_kwh > self.capacity_kwh:
            raise ValueError("Initial charge cannot exceed capacity.")
        if not all(0 < value <= 1 for value in (self.charge_efficiency, self.discharge_efficiency)):
            raise ValueError("Efficiencies must be in (0, 1].")
        actions = tuple(self.action_deltas_kwh)
        if any(not isfinite(value) for value in actions) or len(set(actions)) != len(actions) or 0.0 not in actions:
            raise ValueError("Action deltas must be finite, unique, and include idle (0).")
        object.__setattr__(self, "action_deltas_kwh", actions)


@dataclass(frozen=True)
class Observation:
    hour: int
    soc_kwh: float
    inputs: HourInput


@dataclass(frozen=True)
class HourRecord:
    observation: Observation
    action_kwh: float
    next_soc_kwh: float
    charge_from_grid_kwh: float
    discharge_to_load_kwh: float
    grid_import_kwh: float
    bill: float
    throughput_kwh: float
    wear_cost: float
    terminal_adjustment: float

    @property
    def adjusted_bill(self) -> float:
        return self.bill + self.terminal_adjustment

    @property
    def operating_cost(self) -> float:
        return self.adjusted_bill + self.wear_cost


@dataclass(frozen=True)
class StepResult:
    observation: Observation | None
    reward: float
    terminated: bool
    record: HourRecord


@dataclass(frozen=True)
class EpisodeSummary:
    bill: float
    terminal_adjustment: float
    wear_cost: float
    throughput_kwh: float
    peak_grid_import_kw: float
    final_soc_kwh: float

    @property
    def adjusted_bill(self) -> float:
        return self.bill + self.terminal_adjustment

    @property
    def operating_cost(self) -> float:
        return self.adjusted_bill + self.wear_cost


def _flows(action_kwh: float, config: BatteryConfig) -> tuple[float, float]:
    # Actions specify the change in stored energy, not AC-side energy.
    charge = max(0.0, action_kwh) / config.charge_efficiency
    discharge = max(0.0, -action_kwh) * config.discharge_efficiency
    return charge, discharge


def feasible_actions(observation: Observation, config: BatteryConfig) -> tuple[float, ...]:
    """Return feasible stored-energy deltas; idle is always available."""
    feasible = []
    for action in config.action_deltas_kwh:
        soc = observation.soc_kwh + action
        charge, discharge = _flows(action, config)
        # With one-hour intervals the AC power numbers also bound AC energy.
        if (
            -_TOL <= soc <= config.capacity_kwh + _TOL
            and charge <= config.max_charge_kw + _TOL
            and discharge <= config.max_discharge_kw + _TOL
            and discharge <= observation.inputs.load_kwh + _TOL
        ):
            feasible.append(action)
    return tuple(feasible)


def dispatch_hour(observation: Observation, action_kwh: float, config: BatteryConfig) -> HourRecord:
    """Pure transition shared by the environment and future planning baselines."""
    if action_kwh not in feasible_actions(observation, config):
        raise ValueError(f"Infeasible battery action: {action_kwh!r}")

    soc = min(config.capacity_kwh, max(0.0, observation.soc_kwh + action_kwh))
    actual_delta = soc - observation.soc_kwh
    charge, discharge = _flows(actual_delta, config)
    imported = max(0.0, observation.inputs.load_kwh + charge - discharge)
    throughput = abs(actual_delta)
    adjustment = (
        (config.initial_soc_kwh - soc) * config.terminal_value_per_kwh
        if observation.hour == HOURS_PER_DAY - 1 else 0.0
    )
    return HourRecord(
        observation=observation,
        action_kwh=action_kwh,
        next_soc_kwh=soc,
        charge_from_grid_kwh=charge,
        discharge_to_load_kwh=discharge,
        grid_import_kwh=imported,
        bill=imported * observation.inputs.price_per_kwh,
        throughput_kwh=throughput,
        wear_cost=throughput * config.wear_cost_per_kwh,
        terminal_adjustment=adjustment,
    )


class BatteryEnv:
    """A fixed 24-hour episode. Policies receive only the current observation."""

    def __init__(self, config: BatteryConfig | None = None) -> None:
        self._config = config if config is not None else BatteryConfig()
        self._day: tuple[HourInput, ...] = ()
        self._observation: Observation | None = None
        self._history: list[HourRecord] = []

    @property
    def config(self) -> BatteryConfig:
        return self._config

    @property
    def history(self) -> tuple[HourRecord, ...]:
        return tuple(self._history)

    def reset(self, day: Iterable[HourInput]) -> Observation:
        hours = tuple(day)
        if len(hours) != HOURS_PER_DAY or not all(isinstance(hour, HourInput) for hour in hours):
            raise ValueError("An episode requires exactly 24 HourInput records.")
        self._day = hours
        self._history.clear()
        self._observation = Observation(0, self.config.initial_soc_kwh, hours[0])
        return self._observation

    def _active_observation(self) -> Observation:
        if self._observation is None:
            raise RuntimeError("Call reset(day) before acting or after the episode ends.")
        return self._observation

    def feasible_actions(self) -> tuple[float, ...]:
        return feasible_actions(self._active_observation(), self.config)

    def step(self, action_kwh: float) -> StepResult:
        current = self._active_observation()
        record = dispatch_hour(current, action_kwh, self.config)
        next_hour = current.hour + 1
        terminated = next_hour == HOURS_PER_DAY
        self._observation = (
            None if terminated else Observation(next_hour, record.next_soc_kwh, self._day[next_hour])
        )
        self._history.append(record)
        return StepResult(self._observation, -record.operating_cost, terminated, record)

    def summary(self) -> EpisodeSummary:
        if len(self._history) != HOURS_PER_DAY:
            raise RuntimeError("The episode must finish before requesting its summary.")
        return EpisodeSummary(
            bill=fsum(item.bill for item in self._history),
            terminal_adjustment=self._history[-1].terminal_adjustment,
            wear_cost=fsum(item.wear_cost for item in self._history),
            throughput_kwh=fsum(item.throughput_kwh for item in self._history),
            peak_grid_import_kw=max(item.grid_import_kwh for item in self._history),
            final_soc_kwh=self._history[-1].next_soc_kwh,
        )
