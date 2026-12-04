"""Online rule baselines and an offline, perfect-foresight DP reference."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Iterable

from .env import (
    Alert, BatteryConfig, BatteryEnv, EpisodeSummary, HourInput, HourRecord,
    HOURS_PER_DAY, Observation, dispatch_hour, feasible_actions,
)
from .scenarios import ALERT_HOURS


Policy = Callable[[Observation, tuple[float, ...]], float]


def idle_policy(_observation: Observation, _actions: tuple[float, ...]) -> float:
    return 0.0


def reserve_active(observation: Observation) -> bool:
    return observation.hour in ALERT_HOURS and observation.inputs.alert is Alert.ALERT


@dataclass(frozen=True)
class TariffRule:
    charge_below: float = 0.15
    discharge_above: float = 0.25
    reserve_kwh: float = 0.0

    def __call__(self, observation: Observation, actions: tuple[float, ...]) -> float:
        price = observation.inputs.price_per_kwh
        if price <= self.charge_below:
            return max(actions)
        if price >= self.discharge_above:
            floor = self.reserve_kwh if reserve_active(observation) else 0.0
            return min((a for a in actions if a < 0 and observation.soc_kwh + a >= floor), default=0.0)
        return 0.0


def rollout(
    day: Iterable[HourInput], policy: Policy, config: BatteryConfig | None = None,
) -> tuple[EpisodeSummary, tuple[HourRecord, ...]]:
    env = BatteryEnv(config)
    obs = env.reset(day)
    while obs is not None:
        obs = env.step(policy(obs, env.feasible_actions())).observation
    return env.summary(), env.history


@dataclass(frozen=True)
class OraclePlan:
    actions: tuple[float, ...]
    operating_cost: float


def perfect_foresight(day: Iterable[HourInput], config: BatteryConfig | None = None) -> OraclePlan:
    """Bellman recursion on reachable SoCs, minimizing adjusted bill plus wear."""
    env = BatteryEnv(config)
    hours = tuple(day)
    start = env.reset(hours)
    battery = env.config

    @lru_cache(maxsize=None)
    def solve(hour: int, soc: float) -> tuple[float, float]:
        if hour == HOURS_PER_DAY:
            return 0.0, 0.0
        obs = Observation(hour, soc, hours[hour])
        choices = []
        for action in feasible_actions(obs, battery):
            step = dispatch_hour(obs, action, battery)
            future, _ = solve(hour + 1, step.next_soc_kwh)
            choices.append((step.operating_cost + future, abs(action), action))
        cost, _, action = min(choices)
        return cost, action

    try:
        optimum, _ = solve(start.hour, start.soc_kwh)
        actions = []
        soc = start.soc_kwh
        for hour, inputs in enumerate(hours):
            _, action = solve(hour, soc)
            actions.append(action)
            soc = dispatch_hour(Observation(hour, soc, inputs), action, battery).next_soc_kwh
        return OraclePlan(tuple(actions), optimum)
    finally:
        solve.cache_clear()
