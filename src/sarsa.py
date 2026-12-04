"""Tabular on-policy SARSA with accumulating eligibility traces."""

from bisect import bisect_right
from dataclasses import dataclass
from random import Random
from typing import Iterable

from .controllers import reserve_active
from .env import Alert, BatteryConfig, BatteryEnv, Observation, StepResult
from .scenarios import Scenario


State = tuple[int, int, int, int, int]
Key = tuple[State, float]
PRICE_BINS = (0.15, 0.25, 0.45, 0.65)
LOAD_BINS = (0.475, 0.95, 1.90, 2.85)
ALERT_CODES = {Alert.NOT_APPLICABLE: 0, Alert.NO_ALERT: 1, Alert.ALERT: 2}


def encode(obs: Observation) -> State:
    return (
        obs.hour,
        int(obs.soc_kwh * 2 + 0.5),
        bisect_right(PRICE_BINS, obs.inputs.price_per_kwh),
        bisect_right(LOAD_BINS, obs.inputs.load_kwh),
        ALERT_CODES[obs.inputs.alert],
    )


@dataclass(frozen=True)
class ReserveReward:
    floor_kwh: float = 0.0
    cost_per_kwh: float = 0.0

    def penalty(self, step: StepResult) -> float:
        if not reserve_active(step.record.observation):
            return 0.0
        return self.cost_per_kwh * max(0.0, self.floor_kwh - step.record.next_soc_kwh)


class Sarsa:
    def __init__(self, alpha: float, trace_lambda: float) -> None:
        if not 0 < alpha <= 1 or not 0 <= trace_lambda <= 1:
            raise ValueError("Require 0 < alpha <= 1 and 0 <= lambda <= 1.")
        self.alpha = alpha
        self.trace_lambda = trace_lambda
        self.q: dict[Key, float] = {}
        self.traces: dict[Key, float] = {}

    def start_episode(self) -> None:
        self.traces.clear()

    def greedy_action(self, state: State, actions: tuple[float, ...]) -> float:
        # Prefer idle (then smaller moves) for equal values, including unseen states.
        return max(actions, key=lambda a: (self.q.get((state, a), 0.0), -abs(a), -a))

    def __call__(self, obs: Observation, actions: tuple[float, ...]) -> float:
        return self.greedy_action(encode(obs), actions)

    def update(self, current: Key, reward: float, following: Key | None) -> None:
        # Undiscounted finite-horizon objective. A true terminal state has no bootstrap.
        td_error = reward + (self.q.get(following, 0.0) if following is not None else 0.0)
        td_error -= self.q.get(current, 0.0)
        if self.trace_lambda == 0:
            self.q[current] = self.q.get(current, 0.0) + self.alpha * td_error
            return
        self.traces[current] = self.traces.get(current, 0.0) + 1.0
        for key, weight in self.traces.items():
            self.q[key] = self.q.get(key, 0.0) + self.alpha * td_error * weight
        if following is None:
            self.traces.clear()
        else:
            for key in self.traces:
                self.traces[key] *= self.trace_lambda


@dataclass(frozen=True)
class TrainingPoint:
    epoch: int
    epsilon: float
    mean_operating_cost: float
    mean_learning_return: float


def train(
    days: Iterable[Scenario], *, seed: int, epochs: int, alpha: float, trace_lambda: float,
    reserve: ReserveReward = ReserveReward(), config: BatteryConfig | None = None,
) -> tuple[Sarsa, tuple[TrainingPoint, ...]]:
    days = tuple(days)
    if epochs < 1 or not days or any(day.split != "train" for day in days):
        raise ValueError("Training requires at least one epoch and only training days.")
    env = BatteryEnv(config)
    agent = Sarsa(alpha, trace_lambda)
    order_rng = Random(seed)
    explore_rng = Random(seed ^ 0x5341525341)
    points = []
    for epoch in range(epochs):
        epsilon = 0.25 + (0.05 - 0.25) * epoch / max(1, epochs - 1)
        indices = list(range(len(days)))
        order_rng.shuffle(indices)
        total_cost = total_return = 0.0

        def choose(obs: Observation) -> Key:
            state = encode(obs)
            actions = env.feasible_actions()
            explore, index = explore_rng.random(), explore_rng.random()
            action = actions[int(index * len(actions))] if explore < epsilon else agent.greedy_action(state, actions)
            return state, action

        for index in indices:
            agent.start_episode()
            current = choose(env.reset(days[index].hours))
            while True:
                step = env.step(current[1])
                obs = step.record.observation
                # Center by the action-independent idle bill; with gamma=1 this
                # leaves the ranking of full-day returns unchanged.
                reward = step.reward + obs.inputs.load_kwh * obs.inputs.price_per_kwh - reserve.penalty(step)
                total_return += reward
                following = choose(step.observation) if step.observation is not None else None
                agent.update(current, reward, following)
                if following is None:
                    break
                current = following
            total_cost += env.summary().operating_cost
        points.append(TrainingPoint(epoch + 1, epsilon, total_cost / len(days), total_return / len(days)))
    return agent, tuple(points)
