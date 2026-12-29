"""Coordinate the reflex cycle and keep a single session's internal state."""

from ..domain.models import Decision, Percept, SystemState
from ..domain.rules import build_decision
from .ports import StateUpdater


class ModelBasedReflexAgent:
    def __init__(self, world_model: StateUpdater) -> None:
        self._world_model = world_model
        self._state = SystemState()

    @property
    def state(self) -> SystemState:
        return self._state

    def reset(self) -> None:
        self._state = SystemState()

    def step(self, percept: Percept) -> Decision:
        previous = self._state
        current = self._world_model.update(previous, percept)
        decision = build_decision(previous, current, percept)
        self._state = current
        return decision
