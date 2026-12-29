"""Contracts required by the application layer."""

from typing import Protocol

from ..domain.models import Percept, SystemState


class StateUpdater(Protocol):
    """Compute the next state from the previous state and a perception."""

    def update(self, previous: SystemState, percept: Percept) -> SystemState:
        ...
