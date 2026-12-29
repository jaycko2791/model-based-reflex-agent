"""Immutable domain models for the monitoring agent."""

from dataclasses import dataclass, field
from enum import Enum
from math import isfinite


def validate_number(name: str, value: float, minimum: float, maximum: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not minimum <= value <= maximum
        or not isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number between {minimum} and {maximum}")


class Metric(str, Enum):
    CPU = "CPU"
    MEMORY = "MEMORY"
    TEMPERATURE = "TEMPERATURE"


class MetricLevel(str, Enum):
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


class Action(str, Enum):
    NO_ACTION = "NO_ACTION"
    WARNING_ALERT = "WARNING_ALERT"
    CRITICAL_ALERT = "CRITICAL_ALERT"
    DOWNGRADE = "DOWNGRADE"
    RECOVERY = "RECOVERY"


@dataclass(frozen=True)
class Percept:
    cpu_usage: float
    memory_usage: float
    temperature: float

    def __post_init__(self) -> None:
        validate_number("cpu_usage", self.cpu_usage, 0, 100)
        validate_number("memory_usage", self.memory_usage, 0, 100)
        validate_number("temperature", self.temperature, -40, 150)


@dataclass(frozen=True)
class MetricThresholds:
    warning: float
    warning_recovery: float
    critical: float
    critical_recovery: float
    required_samples: int = 3

    def __post_init__(self) -> None:
        for name in ("warning", "warning_recovery", "critical", "critical_recovery"):
            validate_number(name, getattr(self, name), -40, 150)
        if not self.warning_recovery < self.warning <= self.critical_recovery < self.critical:
            raise ValueError(
                "Thresholds must satisfy warning_recovery < warning "
                "<= critical_recovery < critical"
            )
        if type(self.required_samples) is not int or self.required_samples < 1:
            raise ValueError("required_samples must be a positive integer")


@dataclass(frozen=True)
class Thresholds:
    cpu: MetricThresholds = field(
        default_factory=lambda: MetricThresholds(80, 70, 95, 90)
    )
    memory: MetricThresholds = field(
        default_factory=lambda: MetricThresholds(90, 80, 98, 95)
    )
    temperature: MetricThresholds = field(
        default_factory=lambda: MetricThresholds(75, 70, 90, 85)
    )

    def __post_init__(self) -> None:
        for name, minimum, maximum in (
            ("cpu", 0, 100), ("memory", 0, 100), ("temperature", -40, 150)
        ):
            settings = getattr(self, name)
            if not isinstance(settings, MetricThresholds):
                raise ValueError(f"{name} must be MetricThresholds")
            for attribute in ("warning", "warning_recovery", "critical", "critical_recovery"):
                validate_number(f"{name}.{attribute}", getattr(settings, attribute), minimum, maximum)


@dataclass(frozen=True)
class MetricState:
    level: MetricLevel = MetricLevel.NORMAL
    warning_streak: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.level, MetricLevel):
            raise ValueError("level must be a MetricLevel")
        if type(self.warning_streak) is not int or self.warning_streak < 0:
            raise ValueError("warning_streak must be a nonnegative integer")
        if self.level is not MetricLevel.NORMAL and self.warning_streak != 0:
            raise ValueError("An active alarm cannot have a pending warning streak")


@dataclass(frozen=True)
class SystemState:
    cpu: MetricState = field(default_factory=MetricState)
    memory: MetricState = field(default_factory=MetricState)
    temperature: MetricState = field(default_factory=MetricState)

    def __post_init__(self) -> None:
        if any(not isinstance(state, MetricState) for state in (
            self.cpu, self.memory, self.temperature
        )):
            raise ValueError("SystemState requires three MetricState objects")


@dataclass(frozen=True)
class Transition:
    metric: Metric
    value: float
    previous: MetricState
    current: MetricState
    action: Action


@dataclass(frozen=True)
class Decision:
    percept: Percept
    previous_state: SystemState
    current_state: SystemState
    transitions: tuple[Transition, ...]

    @property
    def events(self) -> tuple[Transition, ...]:
        """Return only operational changes, in CPU, memory, temperature order."""
        return tuple(item for item in self.transitions if item.action is not Action.NO_ACTION)
