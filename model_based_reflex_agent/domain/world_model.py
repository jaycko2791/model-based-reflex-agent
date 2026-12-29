"""Update the internal representation without performing I/O."""

from dataclasses import dataclass, field

from .models import MetricLevel, MetricState, MetricThresholds, Percept, SystemState, Thresholds


def update_metric(
    previous: MetricState,
    value: float,
    thresholds: MetricThresholds,
) -> MetricState:
    """Apply critical precedence, persistence and hysteresis to a validated metric."""
    if value >= thresholds.critical:
        return MetricState(MetricLevel.CRITICAL)

    if previous.level is MetricLevel.CRITICAL:
        if value <= thresholds.warning_recovery:
            return MetricState()
        if value <= thresholds.critical_recovery:
            return MetricState(MetricLevel.WARNING)
        return previous

    if previous.level is MetricLevel.WARNING:
        if value <= thresholds.warning_recovery:
            return MetricState()
        return previous

    streak = previous.warning_streak + 1 if value >= thresholds.warning else 0
    if streak >= thresholds.required_samples:
        return MetricState(MetricLevel.WARNING)
    return MetricState(warning_streak=streak)


@dataclass(frozen=True)
class WorldModel:
    thresholds: Thresholds = field(default_factory=Thresholds)

    def __post_init__(self) -> None:
        if not isinstance(self.thresholds, Thresholds):
            raise ValueError("thresholds must be Thresholds")

    def update(self, previous: SystemState, percept: Percept) -> SystemState:
        if not isinstance(previous, SystemState):
            raise ValueError("Expected a SystemState")
        if not isinstance(percept, Percept):
            raise ValueError("Expected a validated Percept")

        return SystemState(
            cpu=update_metric(previous.cpu, percept.cpu_usage, self.thresholds.cpu),
            memory=update_metric(previous.memory, percept.memory_usage, self.thresholds.memory),
            temperature=update_metric(
                previous.temperature, percept.temperature, self.thresholds.temperature
            ),
        )
