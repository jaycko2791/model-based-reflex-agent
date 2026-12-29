"""Determine actions from changes in the internal state."""

from .models import Action, Decision, Metric, MetricLevel, Percept, SystemState, Transition


def select_action(previous: MetricLevel, current: MetricLevel) -> Action:
    if previous is current:
        return Action.NO_ACTION
    if current is MetricLevel.CRITICAL:
        return Action.CRITICAL_ALERT
    if current is MetricLevel.NORMAL:
        return Action.RECOVERY
    if previous is MetricLevel.CRITICAL:
        return Action.DOWNGRADE
    return Action.WARNING_ALERT


def build_decision(
    previous: SystemState, current: SystemState, percept: Percept
) -> Decision:
    observations = (
        (Metric.CPU, percept.cpu_usage, previous.cpu, current.cpu),
        (Metric.MEMORY, percept.memory_usage, previous.memory, current.memory),
        (Metric.TEMPERATURE, percept.temperature, previous.temperature, current.temperature),
    )
    transitions = tuple(
        Transition(metric, value, before, after, select_action(before.level, after.level))
        for metric, value, before, after in observations
    )
    return Decision(percept, previous, current, transitions)
