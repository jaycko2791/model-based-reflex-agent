import pytest

from model_based_reflex_agent.application.agent import ModelBasedReflexAgent
from model_based_reflex_agent.domain.models import (
    Action, Metric, MetricLevel, MetricState, MetricThresholds,
    Percept, SystemState, Thresholds,
)
from model_based_reflex_agent.domain.rules import select_action
from model_based_reflex_agent.domain.world_model import WorldModel

N, W, C = MetricLevel.NORMAL, MetricLevel.WARNING, MetricLevel.CRITICAL


@pytest.mark.parametrize("previous,current,action", [
    (N, N, Action.NO_ACTION), (N, W, Action.WARNING_ALERT),
    (N, C, Action.CRITICAL_ALERT), (W, N, Action.RECOVERY),
    (W, W, Action.NO_ACTION), (W, C, Action.CRITICAL_ALERT),
    (C, N, Action.RECOVERY), (C, W, Action.DOWNGRADE),
    (C, C, Action.NO_ACTION),
])
def test_action_for_all_level_pairs(previous, current, action):
    assert select_action(previous, current) is action


@pytest.mark.parametrize("samples,expected", [
    ([40, 50, 60], N), ([85, 60, 85], N),
    ([80, 85, 90], W), ([40, 95], C), ([95, 92], C),
    ([95, 90], W), ([95, 90, 75], W), ([95, 90, 70], N),
    ([95, 65], N),
])
def test_cpu_sequences(samples, expected):
    agent = ModelBasedReflexAgent(WorldModel())
    for cpu in samples:
        decision = agent.step(Percept(cpu, 50, 45))
    assert decision.current_state.cpu.level is expected


def test_simultaneous_critical_and_recovery_events():
    agent = ModelBasedReflexAgent(WorldModel())
    alert = agent.step(Percept(95, 98, 90))
    assert [(event.metric, event.action) for event in alert.events] == [
        (Metric.CPU, Action.CRITICAL_ALERT),
        (Metric.MEMORY, Action.CRITICAL_ALERT),
        (Metric.TEMPERATURE, Action.CRITICAL_ALERT),
    ]
    assert agent.step(Percept(95, 99, 95)).events == ()
    recovered = agent.step(Percept(70, 80, 70))
    assert [event.action for event in recovered.events] == [Action.RECOVERY] * 3


def test_simultaneous_different_levels():
    agent = ModelBasedReflexAgent(WorldModel())
    for _ in range(2):
        agent.step(Percept(85, 92, 75))
    result = agent.step(Percept(85, 98, 75))
    assert [(event.metric, event.action) for event in result.events] == [
        (Metric.CPU, Action.WARNING_ALERT),
        (Metric.MEMORY, Action.CRITICAL_ALERT),
        (Metric.TEMPERATURE, Action.WARNING_ALERT),
    ]


def test_invalid_percept_does_not_update_state():
    agent = ModelBasedReflexAgent(WorldModel())
    agent.step(Percept(85, 50, 45))
    before = agent.state
    with pytest.raises(ValueError, match="validated Percept"):
        agent.step(None)
    with pytest.raises(ValueError):
        agent.step(Percept(105, 50, 45))
    assert agent.state == before


def test_same_percept_different_history():
    first, second = ModelBasedReflexAgent(WorldModel()), ModelBasedReflexAgent(WorldModel())
    for _ in range(2):
        first.step(Percept(85, 50, 45))
    percept = Percept(85, 50, 45)
    assert first.step(percept).events[0].action is Action.WARNING_ALERT
    assert second.step(percept).events == ()


def test_reset_and_session_isolation():
    first, second = ModelBasedReflexAgent(WorldModel()), ModelBasedReflexAgent(WorldModel())
    first.step(Percept(95, 50, 45))
    assert second.state == SystemState()
    first.reset()
    assert first.state == SystemState()


def test_custom_thresholds():
    agent = ModelBasedReflexAgent(
        WorldModel(Thresholds(cpu=MetricThresholds(80, 70, 95, 90, required_samples=1)))
    )
    assert agent.step(Percept(80, 50, 45)).events[0].action is Action.WARNING_ALERT


def test_deterministic_sequence_and_immutable_snapshot():
    a, b = ModelBasedReflexAgent(WorldModel()), ModelBasedReflexAgent(WorldModel())
    initial = a.state
    for percept in (Percept(85, 95, 80), Percept(90, 95, 80), Percept(95, 95, 80)):
        assert a.step(percept) == b.step(percept)
    assert initial == SystemState()


def test_agent_accepts_independent_state_updater():
    class StubUpdater:
        def __init__(self):
            self.calls = []

        def update(self, previous: SystemState, percept: Percept) -> SystemState:
            self.calls.append((previous, percept))
            return SystemState(cpu=MetricState(MetricLevel.CRITICAL))

    updater = StubUpdater()
    agent = ModelBasedReflexAgent(updater)
    percept = Percept(40, 50, 45)

    first = agent.step(percept)
    assert updater.calls == [(SystemState(), percept)]
    assert first.events[0].action is Action.CRITICAL_ALERT
    assert agent.state == first.current_state

    second = agent.step(percept)
    assert updater.calls[-1] == (first.current_state, percept)
    assert second.events == ()


def test_failed_state_update_does_not_replace_session_state():
    class FailingUpdater:
        def update(self, previous: SystemState, percept: Percept) -> SystemState:
            if percept.cpu_usage == 99:
                raise RuntimeError("Update failed")
            return WorldModel().update(previous, percept)

    agent = ModelBasedReflexAgent(FailingUpdater())
    agent.step(Percept(85, 50, 45))
    previous = agent.state

    with pytest.raises(RuntimeError, match="Update failed"):
        agent.step(Percept(99, 50, 45))

    assert agent.state is previous
