"""The same behavioral requirements apply to both engines."""

from dataclasses import FrozenInstanceError

import pytest

from model_based_reflex_agent.application import agent as python_module
from model_based_reflex_agent.application.agent import ModelBasedReflexAgent
from model_based_reflex_agent.domain.models import (
    Action, Metric, MetricLevel, MetricState, MetricThresholds, Percept, SystemState, Thresholds,
)
from model_based_reflex_agent.domain.world_model import WorldModel
from model_based_reflex_agent.infrastructure import langgraph_engine as graph_module
from model_based_reflex_agent.infrastructure.langgraph_engine import LangGraphEngine

N, W, C = MetricLevel.NORMAL, MetricLevel.WARNING, MetricLevel.CRITICAL


@pytest.fixture(params=[ModelBasedReflexAgent, LangGraphEngine], ids=["python", "langgraph"])
def engine_type(request):
    return request.param


@pytest.mark.parametrize("index,metric,warning,recovery,critical,downgrade", [
    (0, Metric.CPU, 80, 70, 95, 90),
    (1, Metric.MEMORY, 90, 80, 98, 95),
    (2, Metric.TEMPERATURE, 75, 70, 90, 85),
])
def test_complete_metric_lifecycle(engine_type, index, metric, warning, recovery, critical, downgrade):
    engine = engine_type(WorldModel())
    sequence = [
        (warning - 0.01, N, 0, Action.NO_ACTION),
        (warning, N, 1, Action.NO_ACTION),
        (warning + 0.01, N, 2, Action.NO_ACTION),
        (warning - 0.01, N, 0, Action.NO_ACTION),
        (warning, N, 1, Action.NO_ACTION),
        (critical - 0.01, N, 2, Action.NO_ACTION),
        (warning, W, 0, Action.WARNING_ALERT),
        (recovery + 0.01, W, 0, Action.NO_ACTION),
        (critical, C, 0, Action.CRITICAL_ALERT),
        (critical + 0.01, C, 0, Action.NO_ACTION),
        (downgrade + 0.01, C, 0, Action.NO_ACTION),
        (downgrade, W, 0, Action.DOWNGRADE),
        (recovery, N, 0, Action.RECOVERY),
        (warning, N, 1, Action.NO_ACTION),
        (critical, C, 0, Action.CRITICAL_ALERT),
        (recovery - 0.01, N, 0, Action.RECOVERY),
    ]
    for value, level, streak, action in sequence:
        values = [40, 50, 45]
        values[index] = value
        before = engine.state
        decision = engine.step(Percept(*values))
        transition = decision.transitions[index]
        assert decision.previous_state == before
        assert decision.current_state == engine.state
        assert transition.metric is metric
        assert transition.value == value
        assert transition.current == MetricState(level, streak)
        assert transition.action is action
        assert decision.events == (() if action is Action.NO_ACTION else (transition,))
        assert len(decision.transitions) == 3
        assert all(t.current == MetricState() for i, t in enumerate(decision.transitions) if i != index)


def test_independent_counters_and_mixed_actions(engine_type):
    engine = engine_type(WorldModel())
    engine.step(Percept(80, 90, 75))
    second = engine.step(Percept(80, 89, 90))
    assert second.current_state == SystemState(MetricState(N, 2), MetricState(), MetricState(C))
    assert [(t.metric, t.action) for t in second.events] == [(Metric.TEMPERATURE, Action.CRITICAL_ALERT)]
    third = engine.step(Percept(80, 90, 70))
    assert third.current_state == SystemState(MetricState(W), MetricState(N, 1), MetricState())
    assert [(t.metric, t.action) for t in third.events] == [
        (Metric.CPU, Action.WARNING_ALERT), (Metric.TEMPERATURE, Action.RECOVERY),
    ]


def test_distinct_custom_persistence(engine_type):
    model = WorldModel(Thresholds(
        cpu=MetricThresholds(60, 50, 90, 80, 1),
        memory=MetricThresholds(60, 50, 90, 80, 2),
        temperature=MetricThresholds(60, 50, 90, 80, 4),
    ))
    engine = engine_type(model)
    percept = Percept(60, 60, 60)
    assert [t.metric for t in engine.step(percept).events] == [Metric.CPU]
    assert [t.metric for t in engine.step(percept).events] == [Metric.MEMORY]
    assert engine.step(percept).events == ()
    assert [t.metric for t in engine.step(percept).events] == [Metric.TEMPERATURE]


def test_reset_clears_alarms_and_streak_without_affecting_other_session(engine_type):
    model = WorldModel()
    engine, other = engine_type(model), engine_type(model)
    for _ in range(2):
        engine.step(Percept(85, 98, 45))
    other.step(Percept(40, 50, 90))
    snapshot = other.state
    engine.reset()
    assert engine.state == SystemState()
    assert other.state == snapshot
    assert engine.step(Percept(85, 50, 45)).events == ()


def test_decision_snapshots_remain_immutable(engine_type):
    engine = engine_type(WorldModel())
    first = engine.step(Percept(80, 50, 45))
    engine.step(Percept(95, 50, 45))
    assert first.current_state.cpu == MetricState(N, 1)
    assert first.previous_state == SystemState()
    with pytest.raises(FrozenInstanceError):
        first.current_state.cpu.warning_streak = 5
    with pytest.raises(FrozenInstanceError):
        first.transitions[0].action = Action.RECOVERY


def test_failed_decision_does_not_commit_state(engine_type, monkeypatch):
    engine = engine_type(WorldModel())
    engine.step(Percept(80, 50, 45))
    previous = engine.state
    module = python_module if engine_type is ModelBasedReflexAgent else graph_module

    def fail(*args):
        raise RuntimeError("Decision failed")

    with monkeypatch.context() as patch:
        patch.setattr(module, "build_decision", fail)
        with pytest.raises(RuntimeError, match="Decision failed"):
            engine.step(Percept(95, 50, 45))

    assert engine.state is previous
    assert engine.step(Percept(80, 50, 45)).current_state.cpu == MetricState(N, 2)


def test_failed_updater_does_not_commit_state(engine_type):
    class FailingUpdater:
        def update(self, previous, percept):
            if percept.cpu_usage == 99:
                raise RuntimeError("Update failed")
            return WorldModel().update(previous, percept)

    engine = engine_type(FailingUpdater())
    engine.step(Percept(80, 50, 45))
    previous = engine.state
    with pytest.raises(RuntimeError, match="Update failed"):
        engine.step(Percept(99, 50, 45))
    assert engine.state is previous
    assert engine.step(Percept(80, 50, 45)).current_state.cpu == MetricState(N, 2)
