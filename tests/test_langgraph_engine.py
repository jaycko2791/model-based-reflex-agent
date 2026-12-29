import random

import pytest

from model_based_reflex_agent.application.agent import ModelBasedReflexAgent
from model_based_reflex_agent.domain.models import (
    Action, MetricLevel, MetricThresholds, Percept, SystemState, Thresholds,
)
from model_based_reflex_agent.domain.world_model import WorldModel
from model_based_reflex_agent.infrastructure.langgraph_engine import LangGraphEngine


def test_graph_structure():
    graph = LangGraphEngine(WorldModel()).graph.get_graph()
    assert {(edge.source, edge.target) for edge in graph.edges} == {
        ("__start__", "update_model"),
        ("update_model", "decide"),
        ("decide", "__end__"),
    }


def test_state_persists_across_invocations():
    engine = LangGraphEngine(WorldModel())
    for streak in (1, 2):
        decision = engine.step(Percept(85, 50, 45))
        assert engine.state.cpu.warning_streak == streak
        assert decision.events == ()
    decision = engine.step(Percept(85, 50, 45))
    assert decision.events[0].action is Action.WARNING_ALERT
    assert engine.state.cpu.level is MetricLevel.WARNING


def test_critical_hysteresis_and_recovery():
    engine = LangGraphEngine(WorldModel())
    for cpu, expected in (
        (95, Action.CRITICAL_ALERT),
        (92, Action.NO_ACTION),
        (90, Action.DOWNGRADE),
        (75, Action.NO_ACTION),
        (70, Action.RECOVERY),
    ):
        decision = engine.step(Percept(cpu, 50, 45))
        assert decision.transitions[0].action is expected


def test_session_isolation_and_reset():
    first = LangGraphEngine(WorldModel())
    second = LangGraphEngine(WorldModel())
    for _ in range(2):
        first.step(Percept(85, 50, 45))
    assert second.state == SystemState()
    first.reset()
    assert first.state == SystemState()
    assert first.step(Percept(85, 50, 45)).events == ()


def test_invalid_input_preserves_state():
    engine = LangGraphEngine(WorldModel())
    engine.step(Percept(85, 50, 45))
    before = engine.state
    with pytest.raises(ValueError, match="validated Percept"):
        engine.step(None)
    assert engine.state is before
    assert engine.step(Percept(85, 50, 45)).current_state.cpu.warning_streak == 2


def test_custom_world_model():
    model = WorldModel(Thresholds(cpu=MetricThresholds(80, 70, 95, 90, 1)))
    engine = LangGraphEngine(model)
    assert engine.step(Percept(80, 50, 45)).events[0].action is Action.WARNING_ALERT


def test_python_and_langgraph_equivalence():
    model = WorldModel()
    pure = ModelBasedReflexAgent(model)
    graph = LangGraphEngine(model)
    rng = random.Random(7)
    for _ in range(250):
        percept = Percept(
            rng.choice((65, 70, 79, 80, 85, 90, 95)),
            rng.choice((75, 80, 89, 90, 95, 98)),
            rng.choice((65, 70, 74, 75, 85, 90)),
        )
        assert pure.step(percept) == graph.step(percept)
        assert pure.state == graph.state
