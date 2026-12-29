import pytest

from model_based_reflex_agent.domain.models import (
    MetricLevel, MetricState, MetricThresholds, Percept, SystemState,
)
from model_based_reflex_agent.domain.world_model import WorldModel, update_metric

N, W, C = MetricLevel.NORMAL, MetricLevel.WARNING, MetricLevel.CRITICAL


@pytest.mark.parametrize("level,streak,value,expected_level,expected_streak", [
    (N, 0, 79.99, N, 0),
    (N, 0, 80, N, 1),
    (N, 1, 80.01, N, 2),
    (N, 2, 80, W, 0),
    (N, 2, 79.99, N, 0),
    (N, 0, 94.99, N, 1),
    (N, 0, 95, C, 0),
    (N, 0, 95.01, C, 0),
    (W, 0, 95, C, 0),
    (W, 0, 70.01, W, 0),
    (W, 0, 70, N, 0),
    (W, 0, 69.99, N, 0),
    (C, 0, 95, C, 0),
    (C, 0, 90.01, C, 0),
    (C, 0, 90, W, 0),
    (C, 0, 89.99, W, 0),
    (C, 0, 70.01, W, 0),
    (C, 0, 70, N, 0),
    (C, 0, 69.99, N, 0),
])
def test_update_metric(level, streak, value, expected_level, expected_streak):
    previous = MetricState(level, streak)
    actual = update_metric(previous, value, MetricThresholds(80, 70, 95, 90))
    assert actual == MetricState(expected_level, expected_streak)
    assert previous == MetricState(level, streak)


def test_model_updates_independent_metrics():
    current = WorldModel().update(SystemState(), Percept(85, 98, 75))
    assert current.cpu == MetricState(N, 1)
    assert current.memory == MetricState(C)
    assert current.temperature == MetricState(N, 1)


def test_world_model_rejects_invalid_thresholds():
    with pytest.raises(ValueError, match="thresholds must be Thresholds"):
        WorldModel(None)


def test_world_model_rejects_invalid_previous_state():
    with pytest.raises(ValueError, match="Expected a SystemState"):
        WorldModel().update(None, Percept(40, 50, 45))


def test_world_model_is_pure_and_deterministic():
    model = WorldModel()
    previous = SystemState(cpu=MetricState(N, 2), memory=MetricState(C))
    percept = Percept(80, 95, 90)
    expected = SystemState(cpu=MetricState(W), memory=MetricState(W), temperature=MetricState(C))
    assert model.update(previous, percept) == expected
    assert model.update(previous, percept) == expected
    assert previous == SystemState(cpu=MetricState(N, 2), memory=MetricState(C))
