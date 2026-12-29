from dataclasses import FrozenInstanceError

import pytest

from model_based_reflex_agent.domain.models import (
    MetricLevel, MetricState, MetricThresholds, Percept, SystemState, Thresholds,
)


@pytest.mark.parametrize("values", [(0, 0, -40), (100, 100, 150)])
def test_valid_percept_boundaries(values):
    assert Percept(*values).temperature == values[2]


@pytest.mark.parametrize("field", ["cpu_usage", "memory_usage", "temperature"])
@pytest.mark.parametrize("value", [None, True, "80", float("nan"), float("inf"), -float("inf")])
def test_invalid_percept_type_or_nonfinite(field, value):
    values = {"cpu_usage": 40, "memory_usage": 50, "temperature": 45}
    with pytest.raises(ValueError, match=field):
        Percept(**(values | {field: value}))


@pytest.mark.parametrize("field,value", [
    ("cpu_usage", -0.01), ("cpu_usage", 100.01),
    ("memory_usage", -0.01), ("memory_usage", 100.01),
    ("temperature", -40.01), ("temperature", 150.01),
])
def test_invalid_percept_range(field, value):
    values = {"cpu_usage": 40, "memory_usage": 50, "temperature": 45}
    with pytest.raises(ValueError):
        Percept(**(values | {field: value}))


@pytest.mark.parametrize("values", [
    (80, 80, 95, 90), (80, 70, 95, 79), (80, 70, 95, 95),
    (80, 70, 151, 90), (float("nan"), 70, 95, 90),
])
def test_invalid_threshold_configuration(values):
    with pytest.raises(ValueError):
        MetricThresholds(*values)


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_required_samples_must_be_positive_integer(value):
    with pytest.raises(ValueError):
        MetricThresholds(80, 70, 95, 90, value)


def test_percentage_thresholds_must_be_in_range():
    with pytest.raises(ValueError, match="cpu"):
        Thresholds(cpu=MetricThresholds(80, 70, 105, 90))


def test_invalid_metric_state():
    with pytest.raises(ValueError):
        MetricState(MetricLevel.WARNING, 1)
    with pytest.raises(ValueError):
        MetricState(warning_streak=-1)
    with pytest.raises(ValueError):
        MetricState("NORMAL")


def test_immutable_percept_and_state():
    with pytest.raises(FrozenInstanceError):
        Percept(40, 50, 45).cpu_usage = 80
    with pytest.raises(FrozenInstanceError):
        SystemState().cpu = MetricState()


@pytest.mark.parametrize("metric", ["cpu", "memory", "temperature"])
def test_thresholds_reject_wrong_object_type(metric):
    with pytest.raises(ValueError, match=f"{metric} must be MetricThresholds"):
        Thresholds(**{metric: None})


@pytest.mark.parametrize("metric", ["cpu", "memory", "temperature"])
def test_system_state_rejects_wrong_object_type(metric):
    with pytest.raises(ValueError, match="SystemState requires three MetricState"):
        SystemState(**{metric: None})


@pytest.mark.parametrize("streak", [True, 1.5, "1", None])
def test_warning_streak_requires_integer(streak):
    with pytest.raises(ValueError, match="nonnegative integer"):
        MetricState(warning_streak=streak)
