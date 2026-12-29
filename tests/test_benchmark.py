"""Check the benchmark without asserting machine-dependent timing values."""

import json

import pytest

from benchmarks.run import TRACE, benchmark, main, summarize, verify_equivalence, workload
from model_based_reflex_agent.domain.models import Action


def test_workload_repeats_trace_in_order():
    assert workload(len(TRACE) + 1) == (*TRACE, TRACE[0])
    assert workload(0) == ()
    with pytest.raises(ValueError):
        workload(-1)


def test_summary_units_and_nearest_rank_percentile():
    assert summarize([1000, 2000, 3000, 4000]) == {
        "mean_us": 2.5, "median_us": 2.5, "p95_us": 4.0,
    }


@pytest.mark.parametrize("samples", [[], [0], [-1]])
def test_summary_rejects_invalid_samples(samples):
    with pytest.raises(ValueError):
        summarize(samples)


def test_trace_has_all_actions_and_matching_decisions():
    result = verify_equivalence(TRACE)
    assert result["matched"]
    assert result["observations"] == len(TRACE)
    assert all(result["action_counts"][action.value] > 0 for action in Action)


def test_small_benchmark_reports_positive_measurements():
    row = benchmark(size=3, repeats=2, warmup=1)
    assert row["size"] == 3
    for engine in ("python", "langgraph"):
        assert len(row[engine]["batch_times_ms"]) == 2
        assert row[engine]["mean_us"] > 0
        assert row[engine]["throughput_per_second"] > 0


def test_main_writes_json_report(tmp_path):
    output = tmp_path / "report.json"
    assert main(["--sizes", "3", "--repeats", "1", "--warmup", "1",
                 "--memory-samples", "2", "--output", str(output)]) == 0
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["equivalence"]["matched"]
    assert result["memory"]["python"]["peak_kib"] >= 0
    assert result["memory"]["langgraph"]["observations"] == 2
    assert result["setup"]["langgraph"]["median_us"] > 0
