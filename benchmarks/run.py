"""Reproducible sequential benchmark of both model-based reflex engines."""

import argparse
import gc
import json
import math
import os
import platform
import statistics
import tracemalloc
from collections import Counter
from collections.abc import Callable, Sequence
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

from model_based_reflex_agent.application.agent import ModelBasedReflexAgent
from model_based_reflex_agent.domain.models import Action, Percept
from model_based_reflex_agent.domain.world_model import WorldModel
from model_based_reflex_agent.infrastructure.langgraph_engine import LangGraphEngine

Engine = ModelBasedReflexAgent | LangGraphEngine
Factory = Callable[[], Engine]

FACTORIES: dict[str, Factory] = {
    "python": lambda: ModelBasedReflexAgent(WorldModel()),
    "langgraph": lambda: LangGraphEngine(WorldModel()),
}

# Repeated trace includes warning persistence, counter reset, critical
# precedence, hysteresis, mixed levels, recovery and unchanged alarms.
TRACE = (
    Percept(40, 50, 45),
    Percept(80, 90, 75),
    Percept(79, 90, 75),
    Percept(80, 90, 75),
    Percept(85, 95, 85),
    Percept(90, 98, 85),
    Percept(95, 99, 90),
    Percept(92, 96, 89),
    Percept(90, 95, 85),
    Percept(75, 85, 73),
    Percept(70, 80, 70),
    Percept(95, 50, 45),
    Percept(60, 50, 45),
)


def workload(size: int) -> tuple[Percept, ...]:
    if size < 0:
        raise ValueError("Size cannot be negative")
    return tuple(TRACE[i % len(TRACE)] for i in range(size))


def summarize(samples_ns: Sequence[int]) -> dict[str, float]:
    if not samples_ns or min(samples_ns) <= 0:
        raise ValueError("Positive timing samples required")
    ordered = sorted(samples_ns)
    return {
        "mean_us": statistics.mean(ordered) / 1_000,
        "median_us": statistics.median(ordered) / 1_000,
        "p95_us": ordered[math.ceil(0.95 * len(ordered)) - 1] / 1_000,
    }


def verify_equivalence(inputs: Sequence[Percept]) -> dict:
    """Compare complete decisions and internal states at every observation."""
    pure, graph = (factory() for factory in FACTORIES.values())
    counts = Counter({action.value: 0 for action in Action})
    for index, percept in enumerate(inputs):
        decision = pure.step(percept)
        if decision != graph.step(percept) or pure.state != graph.state:
            raise AssertionError(f"Engines differ at observation {index + 1}")
        # NO_ACTION counts cycles with no events, not per-metric traces.
        counts.update(event.action.value for event in decision.events)
        if not decision.events:
            counts[Action.NO_ACTION.value] += 1
    return {"observations": len(inputs), "matched": True, "action_counts": dict(counts)}


def execute(engine: Engine, inputs: Sequence[Percept]) -> None:
    for percept in inputs:
        engine.step(percept)


def warm(engine: Engine, count: int) -> None:
    execute(engine, workload(count))
    engine.reset()


def measure(engine: Engine, inputs: Sequence[Percept]) -> tuple[list[int], int]:
    """Measure individual steps and the full serial batch in one pass."""
    engine.reset()
    latency = []
    batch_start = perf_counter_ns()
    for percept in inputs:
        start = perf_counter_ns()
        engine.step(percept)
        latency.append(perf_counter_ns() - start)
    return latency, perf_counter_ns() - batch_start


def benchmark(size: int, repeats: int, warmup: int) -> dict:
    if size < 1 or repeats < 1 or warmup < 0:
        raise ValueError("Positive size/repeats and nonnegative warmup required")
    inputs = workload(size)
    engines = {name: factory() for name, factory in FACTORIES.items()}
    for engine in engines.values():
        warm(engine, warmup)

    latency = {name: [] for name in engines}
    batches = {name: [] for name in engines}
    for repeat in range(repeats):
        order = tuple(engines) if repeat % 2 == 0 else tuple(reversed(engines))
        for name in order:
            samples, elapsed = measure(engines[name], inputs)
            latency[name].extend(samples)
            batches[name].append(elapsed)

    rows = {}
    for name in engines:
        rows[name] = {
            **summarize(latency[name]),
            "batch_median_ms": statistics.median(batches[name]) / 1_000_000,
            "throughput_per_second": size * repeats * 1_000_000_000 / sum(batches[name]),
            "batch_times_ms": [value / 1_000_000 for value in batches[name]],
        }
    return {
        "size": size,
        "repeats": repeats,
        **rows,
        "mean_latency_ratio": rows["langgraph"]["mean_us"] / rows["python"]["mean_us"],
    }


def measure_setup(factory: Factory, repeats: int = 20) -> dict:
    """Engine construction, including its world model and graph compilation."""
    samples = []
    for _ in range(repeats):
        start = perf_counter_ns()
        engine = factory()
        samples.append(perf_counter_ns() - start)
        del engine
    return summarize(samples)


def measure_memory(factory: Factory, inputs: Sequence[Percept], warmup: int) -> dict:
    """Trace Python allocations in a separate pass, after warmup and reset."""
    engine = factory()
    warm(engine, warmup)
    gc.collect()
    if tracemalloc.is_tracing():
        raise RuntimeError("Stop existing tracemalloc session before benchmarking")
    tracemalloc.start()
    try:
        execute(engine, inputs)
        current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {
        "observations": len(inputs),
        "current_kib": current / 1024,
        "peak_kib": peak / 1024,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[100, 1000, 5000])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--memory-samples", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results.json"))
    args = parser.parse_args(argv)
    if min(args.sizes) < 1 or args.repeats < 1 or args.warmup < 0 or args.memory_samples < 1:
        parser.error("Sizes, repeats and memory-samples must be positive; warmup must be nonnegative")

    report = {
        "environment": {
            "python": platform.python_version(),
            "langgraph": version("langgraph"),
            "platform": platform.platform(),
            "logical_cpu_count": os.cpu_count(),
        },
        "config": {
            "sizes": args.sizes,
            "repeats": args.repeats,
            "warmup": args.warmup,
            "memory_samples": args.memory_samples,
            "setup_repeats": 20,
            "trace_length": len(TRACE),
        },
        "equivalence": verify_equivalence(workload(max(*args.sizes, args.memory_samples))),
        "setup": {name: measure_setup(factory) for name, factory in FACTORIES.items()},
        "timing": [],
        "memory": {},
    }
    print(f"Equivalence: {report['equivalence']['observations']} observations matched", flush=True)
    print("Size | Python mean us | LangGraph mean us | Ratio", flush=True)
    for size in args.sizes:
        row = benchmark(size, args.repeats, args.warmup)
        report["timing"].append(row)
        print(f"{size:5} | {row['python']['mean_us']:14.2f} | "
              f"{row['langgraph']['mean_us']:17.2f} | {row['mean_latency_ratio']:6.2f}x",
              flush=True)

    for name, factory in FACTORIES.items():
        report["memory"][name] = measure_memory(factory, workload(args.memory_samples), args.warmup)
        print(f"{name} traced peak: {report['memory'][name]['peak_kib']:.2f} KiB", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
