# Stage 9 — Benchmark results

Measured on Linux x86_64, Python 3.12.16, LangGraph 1.3.6 (9 logical CPUs reported).
The deterministic 13-observation trace was repeated for each batch. Each size was
measured three times after 100 warmup observations per engine; state reset and setup
were outside the timed loop. The order alternated. The timed batch includes loop and
per-observation timing overhead. No terminal output, sensor I/O or LLM calls were timed.

## Correctness

All 5,000 complete decisions and internal states matched.

The following counts describe the comparison sequence (not the timed repetitions).
NO_ACTION counts observations without notifications; other values count notifications.

| Action | Count |
|---|---:|
| NO_ACTION | 2,309 |
| WARNING_ALERT | 1,155 |
| CRITICAL_ALERT | 1,539 |
| DOWNGRADE | 1,152 |
| RECOVERY | 1,536 |

## Execution latency and throughput

| Observations per batch | Engine | Mean (µs) | Median (µs) | p95 (µs) | Median batch (ms) | Throughput (obs/s) |
|---:|---|---:|---:|---:|---:|---:|
| 100 | python | 5.73 | 5.26 | 6.54 | 0.56 | 131,756 |
| 100 | langgraph | 1213.73 | 724.90 | 3161.52 | 88.34 | 823 |
| 1,000 | python | 17.25 | 5.47 | 10.90 | 21.93 | 56,182 |
| 1,000 | langgraph | 1580.43 | 1010.84 | 4122.19 | 1368.65 | 632 |
| 5,000 | python | 10.79 | 5.28 | 7.97 | 60.85 | 89,339 |
| 5,000 | langgraph | 1338.49 | 1026.27 | 3082.23 | 7000.73 | 746 |

Each latency summary pools all three batches. p95 uses nearest rank;
throughput equals total observations divided by total measured batch time.
The mean latency ratio was 211.7x at 100, 91.6x at 1,000, 124.1x at 5,000.

## Setup and memory

| Engine | Median setup (µs, 20 repeats) | Current traced allocations (KiB) | Peak traced allocations (KiB) |
|---|---:|---:|---:|
| python | 8.40 | 63.59 | 64.84 |
| langgraph | 507.99 | 117.03 | 145.67 |

Setup includes constructing the world model and engine, including compilation for
LangGraph. Imports are excluded. Memory is a separate 1,000-observation
tracemalloc pass after warmup/reset; it records incremental traced Python allocations,
not process RSS, native allocations, or the memory already allocated during setup.
No tracing was active during latency measurements.

## Interpretation

Pure Python is the more efficient implementation for this small, deterministic,
sequential workload. LangGraph adds workflow orchestration overhead while preserving
the same decisions. Its value here is explicit graph structure and a foundation for
more complex workflows, not faster execution.

These are measurements from one shared Linux environment, not universal performance
guarantees. Batch times varied across repeats; mean latency is sensitive to rare
long pauses, so median and p95 are also reported. Windows, concurrent calls, durable
checkpointing, real sensors and external services were not benchmarked.

## Verification

147 tests passed; project runtime coverage remains 100% of statements and branches.
The one existing AnyIO pytest-plugin deprecation warning did not affect the tests.
The benchmark module itself is not part of the runtime coverage target.

Raw measurements: [results.json](results.json).
