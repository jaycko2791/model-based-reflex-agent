# Model-Based Reflex Agent

**Project 02 — Agent Design Patterns | v1.0.0**

A deterministic system monitoring agent that remembers the previous state of
CPU usage, memory usage and temperature. Unlike a simple reflex agent, it
uses internal state to detect persistent warnings and recover using
hysteresis.

The same domain rules run on two engines: pure Python and LangGraph.
This project demonstrates the pattern with simulated observations, Clean
Architecture, automated tests and a reproducible performance benchmark.
No LLM, API key, database, web server or real sensors are required.

## Quick start

Requires Python 3.12 or newer (tested on 3.12.16). From the repository root,
create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

On Linux or macOS, activate with `source .venv/bin/activate`.

For runtime-only installation, use `python -m pip install .`.
Dependencies are declared in `pyproject.toml`; the requirements files
remain convenience entry points for pip.

### Run the agent

```bash
model-based-reflex-agent --engine langgraph --sample 85 50 45 --sample 88 50 45 --sample 90 50 45
model-based-reflex-agent --engine python --sample 85 50 45 --sample 88 50 45 --sample 90 50 45
```

Each sample contains CPU (%), memory (%) and temperature (°C), in that
order. LangGraph is the default engine. Expected CPU transitions:

| Observation | CPU | State | Warning streak | Action |
|---|---:|---|---:|---|
| 1 | 85 | NORMAL | 1 | NO_ACTION |
| 2 | 88 | NORMAL | 2 | NO_ACTION |
| 3 | 90 | WARNING | 0 | WARNING_ALERT |

From the source checkout, the pure Python engine can also run without
installing any packages:

```bash
python -m model_based_reflex_agent --engine python --sample 85 50 45
```

The standard package installation includes LangGraph for the default engine.

## Behavior

| Metric | Warning | Warning recovery | Critical | Critical recovery |
|---|---:|---:|---:|---:|
| CPU (%) | 80 | 70 | 95 | 90 |
| Memory (%) | 90 | 80 | 98 | 95 |
| Temperature (°C) | 75 | 70 | 90 | 85 |

- A warning requires three consecutive accepted observations at or above its
  threshold while NORMAL. A sub-threshold observation resets the streak.
- Critical alarms activate immediately, regardless of the preceding state.
- CRITICAL downgrades at its critical recovery threshold, or recovers
  directly to NORMAL at or below the warning recovery threshold.
- WARNING clears at or below its warning recovery threshold.
- All three metrics maintain independent states. Notifications are emitted
  only on level changes, in CPU, memory and temperature order.

All observations must be finite. CPU and memory must be in [0, 100], and
temperature in [-40, 150]. The CLI prevalidates the entire sequence.
Exit codes: 0 success (including alarms), 1 runtime error, 2 invalid input.
Thresholds are illustrative, not validated hardware safety limits.

## Architecture

```text
model_based_reflex_agent/
    domain/
        models.py
        world_model.py
        rules.py
    application/
        agent.py
        ports.py
    infrastructure/
        cli.py
        terminal.py
        langgraph_engine.py
    __main__.py
tests/
benchmarks/
.github/workflows/ci.yml
```

| Layer | Responsibility |
|---|---|
| Domain | Immutable models, state transitions and decision rules |
| Application | Pure Python agent and StateUpdater protocol |
| Infrastructure | CLI, composition, terminal output and LangGraph orchestration |

Dependencies point inward. Both engines receive an injected state updater
and reuse the same domain logic. LangGraph remains outside the domain.

```mermaid
flowchart LR
    A([START]) --> B[update_model]
    B --> C[decide]
    C --> D([END])
```

The graph compiles once per instance and runs one observation per invocation.
The engine passes the previous SystemState to the graph and commits the
new state only after a successful decision. Each instance is an independent
in-memory session; no checkpointer or persistent storage is used.

## Python API

```python
from model_based_reflex_agent.application.agent import ModelBasedReflexAgent
from model_based_reflex_agent.domain.models import Percept
from model_based_reflex_agent.domain.world_model import WorldModel

agent = ModelBasedReflexAgent(WorldModel())

for cpu in (85, 88, 90, 95, 92, 90, 69):
    decision = agent.step(Percept(cpu, 50, 45))
    print(cpu, decision.current_state.cpu.level.value,
          [event.action.value for event in decision.events])

agent.reset()
```

To use LangGraph instead, import
`LangGraphEngine` from `model_based_reflex_agent.infrastructure.langgraph_engine`
and construct `LangGraphEngine(WorldModel())`. Both engines provide the
same `step`, `state` and `reset` operations. For custom thresholds, inject
a `WorldModel(Thresholds(...))` using `MetricThresholds` for individual metrics.

## Tests

```bash
python -m pytest -v
python -m pytest --cov=model_based_reflex_agent --cov-branch --cov-report=term-missing --cov-fail-under=100
```

The suite covers model validation, decision rules, threshold boundaries,
state retention, session isolation, atomic updates on failure, engine
equivalence, CLI integration and benchmark report generation.

The final release was verified on Linux with Python 3.12.16 and LangGraph
1.3.6: **147 tests passed, 100% runtime statement and branch coverage**.
A clean virtual environment installed the built wheel, ran both CLI engines
with identical output, passed pip check and reran the full test suite.
The pure Python CLI also ran after a no-dependencies installation. The coverage gate applies to the application package,
not benchmark scripts or third-party libraries.
The CI workflow runs these tests and CLI smoke tests on Ubuntu and Windows
with Python 3.12. The workflow is configured but has not yet been executed on GitHub;
Windows remains unverified locally.

## Benchmarks

```bash
python -m benchmarks.run --sizes 100 1000 5000 --repeats 3 --warmup 100 --memory-samples 1000 --output benchmarks/local_results.json
```

The benchmark checks complete decision/state equivalence, then measures
latency, batch duration, throughput, setup and traced Python allocations.
The default workload is sequential and deterministic; warmup, reset, setup
and I/O are excluded from step timing.

Recorded stage 9 comparison (5,000 observations per batch, three repeats):

| Metric | Python | LangGraph |
|---|---:|---:|
| Mean latency (µs) | 10.79 | 1,338.49 |
| Median latency (µs) | 5.28 | 1,026.27 |
| P95 latency (µs) | 7.97 | 3,082.23 |
| Throughput (obs/s) | 89,339 | 746 |

All 5,000 decisions and states in the separate equivalence check matched.
Pure Python was faster for this workload; LangGraph provides explicit
workflow orchestration. Results were measured on one shared Linux
environment, not universal speed guarantees.

See [full results](benchmarks/RESULTS.md) and
[raw measurements](benchmarks/results.json). Save new runs to
`benchmarks/local_results.json` to preserve the recorded baseline.

## Limitations

- Simulated readings and notifications; no system interventions.
- State persists within one process only; no concurrent calls per session.
- Fixed deterministic rules, no learning, prediction or goal planning.
- Observations count toward persistence, not elapsed time.
- Full coverage does not guarantee correctness for every possible input.

## License

[MIT](LICENSE)
