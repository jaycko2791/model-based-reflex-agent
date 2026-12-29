"""Terminal adapter and composition root."""

import argparse
import sys
from collections.abc import Sequence

from ..application.agent import ModelBasedReflexAgent
from ..domain.models import Percept
from ..domain.world_model import WorldModel
from .terminal import display_decision


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Model-Based System Monitoring Agent")
    parser.add_argument(
        "--sample", nargs=3, action="append", type=float, required=True,
        metavar=("CPU", "MEMORY", "TEMPERATURE"),
        help="Provide one observation. Repeat this argument for a sequence.",
    )
    parser.add_argument("--engine", choices=("python", "langgraph"), default="langgraph")
    args = parser.parse_args(argv)

    try:
        # Validate the entire sequence before starting execution.
        percepts = [Percept(*sample) for sample in args.sample]
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    try:
        world_model = WorldModel()
        if args.engine == "langgraph":
            from .langgraph_engine import LangGraphEngine

            agent = LangGraphEngine(world_model)
        else:
            agent = ModelBasedReflexAgent(world_model)
        for index, percept in enumerate(percepts, start=1):
            display_decision(index, agent.step(percept))
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0
