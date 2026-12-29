"""LangGraph orchestration of the model-based reflex cycle."""

from typing import NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph

from ..application.ports import StateUpdater
from ..domain.models import Decision, Percept, SystemState
from ..domain.rules import build_decision


class GraphState(TypedDict):
    """Data shared by the nodes during one observation."""

    percept: Percept
    previous_state: SystemState
    current_state: NotRequired[SystemState]
    decision: NotRequired[Decision]


class LangGraphEngine:
    """Keep one session's internal state and execute one graph per observation."""

    def __init__(self, world_model: StateUpdater) -> None:
        self._world_model = world_model
        self._state = SystemState()

        builder = StateGraph(GraphState)
        builder.add_node("update_model", self._update_model)
        builder.add_node("decide", self._decide)
        builder.add_edge(START, "update_model")
        builder.add_edge("update_model", "decide")
        builder.add_edge("decide", END)
        self.graph = builder.compile()

    @property
    def state(self) -> SystemState:
        return self._state

    def reset(self) -> None:
        self._state = SystemState()

    def _update_model(self, state: GraphState) -> dict[str, SystemState]:
        return {
            "current_state": self._world_model.update(
                state["previous_state"], state["percept"]
            )
        }

    def _decide(self, state: GraphState) -> dict[str, Decision]:
        return {
            "decision": build_decision(
                state["previous_state"], state["current_state"], state["percept"]
            )
        }

    def step(self, percept: Percept) -> Decision:
        """Commit the next internal state only after a successful reflex cycle."""
        result = self.graph.invoke({
            "percept": percept,
            "previous_state": self._state,
        })
        decision = result["decision"]
        self._state = decision.current_state
        return decision
