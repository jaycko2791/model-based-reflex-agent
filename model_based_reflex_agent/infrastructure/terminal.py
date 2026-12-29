"""Format agent decisions for terminal output."""

from ..domain.models import Action, Decision


def display_decision(index: int, decision: Decision) -> None:
    print(f"Sample {index}:")
    for item in decision.transitions:
        print(
            f"  {item.metric.value}: {item.previous.level.value} -> {item.current.level.value}"
            f" (value={item.value:g}, streak={item.current.warning_streak})"
        )
    if decision.events:
        for item in decision.events:
            print(f"  Action: {item.metric.value} {item.action.value}")
    else:
        print(f"  Action: {Action.NO_ACTION.value}")
