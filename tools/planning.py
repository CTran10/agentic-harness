import json
from dataclasses import dataclass, field

from tools.base import Tool

MAX_PLAN_ITEMS: int = 50
MAX_PLAN_TEXT_LENGTH: int = 500


#//////////////
# Plan State
#//////////////

@dataclass(slots=True)
class PlanState:
    goal: str = ""
    current_hypothesis: str = ""
    known_facts: list[str] = field(default_factory=list)
    next_actions: list[str] = field(default_factory=list)
    completed_actions: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "goal": self.goal,
            "current_hypothesis": self.current_hypothesis,
            "known_facts": list(self.known_facts),
            "next_actions": list(self.next_actions),
            "completed_actions": list(self.completed_actions),
        }


#//////////////
# Update Plan
#//////////////

def update_plan(
    state: PlanState,
    /,
    goal: str | None = None,
    current_hypothesis: str | None = None,
    known_facts: list[str] | None = None,
    next_actions: list[str] | None = None,
    completed_actions: list[str] | None = None,
) -> str:
    updates = {
        "goal": goal,
        "current_hypothesis": current_hypothesis,
        "known_facts": known_facts,
        "next_actions": next_actions,
        "completed_actions": completed_actions,
    }
    if all(value is None for value in updates.values()):
        return _observation(
            "error",
            "No planning fields were provided.",
            state,
            next_actions=("Provide at least one explicit planning field.",),
        )

    try:
        if goal is not None:
            state.goal = _plan_text(goal, field_name="goal")
        if current_hypothesis is not None:
            state.current_hypothesis = _plan_text(
                current_hypothesis,
                field_name="current_hypothesis",
            )
        if known_facts is not None:
            state.known_facts = _plan_items(known_facts, field_name="known_facts")
        if next_actions is not None:
            state.next_actions = _plan_items(next_actions, field_name="next_actions")
        if completed_actions is not None:
            state.completed_actions = _plan_items(
                completed_actions,
                field_name="completed_actions",
            )
    except ValueError as error:
        return _observation(
            "error",
            str(error),
            state,
            next_actions=("Shorten the planning state and retry once.",),
        )

    return _observation(
        "success",
        "Explicit planning state updated.",
        state,
        next_actions=("Continue with the next bounded action.",),
    )


def _plan_text(value: str, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    normalized = value.strip()
    if len(normalized) > MAX_PLAN_TEXT_LENGTH:
        raise ValueError(
            f"{field_name} exceeds the {MAX_PLAN_TEXT_LENGTH}-character limit."
        )
    return normalized


def _plan_items(values: list[str], *, field_name: str) -> list[str]:
    if not isinstance(values, list):
        raise ValueError(f"{field_name} must be a list of strings.")
    if len(values) > MAX_PLAN_ITEMS:
        raise ValueError(f"{field_name} exceeds the {MAX_PLAN_ITEMS}-item limit.")
    return [
        _plan_text(value, field_name=f"{field_name}[{index}]")
        for index, value in enumerate(values)
    ]


def _observation(
    status: str,
    summary: str,
    state: PlanState,
    *,
    next_actions: tuple[str, ...],
) -> str:
    return json.dumps(
        {
            "status": status,
            "summary": summary,
            "next_actions": list(next_actions),
            "artifacts": [],
            "data": state.as_dict(),
        },
        separators=(",", ":"),
    )


UPDATE_PLAN_TOOL = Tool(
    name="update_plan",
    description=(
        "Replace fields in the explicit task plan. Store concise working state, "
        "not private chain-of-thought."
    ),
    parameters={
        "type": "object",
        "properties": {
            "goal": {"type": "string"},
            "current_hypothesis": {"type": "string"},
            "known_facts": {
                "type": "array",
                "items": {"type": "string"},
            },
            "next_actions": {
                "type": "array",
                "items": {"type": "string"},
            },
            "completed_actions": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "additionalProperties": False,
    },
    handler=update_plan,
)
