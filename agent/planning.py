from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from langchain.tools import tool
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolCallId
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from agent.permissions import get_thread_id

PlanStatus = Literal["pending", "in_progress", "completed", "blocked"]

VALID_PLAN_STATUSES: tuple[PlanStatus, ...] = (
    "pending",
    "in_progress",
    "completed",
    "blocked",
)

PLANNING_TOOL_NAMES: frozenset[str] = frozenset(
    {"create_plan", "update_plan_step", "get_plan", "clear_plan"}
)

MAX_PLAN_STEPS = 20
MAX_GOAL_CHARS = 300
MAX_STEP_TITLE_CHARS = 200
MAX_STEP_NOTE_CHARS = 300

_STATUS_MARKERS: dict[PlanStatus, str] = {
    "pending": "[ ] PENDING",
    "in_progress": "[>] IN_PROGRESS",
    "completed": "[x] COMPLETED",
    "blocked": "[!] BLOCKED",
}


class PlanValidationError(ValueError):
    """Raised when task-plan input, status transitions, or stored data are invalid."""


def _sanitize_text(
    raw: Any,
    field_name: str,
    max_chars: int,
    *,
    allow_empty: bool = False,
) -> str:
    """Validate string input, collapse control/newline characters, and cap length."""
    if not isinstance(raw, str):
        raise PlanValidationError(f"Error: {field_name} must be a string.")
    neutralized = raw.replace("```", "` ` `")
    cleaned = " ".join(neutralized.split())
    if not allow_empty and not cleaned:
        raise PlanValidationError(f"Error: {field_name} must not be empty.")
    if len(cleaned) > max_chars:
        raise PlanValidationError(
            f"Error: {field_name} exceeds maximum allowed length ({max_chars} chars)."
        )
    return cleaned


def _validate_status(raw: Any) -> PlanStatus:
    """Validate and normalize a task step status."""
    if not isinstance(raw, str):
        raise PlanValidationError(
            f"Error: status must be one of {', '.join(VALID_PLAN_STATUSES)}."
        )
    normalized = raw.strip().lower()
    if normalized not in VALID_PLAN_STATUSES:
        raise PlanValidationError(
            f"Error: invalid status '{raw}'. Must be one of {', '.join(VALID_PLAN_STATUSES)}."
        )
    return normalized  # type: ignore[return-value]


@dataclass(frozen=True)
class PlanStep:
    """Immutable single step inside a TaskPlan."""

    id: str
    title: str
    status: PlanStatus = "pending"
    note: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "title": self.title,
            "status": self.status,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: Any) -> PlanStep:
        if not isinstance(data, Mapping):
            raise PlanValidationError("Error: step entry must be a mapping.")
        step_id = _sanitize_text(data.get("id"), "step id", 32)
        title = _sanitize_text(data.get("title"), "step title", MAX_STEP_TITLE_CHARS)
        status = _validate_status(data.get("status", "pending"))
        raw_note = data.get("note", "")
        note = "" if raw_note is None else _sanitize_text(
            raw_note, "step note", MAX_STEP_NOTE_CHARS, allow_empty=True
        )
        return cls(id=step_id, title=title, status=status, note=note)


@dataclass(frozen=True)
class TaskPlan:
    """Immutable thread-scoped task plan stored in LangGraph AgentState."""

    goal: str
    steps: tuple[PlanStep, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "steps": [step.to_dict() for step in self.steps],
        }

    @classmethod
    def from_dict(cls, data: Any) -> TaskPlan:
        if not isinstance(data, Mapping):
            raise PlanValidationError("Error: task plan must be a mapping.")
        goal = _sanitize_text(data.get("goal"), "goal", MAX_GOAL_CHARS)
        raw_steps = data.get("steps")
        if not isinstance(raw_steps, Sequence) or isinstance(raw_steps, (str, bytes)):
            raise PlanValidationError("Error: steps must be a list of step objects.")
        if not raw_steps:
            raise PlanValidationError("Error: plan must contain at least 1 step.")
        if len(raw_steps) > MAX_PLAN_STEPS:
            raise PlanValidationError(
                f"Error: plan exceeds maximum of {MAX_PLAN_STEPS} steps."
            )
        parsed_steps: list[PlanStep] = []
        seen_ids: set[str] = set()
        for item in raw_steps:
            step = PlanStep.from_dict(item)
            if step.id in seen_ids:
                raise PlanValidationError(f"Error: duplicate step id '{step.id}'.")
            seen_ids.add(step.id)
            parsed_steps.append(step)
        return cls(goal=goal, steps=tuple(parsed_steps))


def create_task_plan(goal: str, steps: Sequence[str]) -> TaskPlan:
    """Create a validated TaskPlan with all steps initialized as pending."""
    clean_goal = _sanitize_text(goal, "goal", MAX_GOAL_CHARS)
    if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)):
        raise PlanValidationError("Error: steps must be a non-empty list of step titles.")
    if not steps:
        raise PlanValidationError("Error: plan must include at least one step.")
    if len(steps) > MAX_PLAN_STEPS:
        raise PlanValidationError(
            f"Error: plan cannot have more than {MAX_PLAN_STEPS} steps."
        )

    plan_steps: list[PlanStep] = []
    for idx, raw_title in enumerate(steps, start=1):
        title = _sanitize_text(raw_title, f"step {idx} title", MAX_STEP_TITLE_CHARS)
        plan_steps.append(PlanStep(id=f"step-{idx}", title=title, status="pending", note=""))

    return TaskPlan(goal=clean_goal, steps=tuple(plan_steps))


def update_task_plan_step(
    plan: TaskPlan,
    step_id: str,
    status: str,
    note: str | None = None,
) -> TaskPlan:
    """Return a new TaskPlan with one step updated after validating transition rules."""
    clean_id = _sanitize_text(step_id, "step_id", 32)
    next_status = _validate_status(status)
    clean_note: str | None = None
    if note is not None:
        clean_note = _sanitize_text(note, "note", MAX_STEP_NOTE_CHARS, allow_empty=True)

    found = False
    updated_steps: list[PlanStep] = []
    for step in plan.steps:
        if step.id != clean_id:
            updated_steps.append(step)
            continue

        found = True
        if step.status == "completed" and next_status in {"pending", "blocked"}:
            raise PlanValidationError(
                f"Error: cannot transition completed step '{clean_id}' directly to "
                f"'{next_status}'. Set to 'in_progress' to reopen or create a new plan."
            )

        if clean_note is not None:
            final_note = clean_note
        elif step.status == "blocked" and next_status != "blocked":
            final_note = ""
        else:
            final_note = step.note

        updated_steps.append(
            PlanStep(id=step.id, title=step.title, status=next_status, note=final_note)
        )

    if not found:
        raise PlanValidationError(f"Error: unknown step_id '{clean_id}'.")

    return TaskPlan(goal=plan.goal, steps=tuple(updated_steps))


def parse_task_plan(raw_plan: Mapping[str, Any] | TaskPlan | None) -> TaskPlan | None:
    """Parse stored plan data into a TaskPlan, returning None when absent or invalid."""
    if raw_plan is None:
        return None
    if isinstance(raw_plan, TaskPlan):
        return raw_plan
    try:
        return TaskPlan.from_dict(raw_plan)
    except PlanValidationError:
        return None


def format_task_plan(raw_plan: Mapping[str, Any] | TaskPlan | None) -> str:
    """Format a TaskPlan cleanly for tool output, system prompts, and CLI display."""
    if raw_plan is None:
        return "No active task plan for this thread."
    plan = raw_plan if isinstance(raw_plan, TaskPlan) else parse_task_plan(raw_plan)
    if plan is None:
        return "No active task plan for this thread."

    completed = sum(1 for s in plan.steps if s.status == "completed")
    in_progress = sum(1 for s in plan.steps if s.status == "in_progress")
    pending = sum(1 for s in plan.steps if s.status == "pending")
    blocked = sum(1 for s in plan.steps if s.status == "blocked")

    lines = [
        f"Goal: {plan.goal}",
        f"Progress: {completed}/{len(plan.steps)} completed "
        f"({in_progress} in_progress, {pending} pending, {blocked} blocked)",
        "Steps:",
    ]
    for step in plan.steps:
        marker = _STATUS_MARKERS[step.status]
        line = f"  - {step.id} {marker}: {step.title}"
        if step.note:
            line += f" (note: {step.note})"
        lines.append(line)
    return "\n".join(lines)


def create_planning_tools() -> list:
    """Create LangGraph tools that read and update thread-scoped task_plan state."""

    @tool
    def create_plan(
        goal: str,
        steps: list[str],
        tool_call_id: Annotated[str, InjectedToolCallId],
        config: RunnableConfig,
        task_plan: Annotated[dict[str, Any] | None, InjectedState("task_plan")] = None,
    ) -> Command | ToolMessage:
        """Create or replace the active task plan for this conversation thread.

        All steps start as 'pending'. Use step IDs ('step-1', 'step-2', ...) with update_plan_step.
        """
        _ = task_plan
        if get_thread_id(config) is None:
            return ToolMessage(
                content="Error: missing or invalid thread context; task plan was not created.",
                tool_call_id=tool_call_id,
            )
        try:
            plan = create_task_plan(goal, steps)
        except PlanValidationError as exc:
            return ToolMessage(content=str(exc), tool_call_id=tool_call_id)

        return Command(
            update={
                "task_plan": plan.to_dict(),
                "messages": [
                    ToolMessage(
                        content=f"Created task plan.\n{format_task_plan(plan)}",
                        tool_call_id=tool_call_id,
                    )
                ],
            }
        )

    @tool
    def update_plan_step(
        step_id: str,
        status: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
        config: RunnableConfig,
        note: str | None = None,
        task_plan: Annotated[dict[str, Any] | None, InjectedState("task_plan")] = None,
    ) -> Command | ToolMessage:
        """Update one step's status ('pending', 'in_progress', 'completed', or 'blocked') and optional note."""
        if get_thread_id(config) is None:
            return ToolMessage(
                content="Error: missing or invalid thread context; task plan was not updated.",
                tool_call_id=tool_call_id,
            )
        current = parse_task_plan(task_plan)
        if current is None:
            return ToolMessage(
                content="Error: no active task plan exists for this thread. Call create_plan first.",
                tool_call_id=tool_call_id,
            )
        try:
            updated = update_task_plan_step(current, step_id, status, note=note)
        except PlanValidationError as exc:
            return ToolMessage(content=str(exc), tool_call_id=tool_call_id)

        norm_status = status.strip().lower()
        return Command(
            update={
                "task_plan": updated.to_dict(),
                "messages": [
                    ToolMessage(
                        content=f"Updated {step_id.strip()} to {norm_status}.\n{format_task_plan(updated)}",
                        tool_call_id=tool_call_id,
                    )
                ],
            }
        )

    @tool
    def get_plan(
        config: RunnableConfig,
        task_plan: Annotated[dict[str, Any] | None, InjectedState("task_plan")] = None,
    ) -> str:
        """Return the active task plan and step statuses for this conversation thread."""
        if get_thread_id(config) is None:
            return "Error: missing or invalid thread context; cannot inspect task plan."
        return format_task_plan(task_plan)

    @tool
    def clear_plan(
        tool_call_id: Annotated[str, InjectedToolCallId],
        config: RunnableConfig,
        task_plan: Annotated[dict[str, Any] | None, InjectedState("task_plan")] = None,
    ) -> Command | ToolMessage:
        """Clear only the active task plan for this conversation thread (keeps history and memory)."""
        if get_thread_id(config) is None:
            return ToolMessage(
                content="Error: missing or invalid thread context; task plan was not cleared.",
                tool_call_id=tool_call_id,
            )
        had_plan = parse_task_plan(task_plan) is not None
        msg = (
            "Cleared active task plan for this thread."
            if had_plan
            else "No active task plan to clear for this thread."
        )
        return Command(
            update={
                "task_plan": None,
                "messages": [ToolMessage(content=msg, tool_call_id=tool_call_id)],
            }
        )

    return [create_plan, update_plan_step, get_plan, clear_plan]
