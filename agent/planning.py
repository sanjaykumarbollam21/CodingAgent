from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import PurePosixPath, PureWindowsPath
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
MAX_STEP_DEPENDS_ON = 20
MAX_STEP_TARGET_FILES = 20
MAX_TARGET_FILE_CHARS = 260
MAX_VERIFICATION_CHARS = 200
MAX_PLAN_RISKS = 10
MAX_PLAN_ASSUMPTIONS = 10
MAX_PLAN_NOTE_ITEM_CHARS = 240
MAX_COMPLETION_CRITERIA_CHARS = 300
MAX_PLAN_FORMAT_CHARS = 6000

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


def _validate_target_file(raw: Any) -> str:
    """Validate an advisory workspace-relative target_files path (rejects absolute/traversal)."""
    if not isinstance(raw, str):
        raise PlanValidationError("Error: target_files entries must be strings.")
    if "\x00" in raw or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise PlanValidationError("Error: target_files entry contains invalid control characters.")
    cleaned = raw.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if cleaned.endswith("/"):
        raise PlanValidationError(
            f"Error: target_files entry '{raw}' must be a file path, not a directory."
        )
    if not cleaned or cleaned == ".":
        raise PlanValidationError("Error: target_files entry must be a non-empty relative file path.")
    if len(cleaned) > MAX_TARGET_FILE_CHARS:
        raise PlanValidationError(
            f"Error: target_files entry exceeds maximum allowed length ({MAX_TARGET_FILE_CHARS} chars)."
        )
    if cleaned.startswith("/") or PureWindowsPath(raw.strip()).is_absolute() or ":" in cleaned.split("/")[0]:
        raise PlanValidationError(
            f"Error: target_files entry '{raw}' must be a workspace-relative path, not absolute."
        )
    parts = PurePosixPath(cleaned).parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise PlanValidationError(
            f"Error: target_files entry '{raw}' contains invalid traversal or path segments."
        )
    return "/".join(parts)


def _parse_str_tuple(
    raw: Any,
    field_name: str,
    max_items: int,
    item_validator: Any,
) -> tuple[str, ...]:
    """Validate and deduplicate a bounded sequence of strings."""
    if raw is None:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise PlanValidationError(f"Error: {field_name} must be a list of strings.")
    if len(raw) > max_items:
        raise PlanValidationError(
            f"Error: {field_name} cannot exceed {max_items} entries."
        )
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        val = item_validator(item)
        if val not in seen:
            seen.add(val)
            out.append(val)
    return tuple(out)


def _validate_plan_dependencies(steps: Sequence[PlanStep]) -> None:
    """Validate step dependency references and reject self-links and cycles."""
    step_ids = {s.id for s in steps}
    deps_map = {s.id: s.depends_on for s in steps}

    for step in steps:
        for dep_id in step.depends_on:
            if dep_id == step.id:
                raise PlanValidationError(
                    f"Error: step '{step.id}' cannot depend on itself."
                )
            if dep_id not in step_ids:
                raise PlanValidationError(
                    f"Error: step '{step.id}' references unknown prerequisite step '{dep_id}'."
                )

    state_map: dict[str, int] = {}  # 0/absent=unvisited, 1=visiting, 2=visited

    def _dfs(sid: str) -> None:
        state_map[sid] = 1
        for dep_id in deps_map.get(sid, ()):
            st = state_map.get(dep_id, 0)
            if st == 1:
                raise PlanValidationError(
                    f"Error: circular dependency detected involving step '{dep_id}'."
                )
            if st == 0:
                _dfs(dep_id)
        state_map[sid] = 2

    for step in steps:
        if state_map.get(step.id, 0) == 0:
            _dfs(step.id)


@dataclass(frozen=True)
class PlanStep:
    """Immutable single step inside a TaskPlan."""

    id: str
    title: str
    status: PlanStatus = "pending"
    note: str = ""
    depends_on: tuple[str, ...] = ()
    target_files: tuple[str, ...] = ()
    verification: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "title": self.title,
            "status": self.status,
            "note": self.note,
        }
        if self.depends_on:
            out["depends_on"] = list(self.depends_on)
        if self.target_files:
            out["target_files"] = list(self.target_files)
        if self.verification:
            out["verification"] = self.verification
        return out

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
        depends_on = _parse_str_tuple(
            data.get("depends_on"),
            "depends_on",
            MAX_STEP_DEPENDS_ON,
            lambda x: _sanitize_text(x, "depends_on step id", 32),
        )
        target_files = _parse_str_tuple(
            data.get("target_files"),
            "target_files",
            MAX_STEP_TARGET_FILES,
            _validate_target_file,
        )
        raw_ver = data.get("verification", "")
        verification = "" if raw_ver is None else _sanitize_text(
            raw_ver, "verification", MAX_VERIFICATION_CHARS, allow_empty=True
        )
        return cls(
            id=step_id,
            title=title,
            status=status,
            note=note,
            depends_on=depends_on,
            target_files=target_files,
            verification=verification,
        )


@dataclass(frozen=True)
class TaskPlan:
    """Immutable thread-scoped task plan stored in LangGraph AgentState."""

    goal: str
    steps: tuple[PlanStep, ...]
    risks: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    verification_strategy: str = ""
    completion_criteria: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "goal": self.goal,
            "steps": [step.to_dict() for step in self.steps],
        }
        if self.risks:
            out["risks"] = list(self.risks)
        if self.assumptions:
            out["assumptions"] = list(self.assumptions)
        if self.verification_strategy:
            out["verification_strategy"] = self.verification_strategy
        if self.completion_criteria:
            out["completion_criteria"] = self.completion_criteria
        return out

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
        _validate_plan_dependencies(parsed_steps)

        risks = _parse_str_tuple(
            data.get("risks"),
            "risks",
            MAX_PLAN_RISKS,
            lambda x: _sanitize_text(x, "risk entry", MAX_PLAN_NOTE_ITEM_CHARS),
        )
        assumptions = _parse_str_tuple(
            data.get("assumptions"),
            "assumptions",
            MAX_PLAN_ASSUMPTIONS,
            lambda x: _sanitize_text(x, "assumption entry", MAX_PLAN_NOTE_ITEM_CHARS),
        )
        raw_vs = data.get("verification_strategy", "")
        verification_strategy = "" if raw_vs is None else _sanitize_text(
            raw_vs, "verification_strategy", MAX_VERIFICATION_CHARS, allow_empty=True
        )
        raw_cc = data.get("completion_criteria", "")
        completion_criteria = "" if raw_cc is None else _sanitize_text(
            raw_cc, "completion_criteria", MAX_COMPLETION_CRITERIA_CHARS, allow_empty=True
        )
        return cls(
            goal=goal,
            steps=tuple(parsed_steps),
            risks=risks,
            assumptions=assumptions,
            verification_strategy=verification_strategy,
            completion_criteria=completion_criteria,
        )


def create_task_plan(
    goal: str,
    steps: Sequence[str | Mapping[str, Any]],
    *,
    risks: Sequence[str] | None = None,
    assumptions: Sequence[str] | None = None,
    verification_strategy: str | None = None,
    completion_criteria: str | None = None,
) -> TaskPlan:
    """Create a validated TaskPlan with all steps initialized as pending."""
    clean_goal = _sanitize_text(goal, "goal", MAX_GOAL_CHARS)
    if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)):
        raise PlanValidationError("Error: steps must be a non-empty list of step titles or objects.")
    if not steps:
        raise PlanValidationError("Error: plan must include at least one step.")
    if len(steps) > MAX_PLAN_STEPS:
        raise PlanValidationError(
            f"Error: plan cannot have more than {MAX_PLAN_STEPS} steps."
        )

    plan_steps: list[PlanStep] = []
    seen_ids: set[str] = set()
    for idx, raw_item in enumerate(steps, start=1):
        if isinstance(raw_item, str):
            step = PlanStep(
                id=f"step-{idx}",
                title=_sanitize_text(raw_item, f"step {idx} title", MAX_STEP_TITLE_CHARS),
                status="pending",
                note="",
            )
        elif isinstance(raw_item, Mapping):
            raw_id = raw_item.get("id")
            step_id = (
                f"step-{idx}"
                if raw_id is None
                else _sanitize_text(raw_id, f"step {idx} id", 32)
            )
            title = _sanitize_text(raw_item.get("title"), f"step {idx} title", MAX_STEP_TITLE_CHARS)
            depends_on = _parse_str_tuple(
                raw_item.get("depends_on"),
                f"step {idx} depends_on",
                MAX_STEP_DEPENDS_ON,
                lambda x: _sanitize_text(x, "depends_on step id", 32),
            )
            target_files = _parse_str_tuple(
                raw_item.get("target_files"),
                f"step {idx} target_files",
                MAX_STEP_TARGET_FILES,
                _validate_target_file,
            )
            raw_ver = raw_item.get("verification", "")
            verification = "" if raw_ver is None else _sanitize_text(
                raw_ver, f"step {idx} verification", MAX_VERIFICATION_CHARS, allow_empty=True
            )
            step = PlanStep(
                id=step_id,
                title=title,
                status="pending",
                note="",
                depends_on=depends_on,
                target_files=target_files,
                verification=verification,
            )
        else:
            raise PlanValidationError(
                f"Error: step {idx} must be a string title or step object."
            )

        if step.id in seen_ids:
            raise PlanValidationError(f"Error: duplicate step id '{step.id}'.")
        seen_ids.add(step.id)
        plan_steps.append(step)

    clean_risks = _parse_str_tuple(
        risks,
        "risks",
        MAX_PLAN_RISKS,
        lambda x: _sanitize_text(x, "risk entry", MAX_PLAN_NOTE_ITEM_CHARS),
    )
    clean_assumptions = _parse_str_tuple(
        assumptions,
        "assumptions",
        MAX_PLAN_ASSUMPTIONS,
        lambda x: _sanitize_text(x, "assumption entry", MAX_PLAN_NOTE_ITEM_CHARS),
    )
    clean_vs = "" if verification_strategy is None else _sanitize_text(
        verification_strategy, "verification_strategy", MAX_VERIFICATION_CHARS, allow_empty=True
    )
    clean_cc = "" if completion_criteria is None else _sanitize_text(
        completion_criteria, "completion_criteria", MAX_COMPLETION_CRITERIA_CHARS, allow_empty=True
    )
    _validate_plan_dependencies(plan_steps)
    return TaskPlan(
        goal=clean_goal,
        steps=tuple(plan_steps),
        risks=clean_risks,
        assumptions=clean_assumptions,
        verification_strategy=clean_vs,
        completion_criteria=clean_cc,
    )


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

    status_by_id = {s.id: s.status for s in plan.steps}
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

        if next_status in {"in_progress", "completed"} and step.depends_on:
            incomplete = [
                dep for dep in step.depends_on if status_by_id.get(dep) != "completed"
            ]
            if incomplete:
                raise PlanValidationError(
                    f"Error: cannot mark step '{clean_id}' as '{next_status}' while "
                    f"prerequisite step(s) remain incomplete: {', '.join(incomplete)}."
                )

        if clean_note is not None:
            final_note = clean_note
        elif step.status == "blocked" and next_status != "blocked":
            final_note = ""
        else:
            final_note = step.note

        updated_steps.append(
            PlanStep(
                id=step.id,
                title=step.title,
                status=next_status,
                note=final_note,
                depends_on=step.depends_on,
                target_files=step.target_files,
                verification=step.verification,
            )
        )

    if not found:
        raise PlanValidationError(f"Error: unknown step_id '{clean_id}'.")

    return replace(plan, steps=tuple(updated_steps))


@dataclass(frozen=True)
class ExecutionStrategyProjection:
    """Deterministic, read-only execution readiness projection derived from a TaskPlan."""

    has_plan: bool
    total_steps: int
    completed_ids: tuple[str, ...]
    in_progress_ids: tuple[str, ...]
    ready_ids: tuple[str, ...]
    blocked_ids: tuple[str, ...]
    waiting_pending_ids: tuple[str, ...]
    next_action_summary: str


def project_execution_strategy(
    raw_plan: Mapping[str, Any] | TaskPlan | None,
) -> ExecutionStrategyProjection:
    """Compute a non-mutating readiness and next-action projection for a TaskPlan."""
    plan = raw_plan if isinstance(raw_plan, TaskPlan) else parse_task_plan(raw_plan)
    if plan is None or not plan.steps:
        return ExecutionStrategyProjection(
            has_plan=False,
            total_steps=0,
            completed_ids=(),
            in_progress_ids=(),
            ready_ids=(),
            blocked_ids=(),
            waiting_pending_ids=(),
            next_action_summary="No active task plan.",
        )

    completed_set = {s.id for s in plan.steps if s.status == "completed"}
    completed_ids: list[str] = []
    in_progress_ids: list[str] = []
    ready_ids: list[str] = []
    blocked_ids: list[str] = []
    waiting_pending_ids: list[str] = []
    step_by_id = {s.id: s for s in plan.steps}

    for step in plan.steps:
        if step.status == "completed":
            completed_ids.append(step.id)
        elif step.status == "in_progress":
            in_progress_ids.append(step.id)
        elif step.status == "blocked":
            blocked_ids.append(step.id)
        else:
            # pending step: ready only when every prerequisite is completed
            if all(dep in completed_set for dep in step.depends_on):
                ready_ids.append(step.id)
            else:
                waiting_pending_ids.append(step.id)

    def _step_hint(sid: str) -> str:
        st = step_by_id[sid]
        hints: list[str] = []
        if st.target_files:
            hints.append(f"advisory files: {', '.join(st.target_files[:3])}")
        if st.verification:
            hints.append(f"suggested verification: {st.verification}")
        return f" ({'; '.join(hints)})" if hints else ""

    if in_progress_ids:
        summary = f"Continue in-progress step {', '.join(in_progress_ids)}{_step_hint(in_progress_ids[0])}."
        if ready_ids:
            summary += f" Ready next: {', '.join(ready_ids)}."
    elif ready_ids:
        summary = f"Start ready step {', '.join(ready_ids)}{_step_hint(ready_ids[0])}."
    elif len(completed_ids) == len(plan.steps):
        summary = "All plan steps are completed; verify final changes and report observed results."
    elif blocked_ids and waiting_pending_ids:
        summary = (
            f"Blocked step(s): {', '.join(blocked_ids)}; "
            f"waiting on prerequisites: {', '.join(waiting_pending_ids)}. "
            "Resolve blockers or update plan status."
        )
    elif blocked_ids:
        summary = f"Blocked step(s): {', '.join(blocked_ids)}; resolve blockers or update plan status."
    else:
        summary = (
            f"Pending step(s) {', '.join(waiting_pending_ids)} are waiting on incomplete prerequisites; "
            "complete or unblock prerequisites first."
        )

    return ExecutionStrategyProjection(
        has_plan=True,
        total_steps=len(plan.steps),
        completed_ids=tuple(completed_ids),
        in_progress_ids=tuple(in_progress_ids),
        ready_ids=tuple(ready_ids),
        blocked_ids=tuple(blocked_ids),
        waiting_pending_ids=tuple(waiting_pending_ids),
        next_action_summary=summary,
    )


def format_execution_guidance(
    raw_plan: Mapping[str, Any] | TaskPlan | None,
    *,
    turn_failures: int = 0,
    turn_denials: int = 0,
    recovery_exhausted: bool = False,
) -> str:
    """Format concise step-aware execution guidance when an active TaskPlan exists."""
    proj = project_execution_strategy(raw_plan)
    if not proj.has_plan:
        return ""

    status_parts = [
        f"Ready: {', '.join(proj.ready_ids) if proj.ready_ids else 'none'}",
        f"In-progress: {', '.join(proj.in_progress_ids) if proj.in_progress_ids else 'none'}",
        f"Waiting: {', '.join(proj.waiting_pending_ids) if proj.waiting_pending_ids else 'none'}",
        f"Blocked: {', '.join(proj.blocked_ids) if proj.blocked_ids else 'none'}",
        f"Completed: {', '.join(proj.completed_ids) if proj.completed_ids else 'none'}",
    ]
    lines = [
        "Execution Strategy Guidance:",
        f"  - {' | '.join(status_parts)}",
        f"  - Next Action: {proj.next_action_summary}",
        "  - Prefer ready or in-progress steps; do not start waiting or explicitly blocked steps until their prerequisites or blockers are resolved.",
        "  - Treat target_files as advisory context (not authorization) and verification as a suggested check (not proof of passing).",
        "  - Use relevant tools (read_file, grep_search, repo_map, impact_analysis, edit_file, write_file, verify_syntax, run_pyright, run_ruff, run_pytest), update status via update_plan_step, and reassess readiness after completing prerequisites.",
    ]
    if turn_failures > 0 or turn_denials > 0 or recovery_exhausted:
        exhausted_note = " (recovery exhausted)" if recovery_exhausted else ""
        lines.append(
            f"  - Turn Failure/Denial Context: {turn_failures} tool failure(s), "
            f"{turn_denials} approval denial(s){exhausted_note}. "
            "Do not mark failed or denied steps completed and do not retry denied operations; "
            "reassess the plan or mark affected step 'blocked' via update_plan_step."
        )
    return "\n".join(lines)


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
        (
            f"Progress: {completed}/{len(plan.steps)} completed "
            f"({in_progress} in_progress, {pending} pending, {blocked} blocked)"
        ),
        "Steps:",
    ]
    for step in plan.steps:
        marker = _STATUS_MARKERS[step.status]
        line = f"  - {step.id} {marker}: {step.title}"
        meta_parts: list[str] = []
        if step.depends_on:
            meta_parts.append(f"depends_on: {', '.join(step.depends_on)}")
        if step.target_files:
            meta_parts.append(f"files: {', '.join(step.target_files)}")
        if step.verification:
            meta_parts.append(f"verify: {step.verification}")
        if meta_parts:
            line += f" [{' | '.join(meta_parts)}]"
        if step.note:
            line += f" (note: {step.note})"
        lines.append(line)
    if plan.assumptions:
        lines.append("Assumptions / Open Questions:")
        for item in plan.assumptions:
            lines.append(f"  - {item}")
    if plan.risks:
        lines.append("Risks & Compatibility:")
        for item in plan.risks:
            lines.append(f"  - {item}")
    if plan.verification_strategy:
        lines.append(f"Verification Strategy: {plan.verification_strategy}")
    if plan.completion_criteria:
        lines.append(f"Completion Criteria: {plan.completion_criteria}")

    rendered = "\n".join(lines)
    if len(rendered) > MAX_PLAN_FORMAT_CHARS:
        notice = f"\n... (plan truncated at {MAX_PLAN_FORMAT_CHARS} chars)"
        rendered = rendered[: MAX_PLAN_FORMAT_CHARS - len(notice)].rstrip() + notice
    return rendered


def create_planning_tools() -> list:
    """Create LangGraph tools that read and update thread-scoped task_plan state."""

    @tool
    def create_plan(
        goal: str,
        steps: list[str | dict[str, Any]],
        tool_call_id: Annotated[str, InjectedToolCallId],
        config: RunnableConfig,
        risks: list[str] | None = None,
        assumptions: list[str] | None = None,
        verification_strategy: str | None = None,
        completion_criteria: str | None = None,
        task_plan: Annotated[dict[str, Any] | None, InjectedState("task_plan")] = None,
    ) -> Command | ToolMessage:
        """Create or replace the active task plan for this conversation thread.

        All steps start as 'pending'. Legacy string steps receive generated IDs
        ('step-1', 'step-2', ...); structured step objects may provide custom IDs,
        'depends_on', 'target_files', and 'verification'. For complex multi-step
        tasks, optionally include 'risks', 'assumptions', 'verification_strategy',
        and 'completion_criteria'. Use step IDs with update_plan_step.
        """
        _ = task_plan
        if get_thread_id(config) is None:
            return ToolMessage(
                content="Error: missing or invalid thread context; task plan was not created.",
                tool_call_id=tool_call_id,
            )
        try:
            plan = create_task_plan(
                goal,
                steps,
                risks=risks,
                assumptions=assumptions,
                verification_strategy=verification_strategy,
                completion_criteria=completion_criteria,
            )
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
