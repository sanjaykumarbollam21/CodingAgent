"""Minimal localhost FastAPI wrapper around Skyre's non-interactive services."""

from __future__ import annotations

import argparse
import sys
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field, field_validator

from agent.persistence import PersistenceError, WorkspaceIsolationError
from agent.planning import format_task_plan
from config import AppConfig, validate_workspace_path

if TYPE_CHECKING:
    import skyre

API_HOST = "127.0.0.1"
DEFAULT_API_PORT = 8000
DEFAULT_RECURSION_LIMIT = 25
ALLOWED_LOCAL_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_STATE_CHANGING_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_UNTRUSTED_FORWARDED_HEADERS: tuple[str, ...] = ("x-forwarded-host", "forwarded")


MAX_PROMPT_CHARS = 100_000
MAX_FILE_PATH_CHARS = 1000


def _skyre():
    import skyre

    return skyre


class ErrorResponse(BaseModel):
    detail: str = Field(description="Redacted human-readable error description.")


_COMMON_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorResponse, "description": "Invalid thread_id, request parameters, or conflicting resume flags."},
    409: {"model": ErrorResponse, "description": "Workspace isolation violation or invalid thread lifecycle state."},
    503: {"model": ErrorResponse, "description": "Runtime uninitialized, persistence failure, or closed checkpointer."},
}


class HealthResponse(BaseModel):
    status: Literal["ok"]
    workspace_id: str
    workdir: str
    provider: str
    model: str


class TurnRequest(BaseModel):
    prompt: str = Field(
        min_length=1,
        max_length=MAX_PROMPT_CHARS,
        description="User prompt to execute on the thread.",
    )
    recursion_limit: int = Field(
        default=DEFAULT_RECURSION_LIMIT,
        ge=1,
        le=200,
        description="Maximum LangGraph reasoning/tool steps for this turn.",
    )

    @field_validator("prompt")
    @classmethod
    def _validate_non_blank_prompt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be empty or whitespace-only.")
        return value


class ResumeRequest(BaseModel):
    decisions: dict[str, Literal["yes", "always", "no"]] | None = Field(
        default=None,
        description="Map of pending tool call IDs to approval decisions ('yes', 'always', 'no').",
    )
    resume_interrupted_tools: bool = Field(
        default=False,
        description="Resume interrupted tool execution without approval decisions.",
    )
    recursion_limit: int = Field(
        default=DEFAULT_RECURSION_LIMIT,
        ge=1,
        le=200,
        description="Maximum LangGraph reasoning/tool steps after resuming.",
    )

    @field_validator("decisions")
    @classmethod
    def _validate_decisions(
        cls, value: dict[str, Literal["yes", "always", "no"]] | None
    ) -> dict[str, Literal["yes", "always", "no"]] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("decisions must not be an empty object.")
        for call_id in value:
            if not isinstance(call_id, str) or not call_id.strip():
                raise ValueError("decision call IDs must be non-empty strings.")
        return value


class RollbackRequest(BaseModel):
    file_path: str = Field(
        min_length=1,
        max_length=MAX_FILE_PATH_CHARS,
        description="Workspace-relative path of the file to preview or roll back.",
    )

    @field_validator("file_path")
    @classmethod
    def _validate_non_blank_file_path(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("file_path must not be empty or whitespace-only.")
        return value


class SerializedMessage(BaseModel):
    type: str
    content: str
    id: str | None = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    status: str | None = None


class TurnResponse(BaseModel):
    status: Literal["completed", "interrupted", "error"]
    thread_id: str
    messages: list[SerializedMessage]
    pending_approvals: list[dict[str, Any]]
    message_count: int
    error: str | None = None
    error_category: str | None = None


class PendingApprovalsResponse(BaseModel):
    thread_id: str
    pending_approvals: list[dict[str, Any]]


class RollbackPreviewResponse(BaseModel):
    allowed: bool
    rel_path: str
    action: str
    preview: str
    reason: str


class RollbackExecuteResponse(BaseModel):
    ok: bool
    message: str
    checkpoint_updated: bool
    warning: str | None = None


class PlanResponse(BaseModel):
    thread_id: str
    has_plan: bool
    plan: dict[str, Any] | None
    formatted: str


class ChangeRecordItem(BaseModel):
    rel_path: str
    operation: str
    before_status: str
    after_status: str
    before_size: int
    after_size: int
    tool_names: list[str]
    edit_count: int


class ChangesResponse(BaseModel):
    thread_id: str
    turn_anchor: str
    changes: list[ChangeRecordItem]
    untracked_exec_tools: list[str]
    truncated: bool
    summary: str


class ReportResponse(BaseModel):
    thread_id: str
    report: str


class ProcessDiagnosticsResponse(BaseModel):
    provider: str
    model_name: str
    workspace_display_name: str
    language_code: str
    language_name: str
    language_native: str
    tts_enabled: bool
    recursion_limit: int
    web_search_enabled: bool
    voice_configured: bool
    terminal_mode: str


class ThreadDiagnosticsResponse(BaseModel):
    has_checkpoint: bool
    message_count: int
    always_approval_count: int
    has_task_plan: bool
    plan_total_steps: int
    plan_completed_steps: int
    plan_in_progress_steps: int
    plan_pending_steps: int
    plan_blocked_steps: int
    retained_trace_events: int
    runtime_error_events: int


class TurnDiagnosticsResponse(BaseModel):
    has_turn_anchor: bool
    total_failures: int
    max_failures: int
    recovery_exhausted: bool
    identical_failure_count: int
    denied_signature_count: int
    invalid_tool_call_attempts: int
    max_invalid_repairs: int
    has_pending_repair: bool
    turn_event_count: int
    llm_call_count: int
    llm_duration_ms: float
    last_projected_messages: int | None
    last_projected_chars: int | None
    tool_call_count: int
    tool_failure_count: int
    tool_blocked_count: int
    tool_denied_count: int
    dependency_skip_count: int
    batch_abort_count: int
    tool_duration_ms: float
    error_categories: list[list[Any]]
    last_error_summary: str
    recent_events: list[dict[str, Any]]


class DiagnosticsResponse(BaseModel):
    thread_id: str
    process: ProcessDiagnosticsResponse
    thread: ThreadDiagnosticsResponse
    turn: TurnDiagnosticsResponse


class TraceResponse(BaseModel):
    thread_id: str
    current_turn_only: bool
    events: list[dict[str, Any]]


class ProgressResponse(BaseModel):
    thread_id: str
    stage: str
    status: str
    last_event_type: str | None = None
    last_tool_name: str | None = None
    pending_approval_count: int
    plan_completed_steps: int
    plan_total_steps: int
    llm_call_count: int
    tool_call_count: int
    verification_checks_run: int
    error_summary: str
    recent_stages: list[str]


class ClearThreadResponse(BaseModel):
    ok: bool
    thread_id: str
    message: str


def _redact_text(text: str, cfg: AppConfig | None = None) -> str:
    """Redact configured secrets using an explicit/active AppConfig without assuming CONFIG is set."""
    skyre = _skyre()
    active_cfg = cfg
    if active_cfg is None:
        ctx = skyre.CURRENT_RUNTIME_CONTEXT
        active_cfg = ctx.config if ctx is not None else skyre.CONFIG
    redacted = text
    if active_cfg is not None:
        for secret in active_cfg.configured_secrets():
            if secret and secret in redacted:
                redacted = redacted.replace(secret, "[REDACTED]")
    for secret in skyre._active_configured_secrets():
        if secret and secret in redacted:
            redacted = redacted.replace(secret, "[REDACTED]")
    for pattern in skyre._SECRET_VALUE_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


def _safe_detail(exc: BaseException, cfg: AppConfig | None = None) -> str:
    return _redact_text(str(exc), cfg=cfg)


def _redact_value(value: Any, cfg: AppConfig | None = None) -> Any:
    """Recursively redact secrets from JSON-serializable values."""
    if isinstance(value, str):
        return _redact_text(value, cfg=cfg)
    if isinstance(value, Mapping):
        return {str(k): _redact_value(v, cfg=cfg) for k, v in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [_redact_value(item, cfg=cfg) for item in value]
    return value


def _serialize_content(raw_content: Any, cfg: AppConfig | None = None) -> str:
    if isinstance(raw_content, str):
        return _redact_text(raw_content, cfg=cfg)
    return _redact_text(str(raw_content), cfg=cfg)


def _serialize_message(msg: BaseMessage, cfg: AppConfig | None = None) -> SerializedMessage:
    raw_id = getattr(msg, "id", None)
    raw_name = getattr(msg, "name", None)
    tool_calls: list[dict[str, Any]] | None = None
    if isinstance(msg, AIMessage) and msg.tool_calls:
        tool_calls = [
            _redact_value(dict(call), cfg=cfg)
            for call in msg.tool_calls
            if isinstance(call, Mapping)
        ]
    tool_call_id = msg.tool_call_id if isinstance(msg, ToolMessage) else None
    status = msg.status if isinstance(msg, ToolMessage) else None
    return SerializedMessage(
        type=str(getattr(msg, "type", "unknown")),
        content=_serialize_content(msg.content, cfg=cfg),
        id=str(raw_id) if raw_id is not None else None,
        name=str(raw_name) if raw_name is not None else None,
        tool_calls=tool_calls,
        tool_call_id=str(tool_call_id) if tool_call_id is not None else None,
        status=str(status) if status is not None else None,
    )


def _serialize_approvals(
    approvals: Sequence[Mapping[str, Any]],
    cfg: AppConfig | None = None,
) -> list[dict[str, Any]]:
    return [_redact_value(dict(item), cfg=cfg) for item in approvals]


def _build_config_or_400(
    thread_id: str,
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
    cfg: AppConfig | None = None,
) -> RunnableConfig:
    skyre = _skyre()
    try:
        return skyre.build_run_config(thread_id=thread_id, recursion_limit=recursion_limit)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=_safe_detail(exc, cfg=cfg)) from exc
    except WorkspaceIsolationError as exc:
        raise HTTPException(status_code=409, detail=_safe_detail(exc, cfg=cfg)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=_safe_detail(exc, cfg=cfg)) from exc


def _raise_for_service_error(exc: Exception, cfg: AppConfig | None = None) -> None:
    if isinstance(exc, (TypeError, ValueError)):
        raise HTTPException(status_code=400, detail=_safe_detail(exc, cfg=cfg)) from exc
    if isinstance(exc, WorkspaceIsolationError):
        raise HTTPException(status_code=409, detail=_safe_detail(exc, cfg=cfg)) from exc
    if isinstance(exc, (PersistenceError, RuntimeError)):
        raise HTTPException(status_code=503, detail=_safe_detail(exc, cfg=cfg)) from exc
    raise exc


def _turn_result_to_response(
    thread_id: str,
    result: skyre.TurnResult,
    cfg: AppConfig | None = None,
) -> TurnResponse:
    if result.error_category in {"no_pending_interrupt", "no_interrupted_tools"}:
        detail = _redact_text(result.error, cfg=cfg) if result.error else result.error_category
        raise HTTPException(status_code=409, detail=detail)
    if result.error_category == "persistence_error":
        detail = _redact_text(result.error, cfg=cfg) if result.error else "Persistence error."
        raise HTTPException(status_code=503, detail=detail)
    return TurnResponse(
        status=result.status,
        thread_id=thread_id,
        messages=[_serialize_message(m, cfg=cfg) for m in result.messages],
        pending_approvals=_serialize_approvals(result.pending_approvals, cfg=cfg),
        message_count=result.message_count,
        error=_redact_text(result.error, cfg=cfg) if result.error else None,
        error_category=result.error_category,
    )


def _parse_local_host_header(
    raw_host: str,
    *,
    allow_testserver: bool = False,
    expected_port: int | None = None,
) -> tuple[str, int | None] | None:
    """Parse and validate a Host header against allowed local hostnames and optional port."""
    cleaned = raw_host.strip()
    if not cleaned or any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        return None
    if any(bad in cleaned for bad in ("@", "/", "\\", "?", "#")):
        return None

    host_part: str
    port_part: int | None = None
    if cleaned.startswith("["):
        end_bracket = cleaned.find("]")
        if end_bracket <= 1:
            return None
        host_part = cleaned[1:end_bracket].lower()
        rest = cleaned[end_bracket + 1 :]
        if rest:
            if not rest.startswith(":") or not rest[1:].isdigit():
                return None
            port_part = int(rest[1:])
    else:
        if cleaned.count(":") > 1:
            return None
        if ":" in cleaned:
            raw_h, raw_p = cleaned.split(":", 1)
            if not raw_h or not raw_p.isdigit():
                return None
            host_part = raw_h.lower()
            port_part = int(raw_p)
        else:
            host_part = cleaned.lower()

    if port_part is not None and not (1 <= port_part <= 65535):
        return None
    if expected_port is not None and port_part is not None and port_part != expected_port:
        return None

    if host_part in ALLOWED_LOCAL_HOSTS:
        return host_part, port_part
    if allow_testserver and host_part == "testserver":
        return host_part, port_part
    return None


def _is_same_origin_local(
    origin: str,
    *,
    req_host: str,
    req_port: int | None,
) -> bool:
    """Verify Origin is a well-formed local HTTP(S) origin matching the request Host."""
    cleaned = origin.strip()
    if not cleaned or cleaned.lower() == "null":
        return False
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return False
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    if parsed.username or parsed.password or parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        return False
    orig_host = (parsed.hostname or "").lower()
    if orig_host not in ALLOWED_LOCAL_HOSTS and orig_host != req_host:
        return False
    try:
        orig_port = parsed.port
    except ValueError:
        return False
    if orig_host != req_host:
        return False
    if req_port is not None:
        return orig_port == req_port
    return orig_port is None


def create_app(
    *,
    workdir: str | Path | None = None,
    provider: str | None = None,
    model_name: str | None = None,
    port: int | None = None,
    manage_lifecycle: bool = False,
) -> FastAPI:
    """Create the minimal localhost FastAPI app around Skyre's runtime services.

    When ``manage_lifecycle`` is False (default for embedded/TestClient usage),
    shutting down the FastAPI app does not close the shared process runtime.
    """

    @asynccontextmanager
    async def lifespan(lifespan_app: FastAPI) -> AsyncIterator[None]:
        lifespan_app.state.startup_failed = True
        skyre = _skyre()
        if provider is not None or model_name is not None:
            skyre.configure_workspace(workdir, provider=provider, model_name=model_name)
        elif workdir is not None:
            skyre.configure_workspace(workdir)
        lifespan_app.state.startup_failed = False
        try:
            yield
        finally:
            if manage_lifecycle:
                skyre._close_active_checkpointer()

    app = FastAPI(
        title="Skyre Local API",
        version="1.0.0",
        description=(
            "Minimal localhost HTTP API for Skyre's workspace-isolated coding agent, "
            "HITL approvals, rollback, and thread inspection services."
        ),
        openapi_tags=[
            {"name": "health", "description": "Runtime and workspace readiness checks."},
            {"name": "turns", "description": "Execute and resume agent turns on a thread."},
            {"name": "approvals", "description": "Inspect pending human-in-the-loop approvals."},
            {"name": "rollback", "description": "Preview and execute safe single-file rollbacks."},
            {"name": "inspection", "description": "Read-only plan, changes, report, diagnostics, and trace views."},
            {"name": "lifecycle", "description": "Manage thread checkpoint and state lifecycle."},
        ],
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def _enforce_local_network_boundary(request: Request, call_next: Any) -> Any:
        for hdr in _UNTRUSTED_FORWARDED_HEADERS:
            if hdr in request.headers:
                return JSONResponse(
                    status_code=400,
                    content={"detail": "Untrusted forwarded host header."},
                )

        host_headers = request.headers.getlist("host")
        if len(host_headers) != 1:
            return JSONResponse(
                status_code=400,
                content={"detail": "Invalid or missing Host header."},
            )
        client_host = request.client.host if request.client is not None else None
        parsed_host = _parse_local_host_header(
            host_headers[0],
            allow_testserver=(client_host == "testclient"),
            expected_port=port,
        )
        if parsed_host is None:
            return JSONResponse(
                status_code=400,
                content={"detail": "Untrusted Host header."},
            )
        req_host, req_port = parsed_host

        is_mutating = request.method.upper() in _STATE_CHANGING_METHODS
        fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
        if fetch_site:
            allowed_sites = {"same-origin", "none"} if is_mutating else {"same-origin", "none", "same-site"}
            if fetch_site not in allowed_sites:
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Cross-site request rejected."},
                )

        origin = request.headers.get("origin")
        if origin is not None and not _is_same_origin_local(
            origin,
            req_host=req_host,
            req_port=req_port,
        ):
            return JSONResponse(
                status_code=403,
                content={"detail": "Cross-origin request rejected."},
            )

        return await call_next(request)

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["health"],
        summary="Check API and runtime health",
        responses={503: _COMMON_ERROR_RESPONSES[503]},
    )
    def health() -> HealthResponse:
        skyre = _skyre()
        try:
            with skyre._RUNTIME_LIFECYCLE_GATE.shared():
                ctx = skyre._resolve_runtime_context()
                if getattr(ctx.checkpointer, "_closed", False):
                    raise HTTPException(
                        status_code=503,
                        detail="Checkpoint database connection is closed.",
                    )
                return HealthResponse(
                    status="ok",
                    workspace_id=ctx.workspace_id,
                    workdir=str(ctx.workdir),
                    provider=ctx.config.provider,
                    model=ctx.config.model_name,
                )
        except HTTPException:
            raise
        except (WorkspaceIsolationError, PersistenceError, RuntimeError) as exc:
            raise HTTPException(status_code=503, detail=_safe_detail(exc)) from exc

    @app.post(
        "/threads/{thread_id}/turns",
        response_model=TurnResponse,
        tags=["turns"],
        summary="Run an agent turn",
        responses=_COMMON_ERROR_RESPONSES,
    )
    def run_turn(thread_id: str, body: TurnRequest) -> TurnResponse:
        skyre = _skyre()
        with skyre._RUNTIME_LIFECYCLE_GATE.shared():
            active_ctx = skyre.CURRENT_RUNTIME_CONTEXT
            cfg = active_ctx.config if active_ctx is not None else None
            config = _build_config_or_400(thread_id, body.recursion_limit, cfg=cfg)
            try:
                result = skyre.run_turn_service(body.prompt, config)
            except Exception as exc:
                _raise_for_service_error(exc, cfg=cfg)
                raise
            return _turn_result_to_response(thread_id, result, cfg=cfg)

    @app.get(
        "/threads/{thread_id}/approvals",
        response_model=PendingApprovalsResponse,
        tags=["approvals"],
        summary="Get pending HITL approvals",
        responses=_COMMON_ERROR_RESPONSES,
    )
    def get_approvals(thread_id: str) -> PendingApprovalsResponse:
        skyre = _skyre()
        with skyre._RUNTIME_LIFECYCLE_GATE.shared():
            active_ctx = skyre.CURRENT_RUNTIME_CONTEXT
            cfg = active_ctx.config if active_ctx is not None else None
            config = _build_config_or_400(thread_id, cfg=cfg)
            try:
                ctx = skyre._resolve_runtime_context()
                with skyre._THREAD_LOCK_REGISTRY.acquire(
                    ctx.workspace_id,
                    skyre.get_thread_id(config),
                ):
                    approvals = skyre.get_pending_approvals_service(config)
                    return PendingApprovalsResponse(
                        thread_id=thread_id,
                        pending_approvals=_serialize_approvals(approvals, cfg=cfg),
                    )
            except Exception as exc:
                _raise_for_service_error(exc, cfg=cfg)
                raise

    @app.post(
        "/threads/{thread_id}/resume",
        response_model=TurnResponse,
        tags=["turns"],
        summary="Resume a paused or interrupted turn",
        responses=_COMMON_ERROR_RESPONSES,
    )
    def resume_turn(thread_id: str, body: ResumeRequest) -> TurnResponse:
        if body.resume_interrupted_tools and body.decisions is not None:
            raise HTTPException(
                status_code=400,
                detail="Cannot supply approval decisions when resuming interrupted tool execution.",
            )
        skyre = _skyre()
        with skyre._RUNTIME_LIFECYCLE_GATE.shared():
            active_ctx = skyre.CURRENT_RUNTIME_CONTEXT
            cfg = active_ctx.config if active_ctx is not None else None
            config = _build_config_or_400(thread_id, body.recursion_limit, cfg=cfg)
            try:
                result = skyre.resume_turn_service(
                    config,
                    decisions=body.decisions,
                    resume_interrupted_tools=body.resume_interrupted_tools,
                )
            except Exception as exc:
                _raise_for_service_error(exc, cfg=cfg)
                raise
            return _turn_result_to_response(thread_id, result, cfg=cfg)

    @app.post(
        "/threads/{thread_id}/rollback/preview",
        response_model=RollbackPreviewResponse,
        tags=["rollback"],
        summary="Preview a file rollback",
        responses=_COMMON_ERROR_RESPONSES,
    )
    def preview_rollback(thread_id: str, body: RollbackRequest) -> RollbackPreviewResponse:
        skyre = _skyre()
        with skyre._RUNTIME_LIFECYCLE_GATE.shared():
            active_ctx = skyre.CURRENT_RUNTIME_CONTEXT
            cfg = active_ctx.config if active_ctx is not None else None
            config = _build_config_or_400(thread_id, cfg=cfg)
            try:
                plan = skyre.preview_rollback_service(config, body.file_path)
            except Exception as exc:
                _raise_for_service_error(exc, cfg=cfg)
                raise
            return RollbackPreviewResponse(
                allowed=plan.allowed,
                rel_path=plan.rel_path,
                action=plan.action,
                preview=_redact_text(plan.preview, cfg=cfg),
                reason=_redact_text(plan.reason, cfg=cfg),
            )

    @app.post(
        "/threads/{thread_id}/rollback/execute",
        response_model=RollbackExecuteResponse,
        tags=["rollback"],
        summary="Execute a file rollback",
        responses=_COMMON_ERROR_RESPONSES,
    )
    def execute_rollback(thread_id: str, body: RollbackRequest) -> RollbackExecuteResponse:
        skyre = _skyre()
        with skyre._RUNTIME_LIFECYCLE_GATE.shared():
            active_ctx = skyre.CURRENT_RUNTIME_CONTEXT
            cfg = active_ctx.config if active_ctx is not None else None
            config = _build_config_or_400(thread_id, cfg=cfg)
            try:
                outcome = skyre.execute_rollback_service(config, body.file_path)
            except Exception as exc:
                _raise_for_service_error(exc, cfg=cfg)
                raise
            return RollbackExecuteResponse(
                ok=outcome.ok,
                message=_redact_text(outcome.message, cfg=cfg),
                checkpoint_updated=outcome.checkpoint_updated,
                warning=_redact_text(outcome.warning, cfg=cfg) if outcome.warning else None,
            )

    @app.get(
        "/threads/{thread_id}/plan",
        response_model=PlanResponse,
        tags=["inspection"],
        summary="Get thread task plan",
        responses=_COMMON_ERROR_RESPONSES,
    )
    def get_plan(thread_id: str) -> PlanResponse:
        skyre = _skyre()
        with skyre._RUNTIME_LIFECYCLE_GATE.shared():
            active_ctx = skyre.CURRENT_RUNTIME_CONTEXT
            cfg = active_ctx.config if active_ctx is not None else None
            config = _build_config_or_400(thread_id, cfg=cfg)
            try:
                ctx = skyre._resolve_runtime_context()
                with skyre._THREAD_LOCK_REGISTRY.acquire(
                    ctx.workspace_id,
                    skyre.get_thread_id(config),
                ):
                    raw_plan = skyre.get_thread_plan(config)
                    redacted_plan = _redact_value(raw_plan, cfg=cfg) if raw_plan is not None else None
                    return PlanResponse(
                        thread_id=thread_id,
                        has_plan=redacted_plan is not None,
                        plan=redacted_plan,
                        formatted=_redact_text(format_task_plan(redacted_plan), cfg=cfg),
                    )
            except Exception as exc:
                _raise_for_service_error(exc, cfg=cfg)
                raise

    @app.get(
        "/threads/{thread_id}/changes",
        response_model=ChangesResponse,
        tags=["inspection"],
        summary="Get current-turn file changes",
        responses=_COMMON_ERROR_RESPONSES,
    )
    def get_changes(thread_id: str) -> ChangesResponse:
        skyre = _skyre()
        with skyre._RUNTIME_LIFECYCLE_GATE.shared():
            active_ctx = skyre.CURRENT_RUNTIME_CONTEXT
            cfg = active_ctx.config if active_ctx is not None else None
            config = _build_config_or_400(thread_id, cfg=cfg)
            try:
                ctx = skyre._resolve_runtime_context()
                with skyre._THREAD_LOCK_REGISTRY.acquire(
                    ctx.workspace_id,
                    skyre.get_thread_id(config),
                ):
                    change_state = skyre._load_turn_change_state(config)
                    summary = skyre.get_thread_changes(config)
                    return ChangesResponse(
                        thread_id=thread_id,
                        turn_anchor=change_state.turn_anchor,
                        changes=[
                            ChangeRecordItem(
                                rel_path=_redact_text(rec.rel_path, cfg=cfg),
                                operation=rec.operation,
                                before_status=rec.before_status,
                                after_status=rec.after_status,
                                before_size=rec.before_size,
                                after_size=rec.after_size,
                                tool_names=[_redact_text(t, cfg=cfg) for t in rec.tool_names],
                                edit_count=rec.edit_count,
                            )
                            for rec in change_state.changes
                        ],
                        untracked_exec_tools=[
                            _redact_text(tool_name, cfg=cfg)
                            for tool_name in change_state.untracked_exec_tools
                        ],
                        truncated=change_state.truncated,
                        summary=_redact_text(summary, cfg=cfg),
                    )
            except Exception as exc:
                _raise_for_service_error(exc, cfg=cfg)
                raise

    @app.get(
        "/threads/{thread_id}/report",
        response_model=ReportResponse,
        tags=["inspection"],
        summary="Get current-turn execution report",
        responses=_COMMON_ERROR_RESPONSES,
    )
    def get_report(thread_id: str) -> ReportResponse:
        skyre = _skyre()
        with skyre._RUNTIME_LIFECYCLE_GATE.shared():
            active_ctx = skyre.CURRENT_RUNTIME_CONTEXT
            cfg = active_ctx.config if active_ctx is not None else None
            config = _build_config_or_400(thread_id, cfg=cfg)
            try:
                ctx = skyre._resolve_runtime_context()
                with skyre._THREAD_LOCK_REGISTRY.acquire(
                    ctx.workspace_id,
                    skyre.get_thread_id(config),
                ):
                    report_text = skyre.get_thread_report(config)
                    return ReportResponse(
                        thread_id=thread_id,
                        report=_redact_text(report_text, cfg=cfg),
                    )
            except Exception as exc:
                _raise_for_service_error(exc, cfg=cfg)
                raise

    @app.get(
        "/threads/{thread_id}/diagnostics",
        response_model=DiagnosticsResponse,
        tags=["inspection"],
        summary="Get process, thread, and turn diagnostics",
        responses=_COMMON_ERROR_RESPONSES,
    )
    def get_diagnostics(thread_id: str) -> DiagnosticsResponse:
        skyre = _skyre()
        with skyre._RUNTIME_LIFECYCLE_GATE.shared():
            active_ctx = skyre.CURRENT_RUNTIME_CONTEXT
            cfg = active_ctx.config if active_ctx is not None else None
            config = _build_config_or_400(thread_id, cfg=cfg)
            try:
                ctx = skyre._resolve_runtime_context()
                with skyre._THREAD_LOCK_REGISTRY.acquire(
                    ctx.workspace_id,
                    skyre.get_thread_id(config),
                ):
                    diag = skyre.get_thread_diagnostics(config)
                    return DiagnosticsResponse(
                        thread_id=thread_id,
                        process=ProcessDiagnosticsResponse(
                            provider=_redact_text(diag.process.provider, cfg=cfg),
                            model_name=_redact_text(diag.process.model_name, cfg=cfg),
                            workspace_display_name=_redact_text(
                                diag.process.workspace_display_name, cfg=cfg
                            ),
                            language_code=diag.process.language_code,
                            language_name=diag.process.language_name,
                            language_native=diag.process.language_native,
                            tts_enabled=diag.process.tts_enabled,
                            recursion_limit=diag.process.recursion_limit,
                            web_search_enabled=diag.process.web_search_enabled,
                            voice_configured=diag.process.voice_configured,
                            terminal_mode=_redact_text(diag.process.terminal_mode, cfg=cfg),
                        ),
                        thread=ThreadDiagnosticsResponse(
                            has_checkpoint=diag.thread.has_checkpoint,
                            message_count=diag.thread.message_count,
                            always_approval_count=diag.thread.always_approval_count,
                            has_task_plan=diag.thread.has_task_plan,
                            plan_total_steps=diag.thread.plan_total_steps,
                            plan_completed_steps=diag.thread.plan_completed_steps,
                            plan_in_progress_steps=diag.thread.plan_in_progress_steps,
                            plan_pending_steps=diag.thread.plan_pending_steps,
                            plan_blocked_steps=diag.thread.plan_blocked_steps,
                            retained_trace_events=diag.thread.retained_trace_events,
                            runtime_error_events=diag.thread.runtime_error_events,
                        ),
                        turn=TurnDiagnosticsResponse(
                            has_turn_anchor=diag.turn.has_turn_anchor,
                            total_failures=diag.turn.total_failures,
                            max_failures=diag.turn.max_failures,
                            recovery_exhausted=diag.turn.recovery_exhausted,
                            identical_failure_count=diag.turn.identical_failure_count,
                            denied_signature_count=diag.turn.denied_signature_count,
                            invalid_tool_call_attempts=diag.turn.invalid_tool_call_attempts,
                            max_invalid_repairs=diag.turn.max_invalid_repairs,
                            has_pending_repair=diag.turn.has_pending_repair,
                            turn_event_count=diag.turn.turn_event_count,
                            llm_call_count=diag.turn.llm_call_count,
                            llm_duration_ms=diag.turn.llm_duration_ms,
                            last_projected_messages=diag.turn.last_projected_messages,
                            last_projected_chars=diag.turn.last_projected_chars,
                            tool_call_count=diag.turn.tool_call_count,
                            tool_failure_count=diag.turn.tool_failure_count,
                            tool_blocked_count=diag.turn.tool_blocked_count,
                            tool_denied_count=diag.turn.tool_denied_count,
                            dependency_skip_count=diag.turn.dependency_skip_count,
                            batch_abort_count=diag.turn.batch_abort_count,
                            tool_duration_ms=diag.turn.tool_duration_ms,
                            error_categories=[
                                [_redact_text(str(cat), cfg=cfg), count]
                                for cat, count in diag.turn.error_categories
                            ],
                            last_error_summary=_redact_text(diag.turn.last_error_summary, cfg=cfg),
                            recent_events=[
                                _redact_value(ev.to_dict(), cfg=cfg)
                                for ev in diag.turn.recent_events
                            ],
                        ),
                    )
            except Exception as exc:
                _raise_for_service_error(exc, cfg=cfg)
                raise

    @app.get(
        "/threads/{thread_id}/trace",
        response_model=TraceResponse,
        tags=["inspection"],
        summary="Get execution trace events",
        responses=_COMMON_ERROR_RESPONSES,
    )
    def get_trace(thread_id: str, current_turn_only: bool = True) -> TraceResponse:
        skyre = _skyre()
        with skyre._RUNTIME_LIFECYCLE_GATE.shared():
            active_ctx = skyre.CURRENT_RUNTIME_CONTEXT
            cfg = active_ctx.config if active_ctx is not None else None
            config = _build_config_or_400(thread_id, cfg=cfg)
            try:
                ctx = skyre._resolve_runtime_context()
                with skyre._THREAD_LOCK_REGISTRY.acquire(
                    ctx.workspace_id,
                    skyre.get_thread_id(config),
                ):
                    events = skyre.get_thread_trace(config, current_turn_only=current_turn_only)
                    return TraceResponse(
                        thread_id=thread_id,
                        current_turn_only=current_turn_only,
                        events=_redact_value(events, cfg=cfg),
                    )
            except Exception as exc:
                _raise_for_service_error(exc, cfg=cfg)
                raise

    @app.get(
        "/threads/{thread_id}/progress",
        response_model=ProgressResponse,
        tags=["inspection"],
        summary="Get current operation progress",
        responses=_COMMON_ERROR_RESPONSES,
    )
    def get_progress(thread_id: str) -> ProgressResponse:
        skyre = _skyre()
        with skyre._RUNTIME_LIFECYCLE_GATE.shared():
            active_ctx = skyre.CURRENT_RUNTIME_CONTEXT
            cfg = active_ctx.config if active_ctx is not None else None
            config = _build_config_or_400(thread_id, cfg=cfg)
            try:
                prog = skyre.get_thread_progress(config)
                return ProgressResponse(
                    thread_id=thread_id,
                    stage=prog.stage,
                    status=prog.status,
                    last_event_type=prog.last_event_type,
                    last_tool_name=prog.last_tool_name,
                    pending_approval_count=prog.pending_approval_count,
                    plan_completed_steps=prog.plan_completed_steps,
                    plan_total_steps=prog.plan_total_steps,
                    llm_call_count=prog.llm_call_count,
                    tool_call_count=prog.tool_call_count,
                    verification_checks_run=prog.verification_checks_run,
                    error_summary=_redact_text(prog.error_summary, cfg=cfg),
                    recent_stages=list(prog.recent_stages),
                )
            except Exception as exc:
                _raise_for_service_error(exc, cfg=cfg)
                raise

    @app.post(
        "/threads/{thread_id}/clear",
        response_model=ClearThreadResponse,
        tags=["lifecycle"],
        summary="Clear thread conversation and plan",
        responses=_COMMON_ERROR_RESPONSES,
    )
    def clear_thread(thread_id: str) -> ClearThreadResponse:
        skyre = _skyre()
        with skyre._RUNTIME_LIFECYCLE_GATE.shared():
            active_ctx = skyre.CURRENT_RUNTIME_CONTEXT
            cfg = active_ctx.config if active_ctx is not None else None
            config = _build_config_or_400(thread_id, cfg=cfg)
            try:
                outcome = skyre.clear_thread_service(config)
            except Exception as exc:
                _raise_for_service_error(exc, cfg=cfg)
                raise
            return ClearThreadResponse(
                ok=outcome.ok,
                thread_id=outcome.thread_id,
                message=_redact_text(outcome.message, cfg=cfg),
            )

    return app


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="skyre-api",
        description="Minimal localhost HTTP API for Skyre (127.0.0.1, single worker).",
    )
    parser.add_argument("--workdir", default=None, help="Existing workspace directory path.")
    parser.add_argument("--port", type=int, default=DEFAULT_API_PORT, help="Localhost port.")
    parser.add_argument(
        "--provider",
        default=None,
        help="Optional AI provider override (gemini, openai, openrouter, anthropic).",
    )
    parser.add_argument("--model", default=None, help="Optional model name override.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not (1 <= args.port <= 65535):
        parser.error("--port must be between 1 and 65535.")

    validated_workdir: Path | None = None
    if args.workdir is not None:
        try:
            validated_workdir = validate_workspace_path(args.workdir)
        except (TypeError, ValueError) as exc:
            print(f"Startup error: invalid --workdir: {_redact_text(str(exc))}", file=sys.stderr)
            return 2

    app = create_app(
        workdir=validated_workdir,
        provider=args.provider,
        model_name=args.model,
        port=args.port,
        manage_lifecycle=True,
    )
    try:
        uvicorn.run(app, host=API_HOST, port=args.port, workers=1)
    except OSError as exc:
        print(
            f"Startup error: unable to bind to {API_HOST}:{args.port} ({_redact_text(str(exc))}). "
            "Stop the conflicting process or choose another --port.",
            file=sys.stderr,
        )
        return 1
    except (ValueError, RuntimeError, PersistenceError, WorkspaceIsolationError) as exc:
        print(f"Startup error: {_redact_text(str(exc))}", file=sys.stderr)
        return 1
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        if code != 0:
            if getattr(app.state, "startup_failed", False):
                print(
                    "Startup error: API server failed during application startup.",
                    file=sys.stderr,
                )
            else:
                print(
                    f"Startup error: API server failed to start on {API_HOST}:{args.port}. "
                    "Check whether the port is already in use and verify .env configuration.",
                    file=sys.stderr,
                )
            return code
        return 0
    if getattr(app.state, "startup_failed", False):
        print(
            "Startup error: API server failed during application startup.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
