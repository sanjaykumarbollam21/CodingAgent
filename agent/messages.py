from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    ChatMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

# Approximate character-based prompt budget constants (conservative offline
# alternative to an exact Gemini tokenizer).
DEFAULT_MAX_PROMPT_CHARS = 120000
DEFAULT_SAFETY_MARGIN_CHARS = 8000
DEFAULT_MAX_RETAINED_TURNS = 12
DEFAULT_COMPACT_TOOL_CHARS = 6000
DEFAULT_MAX_CURRENT_TOOL_CHARS = 24000
MESSAGE_FRAMING_OVERHEAD_CHARS = 64
_MIN_COMPACT_BODY_CHARS = 80

_IMPORTANT_LINE_MARKERS: tuple[str, ...] = (
    "error:",
    "error [",
    "exception",
    "traceback",
    "failed",
    "assertionerror",
    "the user said no",
    "exit code",
    "timed out",
    "denied",
    "warning:",
    "partial (",
    "partial scan",
    "truncated",
    "result budget notice",
    "confirmed_import",
    "ambiguous_import",
    "diagnostics",
    "violations",
    "passed",
    "modified",
    "created",
    "rolled back",
)

_DEDUP_READONLY_TOOLS: frozenset[str] = frozenset(
    {
        "read_file",
        "glob_search",
        "grep_search",
        "project_overview",
        "python_outline",
        "repo_map",
        "import_graph",
        "symbol_search",
        "symbol_references",
        "impact_analysis",
        "git_status",
        "git_diff",
        "git_log",
    }
)


class PromptBudgetError(ValueError):
    """Raised when the system prompt or indispensable current turn cannot fit in budget."""


class UnsupportedMessageContentError(PromptBudgetError):
    """Raised when a message contains non-portable content that cannot be projected."""


_PORTABLE_TOOL_CALL_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
_STRIPPABLE_PROVIDER_BLOCK_TYPES: frozenset[str] = frozenset(
    {"thinking", "redacted_thinking", "reasoning"}
)


def _normalize_portable_content(
    content: Any,
    *,
    represented_tool_call_ids: set[str] | None = None,
) -> str | list[str | dict[str, Any]]:
    """Normalize message content to portable text/image_url blocks or reject unsupported blocks."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out: list[str | dict[str, Any]] = []
        for item in content:
            if isinstance(item, str):
                out.append(item)
                continue
            if isinstance(item, Mapping):
                block_type = str(item.get("type") or "").strip().lower()
                if block_type == "text" and isinstance(item.get("text"), str):
                    out.append({"type": "text", "text": item["text"]})
                    continue
                if block_type == "image_url":
                    img = item.get("image_url")
                    if isinstance(img, str) and img.strip():
                        out.append({"type": "image_url", "image_url": img})
                        continue
                    if isinstance(img, Mapping) and isinstance(img.get("url"), str) and img["url"].strip():
                        out.append({"type": "image_url", "image_url": dict(img)})
                        continue
                if block_type == "tool_use":
                    block_id = str(item.get("id") or "").strip()
                    if (
                        represented_tool_call_ids is not None
                        and block_id
                        and block_id in represented_tool_call_ids
                    ):
                        continue
                    raise UnsupportedMessageContentError(
                        "Unrepresented 'tool_use' content block cannot be projected safely."
                    )
                if block_type in _STRIPPABLE_PROVIDER_BLOCK_TYPES:
                    continue
                raise UnsupportedMessageContentError(
                    f"Unsupported message content block type '{block_type or '<unknown>'}' "
                    "cannot be projected safely."
                )
            raise UnsupportedMessageContentError(
                f"Unsupported message content item of type '{type(item).__name__}' "
                "cannot be projected safely."
            )
        if all(
            isinstance(part, str) or (isinstance(part, dict) and part.get("type") == "text")
            for part in out
        ):
            return "\n".join(
                part if isinstance(part, str) else str(part["text"]) for part in out
            )
        return out
    raise UnsupportedMessageContentError(
        f"Unsupported message content type '{type(content).__name__}' cannot be projected safely."
    )


def _portable_tool_call_id(raw_id: str, used_ids: set[str]) -> str:
    """Return a portable <=40-char alphanumeric/underscore/dash tool_call_id."""
    cleaned = raw_id.strip()
    if _PORTABLE_TOOL_CALL_ID_RE.fullmatch(cleaned) and cleaned not in used_ids:
        used_ids.add(cleaned)
        return cleaned
    seed = cleaned
    for attempt in range(100):
        suffix = f":{attempt}" if attempt else ""
        digest = hashlib.sha256(f"{seed}{suffix}".encode()).hexdigest()[:16]
        candidate = f"tc_{digest}"
        if candidate not in used_ids:
            used_ids.add(candidate)
            return candidate
    raise PromptBudgetError("Failed to allocate unique portable tool_call_id.")


def _project_portable_other_message(msg: BaseMessage) -> BaseMessage:
    """Normalize standard non-AI/non-Tool messages or reject unsupported message types."""
    if isinstance(msg, (HumanMessage, ChatMessage, SystemMessage)):
        return msg.model_copy(
            update={
                "content": _normalize_portable_content(msg.content),
                "additional_kwargs": {},
                "response_metadata": {},
            }
        )
    raise UnsupportedMessageContentError(
        f"Unsupported message type '{type(msg).__name__}' cannot be projected safely."
    )


def _project_portable_group(group: MessageGroup, used_ids: set[str]) -> list[BaseMessage]:
    """Return portable copies of messages in a group without mutating checkpoint objects."""
    if not group.messages:
        return []
    first = group.messages[0]
    if isinstance(first, HumanMessage):
        return [_project_portable_other_message(first)]

    if isinstance(first, AIMessage):
        raw_calls = getattr(first, "tool_calls", None) or []
        id_map: dict[str, str] = {}
        portable_calls: list[dict[str, Any]] = []
        for call in raw_calls:
            if not isinstance(call, Mapping):
                continue
            orig_id = str(call.get("id") or "").strip()
            if not orig_id:
                raise PromptBudgetError("AIMessage tool call is missing a non-empty id.")
            if orig_id in id_map:
                raise PromptBudgetError(f"Duplicate tool_call_id '{orig_id}' within AIMessage.")
            new_id = _portable_tool_call_id(orig_id, used_ids)
            id_map[orig_id] = new_id
            portable_calls.append(
                {
                    "id": new_id,
                    "name": str(call.get("name") or ""),
                    "args": dict(call.get("args") or {})
                    if isinstance(call.get("args"), Mapping)
                    else {},
                    "type": "tool_call",
                }
            )
        ai_content = _normalize_portable_content(
            first.content,
            represented_tool_call_ids=set(id_map.keys()),
        )
        ai_copy = AIMessage(
            content=ai_content,
            tool_calls=portable_calls,
            id=first.id,
            name=first.name,
        )
        out: list[BaseMessage] = [ai_copy]
        for msg in group.messages[1:]:
            if isinstance(msg, ToolMessage):
                orig_tid = str(getattr(msg, "tool_call_id", "") or "").strip()
                mapped_tid = id_map.get(orig_tid, orig_tid)
                out.append(
                    msg.model_copy(
                        update={
                            "tool_call_id": mapped_tid,
                            "content": _normalize_portable_content(msg.content),
                            "additional_kwargs": {},
                            "response_metadata": {},
                        }
                    )
                )
            else:
                out.append(_project_portable_other_message(msg))
        return out

    return [_project_portable_other_message(msg) for msg in group.messages]


@dataclass(frozen=True)
class MessageGroup:
    """Indivisible logical message unit (e.g., HumanMessage or AIMessage+ToolMessages)."""

    messages: tuple[BaseMessage, ...]
    is_human: bool = False


@dataclass(frozen=True)
class ConversationTurn:
    """One complete user turn starting at a HumanMessage."""

    groups: tuple[MessageGroup, ...]

    def all_messages(self) -> list[BaseMessage]:
        out: list[BaseMessage] = []
        for group in self.groups:
            out.extend(group.messages)
        return out


def _extract_content_text(content: Any) -> str:
    """Convert string, list-of-blocks, or unexpected message content safely to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                text_val = item.get("text")
                if isinstance(text_val, str):
                    parts.append(text_val)
                else:
                    parts.append(json.dumps(item, sort_keys=True, separators=(",", ":"), default=str))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if content is None:
        return ""
    if isinstance(content, Mapping):
        return json.dumps(content, sort_keys=True, separators=(",", ":"), default=str)
    return str(content)


def estimate_message_chars(message: BaseMessage) -> int:
    """Deterministically estimate prompt character size including content, tool calls, and framing."""
    content_text = _extract_content_text(getattr(message, "content", ""))
    total = len(content_text) + MESSAGE_FRAMING_OVERHEAD_CHARS

    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        try:
            serialized = json.dumps(
                tool_calls,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                default=str,
            )
        except (TypeError, ValueError, OverflowError, RecursionError):
            serialized = str(tool_calls)
        total += len(serialized)

    name = getattr(message, "name", None)
    if isinstance(name, str) and name:
        total += len(name)

    tool_call_id = getattr(message, "tool_call_id", None)
    if isinstance(tool_call_id, str) and tool_call_id:
        total += len(tool_call_id)

    return total


def _extract_valid_tool_call_ids(message: AIMessage) -> list[str] | None:
    """Return ordered unique tool_call_ids if valid, or None if malformed/duplicate."""
    raw_calls = getattr(message, "tool_calls", None)
    if not isinstance(raw_calls, list) or not raw_calls:
        return None
    ids: list[str] = []
    seen: set[str] = set()
    for call in raw_calls:
        if not isinstance(call, Mapping):
            return None
        raw_id = call.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            return None
        cid = raw_id.strip()
        if cid in seen:
            return None
        seen.add(cid)
        ids.append(cid)
    return ids


def group_messages_into_turns(messages: Sequence[BaseMessage]) -> list[ConversationTurn]:
    """Group conversation messages into validated HumanMessage-anchored turns.

    Preserves complete AI tool-call + ToolMessage groups, strips orphan
    ToolMessages and historical incomplete/malformed tool-call groups, and allows a
    well-formed incomplete active tool-call group only at the tail of the latest turn.
    """
    n = len(messages)
    turns: list[list[MessageGroup]] = []
    current_groups: list[MessageGroup] | None = None

    i = 0
    while i < n:
        msg = messages[i]

        if isinstance(msg, HumanMessage):
            if current_groups is not None:
                turns.append(current_groups)
            current_groups = [MessageGroup(messages=(msg,), is_human=True)]
            i += 1
            continue

        if isinstance(msg, ToolMessage):
            # Orphan ToolMessage outside a preceding AIMessage tool-call group.
            i += 1
            continue

        if isinstance(msg, SystemMessage):
            # Dynamic system prompt is prepended explicitly at index 0.
            i += 1
            continue

        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            expected_ids = _extract_valid_tool_call_ids(msg)
            j = i + 1
            matched: dict[str, ToolMessage] = {}
            while j < n and isinstance(messages[j], ToolMessage):
                tmsg = messages[j]
                assert isinstance(tmsg, ToolMessage)
                tid = str(getattr(tmsg, "tool_call_id", "") or "").strip()
                if (
                    expected_ids is not None
                    and tid in expected_ids
                    and tid not in matched
                ):
                    matched[tid] = tmsg
                j += 1

            is_at_tail = j == n
            is_complete = expected_ids is not None and len(matched) == len(expected_ids)
            can_keep = current_groups is not None and expected_ids is not None and (
                is_complete or (is_at_tail and len(matched) == 0)
            )
            if can_keep and current_groups is not None and expected_ids is not None:
                ordered_results = [matched[cid] for cid in expected_ids if cid in matched]
                current_groups.append(
                    MessageGroup(messages=(msg, *ordered_results), is_human=False)
                )
            i = j
            continue

        # Plain AIMessage or other non-tool message inside an active turn.
        if current_groups is not None:
            current_groups.append(MessageGroup(messages=(msg,), is_human=False))
        i += 1

    if current_groups is not None:
        turns.append(current_groups)

    return [ConversationTurn(groups=tuple(groups)) for groups in turns]


def compact_tool_message(
    message: ToolMessage,
    max_chars: int,
    redact_fn: Callable[[str], str] | None = None,
) -> ToolMessage:
    """Return a new ToolMessage with bounded content, never mutating the original."""
    if max_chars < 1:
        raise PromptBudgetError("compact_tool_message max_chars must be >= 1.")

    raw_text = _extract_content_text(message.content)
    if redact_fn is not None:
        raw_text = redact_fn(raw_text)

    if len(raw_text) <= max_chars:
        if raw_text == message.content:
            return message
        return message.model_copy(update={"content": raw_text})

    marker = (
        f"\n... [compacted from {len(raw_text)} chars for model context; "
        "full output remains in thread history] ...\n"
    )
    if len(marker) + 16 > max_chars:
        short_marker = "\n... [compacted; full in history] ...\n"
        marker = short_marker if len(short_marker) + 10 <= max_chars else "..."

    available = max_chars - len(marker)
    if available <= 0:
        compacted = raw_text[:max_chars]
        return message.model_copy(update={"content": compacted})

    important_lines: list[str] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        lowered = stripped.lower()
        if (
            stripped
            and any(tok in lowered for tok in _IMPORTANT_LINE_MARKERS)
            and stripped not in important_lines
        ):
            important_lines.append(stripped[:160])
        if len(important_lines) >= 5:
            break

    status_block = ""
    kept_status: list[str] = []
    if important_lines:
        max_status_len = min(available - 20, max(64, available // 2))
        for sline in important_lines:
            candidate_lines = kept_status + [sline]
            candidate_status = "\n[Key status/errors: " + " | ".join(candidate_lines) + "]"
            if len(candidate_status) <= max_status_len:
                kept_status.append(sline)
            elif not kept_status and max_status_len > 30:
                room = max_status_len - len("\n[Key status/errors: ]") - 3
                if room > 10:
                    kept_status.append(sline[:room].rstrip() + "...")
                break
            else:
                break
        if kept_status:
            status_block = "\n[Key status/errors: " + " | ".join(kept_status) + "]"

    body_budget = available - len(status_block)
    head_len = max(1, (body_budget * 3) // 5)
    tail_len = max(0, body_budget - head_len)

    head = raw_text[:head_len]
    tail = raw_text[-tail_len:] if tail_len > 0 else ""

    # Avoid duplicating key status line if it is already captured in head/tail.
    if status_block:
        shown_snippet = head + tail
        if all(line in shown_snippet for line in kept_status):
            status_block = ""
            body_budget = available
            head_len = max(1, (body_budget * 3) // 5)
            tail_len = max(0, body_budget - head_len)
            head = raw_text[:head_len]
            tail = raw_text[-tail_len:] if tail_len > 0 else ""

    compacted = f"{head}{marker}{tail}{status_block}"
    if len(compacted) > max_chars:
        compacted = compacted[:max_chars]
    return message.model_copy(update={"content": compacted})


def _compact_turn_tool_messages(
    turn: ConversationTurn,
    max_tool_chars: int,
    *,
    redact_fn: Callable[[str], str] | None = None,
) -> ConversationTurn:
    """Return a copy of turn with ToolMessages exceeding max_tool_chars compacted."""
    new_groups: list[MessageGroup] = []
    for group in turn.groups:
        new_msgs: list[BaseMessage] = []
        for msg in group.messages:
            if isinstance(msg, ToolMessage):
                text = _extract_content_text(msg.content)
                if len(text) > max_tool_chars or redact_fn is not None:
                    new_msgs.append(compact_tool_message(msg, max_tool_chars, redact_fn=redact_fn))
                else:
                    new_msgs.append(msg)
            else:
                new_msgs.append(msg)
        new_groups.append(MessageGroup(messages=tuple(new_msgs), is_human=group.is_human))
    return ConversationTurn(groups=tuple(new_groups))


def _fit_current_turn(
    turn: ConversationTurn,
    history_budget: int,
    max_current_tool_chars: int,
    compact_tool_chars: int,
    *,
    redact_fn: Callable[[str], str] | None = None,
) -> ConversationTurn:
    """Ensure the current turn respects max_current_tool_chars and fits within history_budget."""
    # Step 1: enforce max_current_tool_chars ceiling across current-turn ToolMessages.
    bounded_turn = _compact_turn_tool_messages(
        turn, max_current_tool_chars, redact_fn=redact_fn
    )
    msgs = bounded_turn.all_messages()
    total = sum(estimate_message_chars(m) for m in msgs)
    if total <= history_budget:
        return bounded_turn

    # Step 2: compact earlier ToolMessages first (keeping newest ToolMessage verbatim longest),
    # then the newest ToolMessage if needed to respect history_budget.
    tool_positions: list[tuple[int, int]] = [
        (g_idx, m_idx)
        for g_idx, grp in enumerate(bounded_turn.groups)
        for m_idx, msg in enumerate(grp.messages)
        if isinstance(msg, ToolMessage)
    ]

    mutable_groups: list[list[BaseMessage]] = [list(g.messages) for g in bounded_turn.groups]
    is_human_flags = [g.is_human for g in bounded_turn.groups]

    # First pass: compact older current-turn ToolMessages to min(compact_tool_chars, max_current_tool_chars)
    earlier_cap = min(compact_tool_chars, max_current_tool_chars)
    for g_idx, m_idx in tool_positions[:-1]:
        tmsg = mutable_groups[g_idx][m_idx]
        assert isinstance(tmsg, ToolMessage)
        mutable_groups[g_idx][m_idx] = compact_tool_message(
            tmsg, earlier_cap, redact_fn=redact_fn
        )
        total = sum(estimate_message_chars(m) for grp in mutable_groups for m in grp)
        if total <= history_budget:
            return ConversationTurn(
                groups=tuple(
                    MessageGroup(messages=tuple(grp), is_human=flag)
                    for grp, flag in zip(mutable_groups, is_human_flags)
                )
            )

    # Second pass: shrink earlier ToolMessages progressively down to at least
    # _MIN_COMPACT_BODY_CHARS before touching the newest ToolMessage, then shrink
    # the newest ToolMessage to remaining room if needed.
    shrink_order = tool_positions[:-1] + (tool_positions[-1:] if tool_positions else [])
    for idx_pos, (g_idx, m_idx) in enumerate(shrink_order):
        tmsg = mutable_groups[g_idx][m_idx]
        assert isinstance(tmsg, ToolMessage)
        cur_text_len = len(_extract_content_text(tmsg.content))
        cur_msg_chars = estimate_message_chars(tmsg)
        other_chars = total - cur_msg_chars
        overhead = cur_msg_chars - cur_text_len
        max_body = history_budget - other_chars - overhead
        is_last = idx_pos == len(shrink_order) - 1
        floor = 20 if is_last else _MIN_COMPACT_BODY_CHARS
        target_cap = max(floor, min(cur_text_len, max_body)) if max_body >= 20 else (
            min(cur_text_len, _MIN_COMPACT_BODY_CHARS) if not is_last else max_body
        )
        if target_cap >= 20 and target_cap < cur_text_len:
            mutable_groups[g_idx][m_idx] = compact_tool_message(
                tmsg, target_cap, redact_fn=redact_fn
            )
            total = sum(estimate_message_chars(m) for grp in mutable_groups for m in grp)
            if total <= history_budget:
                break

    if total > history_budget:
        raise PromptBudgetError(
            "Error: current user turn and system prompt exceed the configured prompt "
            f"budget ({history_budget} remaining chars) even after compacting tool outputs. "
            "Start a fresh request with /clear or shorten the prompt."
        )

    return ConversationTurn(
        groups=tuple(
            MessageGroup(messages=tuple(grp), is_human=flag)
            for grp, flag in zip(mutable_groups, is_human_flags)
        )
    )


def build_model_messages(
    system_message: SystemMessage,
    messages: Sequence[BaseMessage],
    *,
    max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS,
    safety_margin_chars: int = DEFAULT_SAFETY_MARGIN_CHARS,
    max_retained_turns: int = DEFAULT_MAX_RETAINED_TURNS,
    compact_tool_chars: int = DEFAULT_COMPACT_TOOL_CHARS,
    max_current_tool_chars: int = DEFAULT_MAX_CURRENT_TOOL_CHARS,
    redact_fn: Callable[[str], str] | None = None,
) -> list[BaseMessage]:
    """Construct a deterministic, bounded, model-only message projection.

    Never mutates or drops messages from the caller's checkpointed list.
    """
    if max_prompt_chars < 1:
        raise PromptBudgetError("Error: max_prompt_chars must be >= 1.")
    if safety_margin_chars < 0:
        raise PromptBudgetError("Error: safety_margin_chars must be >= 0.")
    if max_retained_turns < 1:
        raise PromptBudgetError("Error: max_retained_turns must be >= 1.")
    if compact_tool_chars < 1 or max_current_tool_chars < 1:
        raise PromptBudgetError("Error: tool compaction limits must be >= 1.")

    available_total = max_prompt_chars - safety_margin_chars
    if available_total <= 0:
        raise PromptBudgetError(
            "Error: prompt safety_margin_chars leaves no remaining space within max_prompt_chars."
        )

    sys_chars = estimate_message_chars(system_message)
    history_budget = available_total - sys_chars
    if history_budget < 0:
        raise PromptBudgetError(
            "Error: system prompt size exceeds the available prompt budget "
            f"({sys_chars} chars > {available_total} available)."
        )

    turns = group_messages_into_turns(messages)
    if not turns:
        return [system_message]

    prior_turns = turns[:-1]
    current_turn = _fit_current_turn(
        turns[-1],
        history_budget,
        max_current_tool_chars,
        compact_tool_chars,
        redact_fn=redact_fn,
    )

    # Identify latest occurrences of identical large read-only tool outputs
    # across the conversation so superseded older ToolMessages can be compacted to pointers.
    def _call_dedup_key(tmsg: ToolMessage) -> tuple[str, str] | None:
        tname = str(getattr(tmsg, "name", "") or "").strip()
        if tname not in _DEDUP_READONLY_TOOLS:
            return None
        body = _extract_content_text(tmsg.content)
        if redact_fn is not None:
            body = redact_fn(body)
        if len(body) > 250:
            return ("body", f"{tname}:{body}")
        return None

    seen_latest_keys: set[tuple[str, str]] = set()
    for group in current_turn.groups:
        if group.messages and isinstance(group.messages[0], AIMessage):
            for msg in group.messages[1:]:
                if isinstance(msg, ToolMessage):
                    dkey = _call_dedup_key(msg)
                    if dkey is not None:
                        seen_latest_keys.add(dkey)

    current_msgs = current_turn.all_messages()
    used_chars = sum(estimate_message_chars(m) for m in current_msgs)

    def _dedup_and_compact_prior_turn(
        turn: ConversationTurn,
        tool_cap: int,
    ) -> tuple[ConversationTurn, list[tuple[str, str]]]:
        new_groups: list[MessageGroup] = []
        added_keys: list[tuple[str, str]] = []
        for group in turn.groups:
            if group.messages and isinstance(group.messages[0], AIMessage):
                ai_msg = group.messages[0]
                new_msgs: list[BaseMessage] = [ai_msg]
                for msg in group.messages[1:]:
                    if isinstance(msg, ToolMessage):
                        dkey = _call_dedup_key(msg)
                        if dkey is not None and dkey in seen_latest_keys:
                            raw_len = len(_extract_content_text(msg.content))
                            tname = str(getattr(msg, "name", "") or "tool")
                            pointer = (
                                f"[Compacted duplicate {tname} output ({raw_len} chars); "
                                "superseded by newer result later in conversation]"
                            )
                            if len(pointer) > tool_cap:
                                pointer = pointer[:tool_cap]
                            new_msgs.append(msg.model_copy(update={"content": pointer}))
                        else:
                            if dkey is not None:
                                added_keys.append(dkey)
                            text = _extract_content_text(msg.content)
                            if len(text) > tool_cap or redact_fn is not None:
                                new_msgs.append(
                                    compact_tool_message(msg, tool_cap, redact_fn=redact_fn)
                                )
                            else:
                                new_msgs.append(msg)
                    else:
                        new_msgs.append(msg)
                new_groups.append(MessageGroup(messages=tuple(new_msgs), is_human=group.is_human))
            else:
                new_groups.append(group)
        return ConversationTurn(groups=tuple(new_groups)), added_keys

    max_prior_count = max(0, max_retained_turns - 1)
    retained_prior: list[ConversationTurn] = []
    tight_tool_cap = min(compact_tool_chars, 1200)
    for turn in reversed(prior_turns):
        if len(retained_prior) >= max_prior_count:
            break
        compacted_prior, added_keys = _dedup_and_compact_prior_turn(turn, compact_tool_chars)
        turn_chars = sum(estimate_message_chars(m) for m in compacted_prior.all_messages())
        if used_chars + turn_chars > history_budget and tight_tool_cap < compact_tool_chars:
            compacted_prior, added_keys = _dedup_and_compact_prior_turn(turn, tight_tool_cap)
            turn_chars = sum(estimate_message_chars(m) for m in compacted_prior.all_messages())
        if used_chars + turn_chars > history_budget:
            break
        retained_prior.append(compacted_prior)
        seen_latest_keys.update(added_keys)
        used_chars += turn_chars

    retained_prior.reverse()

    projected: list[BaseMessage] = [system_message]
    used_tool_ids: set[str] = set()
    for turn in retained_prior:
        for grp in turn.groups:
            projected.extend(_project_portable_group(grp, used_tool_ids))
    for grp in current_turn.groups:
        projected.extend(_project_portable_group(grp, used_tool_ids))

    final_chars = sum(estimate_message_chars(m) for m in projected)
    if final_chars + safety_margin_chars > max_prompt_chars:
        raise PromptBudgetError(
            "Error: projected prompt exceeds configured max_prompt_chars budget."
        )
    return projected
