from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.checkpoint.sqlite import SqliteSaver

from agent.permissions import get_workspace_id


class WorkspaceIsolationError(RuntimeError):
    """Raised when a stale graph or cross-workspace config targets a different workspace."""


class PersistenceError(RuntimeError):
    """Raised when persistent SQLite checkpoint storage fails or is corrupted."""


def default_checkpoint_db_path(base_dir: Path) -> Path:
    """Return the app-local SQLite checkpoint DB path outside target workspaces."""
    return base_dir.resolve() / ".codingagent" / "checkpoints.db"


class WorkspaceScopedSqliteSaver(SqliteSaver):
    """Official LangGraph SqliteSaver partitioned by workspace_id with explicit error handling."""

    def __init__(
        self,
        workspace_id: str,
        conn: sqlite3.Connection,
        *,
        active_workspace_fn: Callable[[], str] | None = None,
    ) -> None:
        super().__init__(conn)
        self.workspace_id = workspace_id
        self._active_workspace_fn = active_workspace_fn
        self._closed = False

    @property
    def _prefix(self) -> str:
        return f"{self.workspace_id}:"

    def _scope_tid(self, thread_id: str) -> str:
        return thread_id if thread_id.startswith(self._prefix) else f"{self._prefix}{thread_id}"

    def _unscope_tid(self, thread_id: str) -> str:
        return thread_id.removeprefix(self._prefix)

    def _validate_workspace_config(self, config: RunnableConfig | None) -> None:
        active_ws = self._active_workspace_fn() if self._active_workspace_fn is not None else ""
        if active_ws and self.workspace_id != active_ws:
            raise WorkspaceIsolationError(
                f"Stale checkpointer bound to workspace '{self.workspace_id}' "
                f"cannot be used while active workspace is '{active_ws}'."
            )
        cfg_ws = get_workspace_id(config)
        if cfg_ws is not None and cfg_ws != self.workspace_id:
            raise WorkspaceIsolationError(
                f"Checkpoint config targets workspace '{cfg_ws}', "
                f"not bound workspace '{self.workspace_id}'."
            )
        if self._closed:
            raise PersistenceError("Checkpoint database connection is already closed.")

    def _scope_config(self, config: RunnableConfig) -> RunnableConfig:
        cfg_map = dict(config.get("configurable") or {})
        raw_tid = cfg_map.get("thread_id")
        if raw_tid is not None:
            cfg_map["thread_id"] = self._scope_tid(str(raw_tid))
        cfg_map["workspace_id"] = self.workspace_id
        return cast(RunnableConfig, {**config, "configurable": cfg_map})

    def _unscope_config(self, config: RunnableConfig | None) -> RunnableConfig | None:
        if config is None:
            return None
        cfg_map = dict(config.get("configurable") or {})
        raw_tid = cfg_map.get("thread_id")
        if isinstance(raw_tid, str):
            cfg_map["thread_id"] = self._unscope_tid(raw_tid)
        cfg_map["workspace_id"] = self.workspace_id
        return cast(RunnableConfig, {**config, "configurable": cfg_map})

    def _unscope_tuple(self, tup: CheckpointTuple) -> CheckpointTuple:
        return CheckpointTuple(
            config=self._unscope_config(tup.config) or tup.config,
            checkpoint=tup.checkpoint,
            metadata=tup.metadata,
            parent_config=self._unscope_config(tup.parent_config),
            pending_writes=tup.pending_writes,
        )

    def setup(self) -> None:
        try:
            super().setup()
        except Exception as exc:
            raise PersistenceError(f"Failed to initialize SQLite checkpoint schema: {type(exc).__name__}") from exc

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        self._validate_workspace_config(config)
        try:
            tup = super().get_tuple(self._scope_config(config))
        except WorkspaceIsolationError:
            raise
        except Exception as exc:
            raise PersistenceError(
                f"Failed to load persisted checkpoint ({type(exc).__name__})."
            ) from exc
        return self._unscope_tuple(tup) if tup is not None else None

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        self._validate_workspace_config(config)
        try:
            res = super().put(self._scope_config(config), checkpoint, metadata, new_versions)
        except WorkspaceIsolationError:
            raise
        except Exception as exc:
            raise PersistenceError(
                f"Failed to save checkpoint to SQLite ({type(exc).__name__})."
            ) from exc
        return self._unscope_config(res) or res

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        self._validate_workspace_config(config)
        try:
            super().put_writes(self._scope_config(config), writes, task_id, task_path)
        except WorkspaceIsolationError:
            raise
        except Exception as exc:
            raise PersistenceError(
                f"Failed to save pending writes to SQLite ({type(exc).__name__})."
            ) from exc

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        self._validate_workspace_config(config)
        self._validate_workspace_config(before)
        scoped_cfg = self._scope_config(config) if config is not None else None
        scoped_before = self._scope_config(before) if before is not None else None
        try:
            for tup in super().list(scoped_cfg, filter=filter, before=scoped_before, limit=limit):
                raw_tid = (tup.config.get("configurable") or {}).get("thread_id")
                if not isinstance(raw_tid, str) or not raw_tid.startswith(self._prefix):
                    continue
                yield self._unscope_tuple(tup)
        except WorkspaceIsolationError:
            raise
        except Exception as exc:
            raise PersistenceError(
                f"Failed to list checkpoints from SQLite ({type(exc).__name__})."
            ) from exc

    def delete_thread(self, thread_id: str) -> None:
        active_ws = self._active_workspace_fn() if self._active_workspace_fn is not None else ""
        if active_ws and self.workspace_id != active_ws:
            raise WorkspaceIsolationError(
                f"Cannot delete thread on stale checkpointer '{self.workspace_id}' "
                f"while active workspace is '{active_ws}'."
            )
        if self._closed:
            raise PersistenceError("Checkpoint database connection is already closed.")
        try:
            super().delete_thread(self._scope_tid(thread_id))
        except WorkspaceIsolationError:
            raise
        except Exception as exc:
            raise PersistenceError(
                f"Failed to delete thread checkpoint from SQLite ({type(exc).__name__})."
            ) from exc

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            with self.lock:
                self.conn.close()
        except sqlite3.Error:
            pass


def _harden_state_permissions(db_path: Path) -> None:
    """Restrict persistent state directory and SQLite files on POSIX without breaking Windows."""
    if os.name == "nt":
        return
    try:
        if db_path.parent.exists():
            os.chmod(db_path.parent, 0o700)
    except OSError:
        pass
    for suffix in ("", "-wal", "-shm"):
        try:
            target = db_path.with_name(f"{db_path.name}{suffix}")
            if target.exists():
                os.chmod(target, 0o600)
        except OSError:
            # Never break persistence if the underlying filesystem/ACL disallows chmod.
            pass


def create_sqlite_checkpointer(
    *,
    db_path: Path,
    workspace_id: str,
    active_workspace_fn: Callable[[], str] | None = None,
) -> WorkspaceScopedSqliteSaver:
    """Open or initialize the SQLite checkpoint database with WAL durability and busy timeout."""
    conn: sqlite3.Connection | None = None
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), timeout=15.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        saver = WorkspaceScopedSqliteSaver(
            workspace_id,
            conn,
            active_workspace_fn=active_workspace_fn,
        )
        saver.setup()
        _harden_state_permissions(db_path)
        return saver
    except Exception as exc:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass
        if isinstance(exc, PersistenceError):
            raise
        raise PersistenceError(
            f"Unable to open persistent checkpoint store at '{db_path.name}': {type(exc).__name__}"
        ) from exc
