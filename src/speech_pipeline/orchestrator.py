"""Module 8 helper: Lightweight DAG runner with checkpoint/resume, retries, and atomic writes."""

from __future__ import annotations

import json
import os
import tempfile
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl


def atomic_write_text(content: str, dest: Path) -> None:
    """Write text atomically using a temp file in ``dest.parent`` plus ``os.replace``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_parquet(df: pl.DataFrame, dest: Path) -> None:
    """Write a Polars DataFrame to Parquet atomically via temp file + ``os.replace``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.write_parquet(tmp_path)
        rfd = os.open(tmp_path, os.O_RDONLY)
        try:
            os.fsync(rfd)
        finally:
            os.close(rfd)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class TaskSpec:
    """Node definition inside a directed acyclic pipeline graph."""

    name: str
    fn: Callable[[dict[str, Any]], Any]
    deps: tuple[str, ...] = ()
    retries: int = 1


def _topological_sort(tasks: list[TaskSpec]) -> list[TaskSpec]:
    by_name: dict[str, TaskSpec] = {}
    for task in tasks:
        if task.name in by_name:
            raise ValueError(f"Duplicate task name: {task.name}")
        by_name[task.name] = task

    in_degree: dict[str, int] = {}
    dependents: dict[str, list[str]] = {t.name: [] for t in tasks}
    for task in tasks:
        for dep in task.deps:
            if dep not in by_name:
                raise ValueError(f"Task '{task.name}' depends on unknown task '{dep}'")
            dependents[dep].append(task.name)
        in_degree[task.name] = len(task.deps)

    queue: deque[str] = deque(name for name, deg in in_degree.items() if deg == 0)
    ordered: list[TaskSpec] = []
    while queue:
        current = queue.popleft()
        ordered.append(by_name[current])
        for nxt in dependents[current]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(ordered) != len(tasks):
        raise ValueError("Cycle detected in pipeline task graph")
    return ordered


class PipelineRunner:
    """Execute DAG tasks with JSON checkpoints, idempotent skipping, and retries."""

    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)

    def _checkpoint_path(self, run_id: str, task_name: str) -> Path:
        return self.state_dir / run_id / f"{task_name}.json"

    def run(
        self,
        tasks: list[TaskSpec],
        run_id: str,
        context: dict[str, Any] | None = None,
        force: bool = False,
    ) -> dict[str, dict[str, Any]]:
        ordered = _topological_sort(tasks)
        shared_ctx: dict[str, Any] = context if context is not None else {}
        summary: dict[str, dict[str, Any]] = {}

        for task in ordered:
            cp_path = self._checkpoint_path(run_id, task.name)
            if not force and cp_path.is_file():
                saved = json.loads(cp_path.read_text(encoding="utf-8"))
                if saved.get("status") == "completed":
                    saved["skipped"] = True
                    summary[task.name] = saved
                    continue

            max_attempts = max(1, task.retries + 1)
            last_error: Exception | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    result = task.fn(shared_ctx)
                    record = {
                        "run_id": run_id,
                        "task": task.name,
                        "status": "completed",
                        "attempts": attempt,
                        "skipped": False,
                        "completed_at": datetime.now(UTC).isoformat(),
                        "summary": result if isinstance(result, dict) else {"value": repr(result)},
                    }
                    atomic_write_text(
                        json.dumps(record, ensure_ascii=False, indent=2) + "\n", cp_path
                    )
                    summary[task.name] = record
                    last_error = None
                    break
                except Exception as exc:
                    last_error = exc
                    if attempt == max_attempts:
                        failed = {
                            "run_id": run_id,
                            "task": task.name,
                            "status": "failed",
                            "attempts": attempt,
                            "skipped": False,
                            "failed_at": datetime.now(UTC).isoformat(),
                            "error": str(exc),
                        }
                        atomic_write_text(
                            json.dumps(failed, ensure_ascii=False, indent=2) + "\n", cp_path
                        )
            if last_error is not None:
                raise RuntimeError(
                    f"Task '{task.name}' failed after {max_attempts} attempts"
                ) from last_error

        return summary
