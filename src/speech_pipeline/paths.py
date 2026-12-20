"""Repository path resolution helpers independent of current working directory."""

from __future__ import annotations

from pathlib import Path


def get_project_root() -> Path:
    """Return the repository root directory by locating ``pyproject.toml``."""
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("Could not locate repository root containing pyproject.toml")


def get_sample_data_dir() -> Path:
    """Return the path to ``data/sample`` under the repository root."""
    return get_project_root() / "data" / "sample"
