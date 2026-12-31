"""Git commands used to prepare and commit task worktrees."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


def _run(
    cwd: str | Path, *arguments: str, check: bool = True,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", *arguments],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "LC_ALL": "C", "LANGUAGE": "C"},
    )
    if check and result.returncode:
        output = "\n".join(part.strip() for part in (result.stdout, result.stderr) if part.strip())
        raise RuntimeError(
            f"Git command failed in {cwd} (exit {result.returncode}): "
            f"git {' '.join(arguments)}\n{output}"
        )
    return result


def init_repo(repo_path: str | Path) -> subprocess.CompletedProcess[str]:
    """Create the task repository directory and initialize Git."""
    Path(repo_path).mkdir(parents=True, exist_ok=True)
    return _run(repo_path, "init")


def commit(
    repo_path: str | Path, message: str, allow_empty: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Commit staged changes, optionally allowing an empty initial commit."""
    arguments = ["commit", "-m", message]
    if allow_empty:
        arguments.append("--allow-empty")
    return _run(repo_path, *arguments)


def add_all(worktree_path: str | Path) -> subprocess.CompletedProcess[str]:
    """Stage the workspace contents with git add ."""
    return _run(worktree_path, "add", ".")


def create_worktree(
    repo_path: str | Path,
    worktree_path: str | Path,
    branch: str,
    start_commit: str,
) -> subprocess.CompletedProcess[str]:
    """Create a real Git worktree and node branch from the supplied commit."""
    return _run(
        repo_path, "worktree", "add", "-b", branch,
        str(Path(worktree_path).resolve()), start_commit,
    )


def merge(worktree_path: str | Path, commit: str) -> subprocess.CompletedProcess[str]:
    """Return exit status and output for the caller to distinguish conflicts."""
    return _run(worktree_path, "merge", "--no-ff", "--no-commit", commit, check=False)


def get_head(worktree_path: str | Path) -> str:
    """Return the current HEAD commit ID."""
    return _run(worktree_path, "rev-parse", "HEAD").stdout.strip()


__all__ = ["init_repo", "commit", "add_all", "create_worktree", "merge", "get_head"]
