"""Task repositories and node worktrees used by the Scheduler."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml

from dataset.manifest import AttachmentConfig
from utils import git


_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


@dataclass(frozen=True)
class MergeResult:
    has_file_conflict: bool
    already_up_to_date: bool
    output: str


class WorkspaceManager:
    """Initialize one new task repository and retain all of its node worktrees.

    records contains only completed node commits. Intermediate merge commits and
    failed workspaces remain on disk without becoming downstream inputs.
    """

    def __init__(
        self, task_root: str | Path, *, attachments: Sequence[AttachmentConfig] = (),
    ) -> None:
        self.task_root = Path(task_root).resolve()
        self.task_id = self.task_root.name
        self.repo_path = self.task_root / "repo"
        self.worktrees_root = self.task_root / "worktrees"
        self.records: dict[str, dict[str, Any]] = {}
        if (self.repo_path / ".git").exists():
            raise FileExistsError(f"Task repository already exists: {self.repo_path}")
        self.worktrees_root.mkdir(parents=True, exist_ok=True)
        git.init_repo(self.repo_path)
        targets: set[Path] = set()
        for attachment in attachments:
            destination = (self.repo_path / attachment.target).resolve()
            if not destination.is_relative_to(self.repo_path) or destination == self.repo_path:
                raise ValueError(
                    f"attachment target must be inside the repository: {attachment.target!r}"
                )
            if any(part.lower() == ".git" for part in destination.relative_to(self.repo_path).parts):
                raise ValueError(
                    f"attachment target cannot refer to Git metadata: {attachment.target!r}"
                )
            if destination in targets:
                raise ValueError(f"duplicate attachment target: {attachment.target!r}")
            targets.add(destination)
            if destination.is_dir():
                raise IsADirectoryError(destination)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(attachment.path, destination)
        git.add_all(self.repo_path)
        git.commit(self.repo_path, "Initialize task workspace", allow_empty=True)
        self.initial_commit = git.get_head(self.repo_path)

    @classmethod
    def from_yaml(
        cls, path: str | Path = _DEFAULT_CONFIG_PATH, *,
        attachments: Sequence[AttachmentConfig] = (),
    ) -> WorkspaceManager:
        """Create a new UUID4 task directory under the configured workspace root."""
        config_path = Path(path).resolve()
        with config_path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        workspace_root = config_path.parent / config["workspace"]["root"]
        return cls(workspace_root / uuid4().hex, attachments=attachments)

    def prepare(
        self, node: dict[str, Any], records: dict[str, dict[str, Any]],
    ) -> Path:
        """Derive a worktree; the Scheduler merges any additional predecessors."""
        node_id = node["node_id"]
        predecessors = node["BlockBy"]
        start_commit = records[predecessors[0]]["commit"] if predecessors else self.initial_commit
        workspace = self.worktrees_root / node_id
        git.create_worktree(self.repo_path, workspace, node_id, start_commit)
        if len(predecessors) == 1:
            git.commit(
                workspace,
                f"Create workspace({predecessors[0]}) for {node_id}",
                allow_empty=True,
            )
        return workspace

    def merge(self, workspace: str | Path, incoming_node: str) -> MergeResult:
        """Merge one completed predecessor and distinguish conflicts from errors."""
        result = git.merge(workspace, self.records[incoming_node]["commit"])
        output = "\n".join(
            part.strip() for part in (result.stdout, result.stderr) if part.strip()
        )
        has_file_conflict = result.returncode == 1 and any(
            line.startswith("CONFLICT (") for line in output.splitlines()
        )
        if result.returncode and not has_file_conflict:
            raise RuntimeError(
                f"Git merge failed in {workspace} (exit {result.returncode}):\n{output}"
            )
        # Git's CONFLICT lines identify the affected paths, including binary and
        # delete/modify conflicts that do not necessarily have textual markers.
        return MergeResult(
            has_file_conflict=has_file_conflict,
            already_up_to_date=(
                result.returncode == 0 and "Already up to date." in output
            ),
            output=output,
        )

    def commit_resolution(
        self, workspace: str | Path, source_nodes: list[str], node_id: str,
    ) -> str:
        """Commit a merge round after the Scheduler has accepted its resolution."""
        git.add_all(workspace)
        git.commit(workspace, f"Create workspace({','.join(source_nodes)}) for {node_id}")
        return git.get_head(workspace)

    def commit(self, workspace: str | Path, takeaway: str) -> str:
        """Commit completed work; the Scheduler stores the takeaway separately."""
        workspace = Path(workspace).resolve()
        node_id = workspace.name
        git.add_all(workspace)
        # An inspection task may complete without changing any workspace files.
        git.commit(workspace, f"Complete {node_id}", allow_empty=True)
        commit_id = git.get_head(workspace)
        self.records[node_id] = {"commit": commit_id, "worktree": workspace}
        return commit_id


__all__ = ["WorkspaceManager", "MergeResult"]
