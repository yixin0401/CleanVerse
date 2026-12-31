"""Serial DAG execution, workspace preparation, and takeaway-driven replanning."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cores import AgentError, ModelClientError
from execution_agent import ExecutionAgent
from graph_checker import GraphChecker
from merge_agent import MergeAgent
from planner import Planner
from tools import PythonProcessError


class MergePreparationError(RuntimeError):
    """A merge round failed before the execution Agent could start."""

    def __init__(
        self,
        reason: str,
        *,
        current_source_nodes: list[str],
        incoming_node: str,
        attempts: int,
        remaining_conflicts: dict[str, list[int]],
    ) -> None:
        super().__init__(reason)
        self.current_source_nodes = list(current_source_nodes)
        self.incoming_node = incoming_node
        self.attempts = attempts
        self.remaining_conflicts = remaining_conflicts


class Scheduler:
    """Run one ready node at a time using the current accepted graph.

    Agent factories receive node_id and workspace keyword arguments; bind their
    model, task_root, and dataset configuration when constructing the factories.
    The GraphChecker must already contain the accepted initial plan.

    The injected workspace manager owns records and provides:
    - prepare(node, records): create the worktree from the initial commit or the
      first predecessor's completed commit; return its Path.
    - merge(workspace, incoming_node): merge that predecessor's recorded commit;
      return has_file_conflict, already_up_to_date, and output attributes. Only
      actual file conflicts set has_file_conflict; other Git errors must raise.
      output includes Git stdout, stderr, and the current conflict file list.
    - commit_resolution(workspace, source_nodes, node_id): stage and commit the
      round as "Create workspace(...) for ...".
    - commit(workspace, takeaway): stage and commit "Complete Node_n", then
      record the completed commit and worktree for downstream nodes.

    Workspace creation, Git commands, and their record keeping belong to that
    manager. All methods and factories are synchronous.
    """

    def __init__(
        self,
        workspace_manager,
        execution_agent_factory: Callable[..., ExecutionAgent],
        merge_agent_factory: Callable[..., MergeAgent],
        planner: Planner,
        takeaway_store: dict[str, str],
        graph_checker: GraphChecker,
        *,
        task_root: str | Path,
        dataset_description: str,
        max_merge_retries: int,
    ) -> None:
        if type(max_merge_retries) is not int or max_merge_retries < 0:
            raise ValueError("max_merge_retries must be a non-negative integer")
        self.workspace_manager = workspace_manager
        self.execution_agent_factory = execution_agent_factory
        self.merge_agent_factory = merge_agent_factory
        self.planner = planner
        self.takeaway_store = takeaway_store
        self.graph_checker = graph_checker
        self.task_root = Path(task_root)
        self.dataset_description = dataset_description
        self.max_merge_retries = max_merge_retries
        self.active_node_id: str | None = None
        self.task_root.mkdir(parents=True, exist_ok=True)
        self.save_dag_snapshot()

    def choose_ready_node(self) -> dict[str, Any] | None:
        """Choose the first pending node whose direct predecessors completed."""
        if self.active_node_id is not None:
            return None
        graph = self.graph_checker.current_plan()
        completed = {node["node_id"] for node in graph if node["status"] == "completed"}
        return next(
            (
                node for node in graph
                if node["status"] == "pending" and completed.issuperset(node["BlockBy"])
            ),
            None,
        )

    def collect_ancestor_takeaways(self, node_id: str) -> dict[str, str]:
        """Collect completed ancestors once, with predecessors before successors."""
        nodes = {node["node_id"]: node for node in self.graph_checker.current_plan()}
        summaries: dict[str, str] = {}
        visited: set[str] = set()

        def visit(current_id: str) -> None:
            if current_id in visited:
                return
            visited.add(current_id)
            current = nodes[current_id]
            for predecessor in current["BlockBy"]:
                visit(predecessor)
            if current["status"] == "completed":
                summaries[current_id] = self.takeaway_store[current_id]

        for predecessor in nodes[node_id]["BlockBy"]:
            visit(predecessor)
        return summaries

    def run_once(self) -> bool:
        """Execute one ready node, commit its result, and apply one replan Patch."""
        node = self.choose_ready_node()
        if node is None:
            return False
        node_id = node["node_id"]
        self.active_node_id = node_id
        try:
            self.save_dag_snapshot()
            try:
                workspace = self.prepare_workspace(node)
                agent = self.execution_agent_factory(node_id=node_id, workspace=workspace)
                try:
                    result = agent.run(
                        dataset_description=self.dataset_description,
                        previous_work=self.collect_ancestor_takeaways(node_id),
                        task_instruction=node["instruction"],
                        expected_result=node["expected_result"],
                    )
                finally:
                    agent.close()
                takeaway = result.takeaway
                self.workspace_manager.commit(workspace, takeaway)
            except MergePreparationError as exc:
                self.graph_checker.mark_failed(node_id)
                takeaway = self.build_merge_failure_takeaway(exc)
                status = "failed"
            except Exception:
                self.graph_checker.mark_failed(node_id)
                self.save_dag_snapshot()
                raise
            else:
                self.graph_checker.mark_completed(node_id)
                status = "completed"

            self.takeaway_store[node_id] = takeaway
            self.save_dag_snapshot()
            operations = self.planner.replan(
                current_dag=self.graph_checker.current_plan(),
                used_node_ids=self.graph_checker.allocated_node_ids(),
                node_id=node_id,
                status=status,
                takeaway=takeaway,
            )
            self.append_patch(operations)
            self.graph_checker.apply_patch(operations)
            if operations:
                self.save_dag_snapshot()
            return True
        finally:
            self.active_node_id = None

    def run_until_complete(self) -> None:
        """Run serially until the current graph has no ready node."""
        while self.run_once():
            pass

    def prepare_workspace(self, node: dict[str, Any]) -> Path:
        """Merge predecessors in BlockBy order, reusing one conflict Agent."""
        workspace = Path(self.workspace_manager.prepare(node, self.workspace_manager.records))
        predecessors = node["BlockBy"]
        if len(predecessors) < 2:
            return workspace

        current_sources = [predecessors[0]]
        merge_agent = None
        try:
            for incoming_node in predecessors[1:]:
                attempts = 0
                try:
                    merge_result = self.workspace_manager.merge(workspace, incoming_node)
                    if merge_result.already_up_to_date:
                        current_sources.append(incoming_node)
                        continue
                    if merge_result.has_file_conflict:
                        first_request = merge_agent is None
                        if first_request:
                            merge_agent = self.merge_agent_factory(
                                node_id=node["node_id"], workspace=workspace,
                            )
                        attempts = self._resolve_conflicts(
                            merge_agent,
                            workspace=workspace,
                            first_request=first_request,
                            current_sources=current_sources,
                            incoming_node=incoming_node,
                            git_merge_output=merge_result.output,
                        )
                    self.workspace_manager.commit_resolution(
                        workspace, [*current_sources, incoming_node], node["node_id"],
                    )
                except MergePreparationError:
                    raise
                except Exception as exc:
                    raise MergePreparationError(
                        str(exc),
                        current_source_nodes=current_sources,
                        incoming_node=incoming_node,
                        attempts=attempts,
                        remaining_conflicts=self.scan_conflict_markers(workspace),
                    ) from exc
                current_sources.append(incoming_node)
        finally:
            if merge_agent is not None:
                merge_agent.close()
        return workspace

    def _resolve_conflicts(
        self,
        agent: MergeAgent,
        *,
        workspace: Path,
        first_request: bool,
        current_sources: list[str],
        incoming_node: str,
        git_merge_output: str,
    ) -> int:
        remaining: dict[str, list[int]] = {}
        for retry_count in range(self.max_merge_retries + 1):
            error = None
            try:
                if retry_count:
                    agent.retry(retry_count=retry_count, remaining_conflicts=remaining)
                elif first_request:
                    agent.run(
                        current_source_nodes=current_sources,
                        incoming_node=incoming_node,
                        current_workspace_takeaway="\n\n".join(
                            f"### Previous work {source}\n{self.takeaway_store[source]}"
                            for source in current_sources
                        ),
                        incoming_takeaway=self.takeaway_store[incoming_node],
                        git_merge_output=git_merge_output,
                    )
                else:
                    agent.continue_merge(
                        current_source_nodes=current_sources,
                        incoming_node=incoming_node,
                        incoming_takeaway=self.takeaway_store[incoming_node],
                        git_merge_output=git_merge_output,
                    )
            except (AgentError, ModelClientError, PythonProcessError, OSError) as exc:
                error = exc
            remaining = self.scan_conflict_markers(workspace)
            if not remaining and error is None:
                return retry_count + 1
            if retry_count == self.max_merge_retries:
                raise MergePreparationError(
                    str(error) if error is not None else "Git conflict markers remain.",
                    current_source_nodes=current_sources,
                    incoming_node=incoming_node,
                    attempts=retry_count + 1,
                    remaining_conflicts=remaining,
                ) from error

    @staticmethod
    def scan_conflict_markers(workspace: Path) -> dict[str, list[int]]:
        """Report individual marker line numbers in current workspace files."""
        conflicts: dict[str, list[int]] = {}
        for path in sorted(workspace.rglob("*")):
            relative = path.relative_to(workspace)
            if ".git" in relative.parts or not path.is_file():
                continue
            with path.open("rb") as stream:
                lines = [
                    number for number, line in enumerate(stream, start=1)
                    if line.startswith((b"<<<<<<<", b"=======", b">>>>>>>"))
                ]
            if lines:
                conflicts[relative.as_posix()] = lines
        return conflicts

    @staticmethod
    def build_merge_failure_takeaway(error: MergePreparationError) -> str:
        """Use the execution takeaway structure when workspace merging fails."""
        findings = [
            f"Results already incorporated: {', '.join(error.current_source_nodes)}.",
            f"The merge of {error.incoming_node} failed: {error}",
        ]
        if error.remaining_conflicts:
            findings.append("The following files still contain Git conflict markers:")
            findings.extend(
                f"- {path} (lines {', '.join(map(str, lines))})"
                for path, lines in error.remaining_conflicts.items()
            )
        return (
            "#### Execution summary\n"
            "Workspace preparation failed.\n"
            f"Conflict resolution was attempted {error.attempts} times in the failed round.\n"
            "The execution task has not started.\n\n"
            "#### Key findings\n" + "\n".join(findings) + "\n"
            "The preceding work could not be fully merged.\n\n"
            "#### Artifacts and usage\n"
            "No new artifacts usable by downstream work were produced for this task.\n"
            "The workspace was retained for diagnosis and is not a valid input for later work.\n"
            "Earlier successful merge commits remain, but the failed round was not committed.\n\n"
            "#### Incomplete work and downstream impact\n"
            "The current task has not started because its workspace could not be prepared.\n"
            "Dependent tasks cannot run until the plan provides a valid replacement.\n"
        )

    def save_dag_snapshot(self) -> None:
        self._append_jsonl("dags.jsonl", self.graph_checker.current_plan())

    def append_patch(self, operations: list[dict[str, Any]]) -> None:
        self._append_jsonl("patchs.jsonl", operations)

    def _append_jsonl(self, filename: str, value: list[dict[str, Any]]) -> None:
        with (self.task_root / filename).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, ensure_ascii=False) + "\n")


__all__ = ["Scheduler", "MergePreparationError"]
