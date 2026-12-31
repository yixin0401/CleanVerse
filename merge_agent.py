"""Resolve file conflicts while preparing one target node's workspace."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

from cores import Agent, AgentResult, AgentSession, ModelClient, ToolRegistry
from tools import PersistentPythonProcess, create_python_tool


MERGE_INSTRUCTIONS = r"""# Role
Resolve actual file conflicts that arise when combining completed work so the
current workspace can be used for subsequent tasks.

# Execution workflow
1. Read the conflict file list and version information in the current request.
2. Understand the purpose of each side's changes and how they relate.
3. Evaluate each conflict:
   - If only one side changed the content, preserve the valid change.
   - If both changes are compatible, combine them.
   - If the changes conflict in meaning, choose a resolution only when the
     available context provides sufficient evidence.
   - Otherwise, leave the conflict unresolved and explain why.
4. Write reliable resolutions back to the original files.
5. Check that resolved files contain no Git conflict markers.
6. Check that file formats or syntax remain valid.
7. Check whether any files outside the permitted scope were modified.
8. Return a merge report in the required format.

# Modification boundaries
- Modify only the conflict files listed in the current request.
- Preserve existing changes outside the conflicting sections.
- Do not run Git commit, switch branches, reset, stash, or alter version history.
- Do not modify unlisted files, even if they seem relevant to the conflict.
- Do not access the network or files outside the workspace.
- Do not guess which side to choose when the evidence is insufficient.

# Python tool rules
Only the Python tool is available. Use it to read, analyze, and modify conflict
files. Each call submits Python code.

Import libraries explicitly before using them.
Variables, functions, and imports remain available across calls, like multiple
Jupyter cells. Use `print` to inspect results.

The Python standard library is available, including pathlib, json, csv,
re, collections, statistics, and hashlib.

The following third-party libraries are installed:
- pandas: tabular data processing, cleaning, and aggregation.
- numpy: numerical computation and array operations.
- Pillow (import as PIL): image reading, inspection, and processing.
- pyarrow: Arrow and Parquet data reading and writing.
- scipy: statistical analysis and scientific computation.
- scikit-learn (import as sklearn): preprocessing, clustering, and anomaly detection.
- matplotlib: plots and visualizations.
- openpyxl: Excel workbook reading and writing.
- PyYAML (import as yaml): YAML reading and writing.

The current Python working directory is the workspace being merged. Use relative
paths to read and write files, not absolute paths. Do not assume modules,
variables, files, or tools that have not been provided.

# Truthfulness rules
- Report a conflict as resolved only after actually checking the result.
- Report remaining conflict markers, syntax errors, and uncertain resolutions.
- Do not claim checks or modifications that were not performed.
- Do not conceal unresolved conflicts or failed validation.

# Required Output
If you have finished, output the final answer in the following format:

<takeaway>
#### Merge summary
State whether this merge was resolved and summarize the overall outcome.

#### File resolutions
For each conflict file, describe the result, the resolution method, and any
remaining issues.

#### Validation results
Report the results of conflict marker checks, file format or syntax checks,
and checks that modifications stayed within the permitted scope.

#### Unresolved issues
List conflicts that could not be resolved reliably and explain why.
Write "None" when there are no unresolved issues.
</takeaway>
"""


_MERGE_REQUEST_TEMPLATE = """# Merge conflict resolution request

## Current merge task
The current workspace contains results from {current_source_nodes} and is
merging results from {incoming_node}. File conflicts occurred during the merge.
Use the relevant work summaries and Git information to resolve conflicts that
can be judged reliably.

## Relevant work summaries
### Current workspace summary
{current_workspace_takeaway}

### Incoming work summary
{incoming_takeaway}

## Git merge result
The following Git output identifies the current conflict files and provides
version information
{git_merge_output}

Resolve conflicts that can be judged reliably and write results back to the corresponding files.
"""


_CONTINUE_MERGE_REQUEST_TEMPLATE = """# Subsequent merge conflict resolution request

## Current merge task
The preceding merge rounds completed successfully.
The current workspace now contains results from {current_source_nodes} and is
merging results from {incoming_node}. File conflicts occurred in this round.
Continue resolving them.

## Relevant work summaries
### Incoming work summary
{incoming_takeaway}

## Git merge result
The following Git output and current conflict file list are reference data only:
{git_merge_output}

Resolve this round's conflicts using the latest files in the current workspace.
"""


_RETRY_REQUEST_TEMPLATE = """# Merge conflict retry request

## Current task
Git conflict markers were still detected in the workspace after the previous
attempt. Continue inspecting and resolving the remaining conflicts.
This is retry {retry_count} for the same merge round.
Continue from the latest files in the current workspace. Do not start over or
undo changes that were completed correctly.

## Current findings
The following files still contain Git conflict markers:
{remaining_conflicts}

Continue resolving the remaining conflicts while preserving correct changes.
If the available context is still insufficient for a reliable resolution, do
not guess which side to choose; explain the reason.
"""


class MergeAgent:
    """Reuse one conversation and Python process for one target workspace.

    The caller supplies Git output including conflict paths, runs post-merge
    checks, limits retries, and commits resolved work. This class handles only
    conflict resolution requests and returns the existing AgentResult.
    """

    def __init__(
        self,
        model: ModelClient,
        *,
        node_id: str,
        task_root: str | Path,
        workspace: str | Path,
        max_turns: int = 16,
        turn_reminder_threshold: int = 4,
    ) -> None:
        self.node_id = node_id
        self.session = AgentSession(
            session_key=f"merge.{node_id}",
            task_root=Path(task_root),
        )
        self.python_process = PersistentPythonProcess(workspace=workspace)
        registry = ToolRegistry()
        registry.register(create_python_tool(self.python_process))
        self._agent = Agent(
            instructions=MERGE_INSTRUCTIONS,
            model=model,
            tool_registry=registry,
            allowed_tools={"python"},
            max_turns=max_turns,
            turn_reminder_threshold=turn_reminder_threshold,
        )

    def run(
        self,
        *,
        current_source_nodes: Iterable[str],
        incoming_node: str,
        current_workspace_takeaway: str,
        incoming_takeaway: str,
        git_merge_output: str,
    ) -> AgentResult:
        """Handle the first conflict in this workspace's preparation."""
        request = _MERGE_REQUEST_TEMPLATE.format(
            current_source_nodes=", ".join(current_source_nodes),
            incoming_node=incoming_node,
            current_workspace_takeaway=current_workspace_takeaway,
            incoming_takeaway=incoming_takeaway,
            git_merge_output=git_merge_output,
        )
        return self._agent.run(request, self.session)

    def continue_merge(
        self,
        *,
        current_source_nodes: Iterable[str],
        incoming_node: str,
        incoming_takeaway: str,
        git_merge_output: str,
    ) -> AgentResult:
        """Handle a later merge round using the existing session."""
        request = _CONTINUE_MERGE_REQUEST_TEMPLATE.format(
            current_source_nodes=", ".join(current_source_nodes),
            incoming_node=incoming_node,
            incoming_takeaway=incoming_takeaway,
            git_merge_output=git_merge_output,
        )
        return self._agent.run(request, self.session)

    def retry(
        self,
        *,
        retry_count: int,
        remaining_conflicts: Mapping[str, Iterable[int]],
    ) -> AgentResult:
        """Retry the same round using current conflict files and marker line numbers.

        Line numbers are supplied by the caller's current workspace scan.
        """
        findings = [
            f"- {path} (lines {', '.join(str(line) for line in lines)})"
            for path, lines in remaining_conflicts.items()
        ]
        request = _RETRY_REQUEST_TEMPLATE.format(
            retry_count=retry_count,
            remaining_conflicts="\n".join(findings),
        )
        return self._agent.run(request, self.session)

    def close(self) -> None:
        self.python_process.close()

    def __enter__(self) -> MergeAgent:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


__all__ = ["MERGE_INSTRUCTIONS", "MergeAgent"]
