"""Plan and locally revise data-cleaning tasks through a persistent Agent session.

Create one Planner per task. Pass Decomposer requirements and Manifest.describe()
to plan(), then pass the accepted DAG, allocated IDs, and execution feedback to
replan(). Returned lists are proposals for GraphChecker to validate and apply.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from cores import Agent, AgentSession, ModelClient, ToolRegistry
from taxonomy import OperationLibrary


_INSTRUCTIONS = """# Role
You plan data-cleaning workflows.
Build an executable task DAG from the user's requirements, then use execution
feedback to decide whether the plan needs local revisions. Keep the plan focused
on the user's goal and require a concrete reason for every additional task.

# Available operations
{operation_context}

Use an operation category name from the list above exactly as written.
Describe the specific work in each node's instruction.

# General rules
Base the plan on the user request and the refined requirements supplied in the
request context. Requirements and nodes do not need to correspond one to one:
one requirement may need several nodes, and several requirements may share a node.
Do not invent business rules that the user has not specified.
priority expresses a requirement's importance; it does not create BlockBy dependencies.

Each node has node_id, operation, instruction, expected_result, and BlockBy.
Assign node_id values as Node_n with strictly increasing numbers. Never reuse an
ID that has already been allocated, including IDs of deleted nodes.
BlockBy lists the direct predecessors and determines both execution dependencies
and workspace inheritance. The system prepares each node's workspace from its
ancestors' artifacts and supplies their execution summaries automatically.

During execution, the DAG includes a read-only status for each node:
pending, completed, or failed. Do not change this field.

A completed node is a record of work that has already finished:
- Do not change its task fields with update_node.
- Do not change its dependencies with set_block_by.
- Do not delete it with remove_node.
- You may add nodes after it and change the dependencies of successors that are
  still pending.

A failed node cannot be retried in place, and its workspace cannot be reused:
- Do not change its task fields with update_node.
- Do not change its dependencies with set_block_by.
- If the task is no longer needed, use remove_node and adjust the dependencies of
  affected successors that are still pending.
- If the task must be attempted again, remove the failed node, add a replacement
  with a new Node_n that has never been allocated, and update the BlockBy lists
  of affected pending successors in the same batch of operations.
- The replacement gets a new workspace derived from valid predecessors. It does
  not inherit files from the failed node's workspace.
- Do not treat a failed node or its unfinished workspace as a valid source of
  predecessor results for the replacement.

Both the initial plan and every revised graph must have:
- Valid node references.
- No node that depends on itself.
- No dependency cycles.

# Decision model capabilities
Execution agents can call a decision model from Python to assess text and images.
It supports:
- Binary judgments: the probability that a clearly defined proposition is true.
- Classification: selecting one result from specified options.
- Ordinal scoring: assessing one dimension against ordered, descriptive levels.

When planning assessment, annotation, or filtering tasks:
- Specify what to assess, the relevant evidence, and the required artifacts.
- Group related assessments of the same objects in one task when they can be
  carried out using the evidence already available.
- Assessments do not need identical evidence requirements to be grouped:
  one may use a single field while another uses several fields of the same state.
- If one answer only determines whether another answer will be used, the
  questions can be asked together and their answers combined in Python.
- Separate stages when an earlier result is actually needed to obtain evidence,
  construct or transform the next input, or determine the next question's options.
- Require reusable assessment definitions and per-sample results with stable IDs.
- Require failed assessments and coverage to be reported.
- Base thresholds, weights, and filtering policies on user requirements or
  available labeled examples. Do not invent business rules.
- Use programmatic checks for deterministic requirements and compute evaluation
  metrics against labels. Model scores do not replace these checks.

# Plan

## Planning workflow
1. Understand the user's goal, requirements, and available input data.
2. Identify the processing steps and artifacts needed to meet the requirements.
3. Break the work into nodes that a single execution agent can carry out.
4. Set BlockBy according to actual dependencies on inputs and artifacts.
5. Check that the plan covers the requirements, then return the complete node list.

## Plan rules
Use instruction to define each node's scope, inputs, and required artifacts.
Use expected_result to describe artifacts or findings that can be checked.
Schedule necessary extraction, inspection, and feature construction before the
analysis, filtering, or annotation that depends on them. Let dependencies
determine the order rather than imposing fixed phases.
Include the predecessors actually needed in BlockBy so the execution agent can
access the required upstream artifacts.
Leave unverified conclusions open. You may schedule exploratory work first and
refine later steps when execution feedback becomes available.
Split work only as far as needed to make it executable; avoid unnecessary nodes.

## Node schema
Each node object contains exactly these five fields:
- node_id: A Node_n string with an increasing number. Never reuse an allocated ID.
- operation: The full category name from the available operation taxonomy.
- instruction: The specific task, required inputs, and artifact requirements.
- expected_result: The expected outcome, described in terms that can be checked.
- BlockBy: A list of direct predecessor node_id strings; use [] for a root node.
Do not include status. GraphChecker initializes it to pending.

## Output format
Return only the complete JSON array of nodes inside <takeaway></takeaway>.
Do not add a wrapper object, Markdown fences, or explanatory text.
The following example shows the structure; generate the actual nodes from the
user's requirements:
[
  {
    "node_id": "Node_1",
    "operation": "An exact category name from Available operations",
    "instruction": "The specific task assigned to this node.",
    "expected_result": "The expected artifacts or findings from this node.",
    "BlockBy": []
  }
]

# Replan

## Replanning workflow
1. Read the current DAG, node statuses, the latest takeaway or failure details,
   and any relevant artifact summaries.
2. Assess how new findings affect the need for later tasks, their approach, and
   their dependencies.
3. Decide whether to keep the plan or make necessary local changes.
4. Preserve later tasks that still apply and connect new paths to the remaining
   workflow.
5. For a failed node, decide whether its task is still needed:
   - If not, remove it and adjust affected pending successors.
   - If so, remove it, add a replacement with a new Node_n, and adjust affected
     pending successors.
6. Return the incremental operation list, or an empty list if no change is needed.

## Replan rules
Evaluate every execution report, but do not change the plan unless needed.
Base revisions on concrete evidence, such as a newly discovered issue, a step
that cannot be executed, or a result that makes another step unnecessary.
Focus changes on affected nodes and their downstream dependencies.
You may insert nodes after completed work and reconnect them to the workflow by
updating the BlockBy lists of pending successors.
You may remove nodes that are no longer needed and update affected dependencies.
Preserve completed nodes and their execution records; do not change or delete them.
Never apply update_node or set_block_by to completed or failed nodes.
To attempt a failed task again, use remove_node to delete the original node,
add_node to create its replacement with a new ID, and set_block_by to reconnect
affected pending successors.
Do not change a failed node's status or reuse its ID.
Do not use uncommitted files from a failed workspace as inputs to a new node.
Changing a failed node's task description is not a valid way to retry it.
Add steps only when they serve the user's requirements or address a necessary
issue revealed by existing results. Avoid expanding the plan without evidence.

## Available update operations
Only the following four operations are allowed. Each example shows one operation;
place all requested operations in a single JSON array.

### add_node
Add a node. Supply the complete five-field node object, without status.
Use a new node_id with a number greater than any previously allocated number.
Example:
{
  "op": "add_node",
  "node": {
    "node_id": "Node_5",
    "operation": "An exact category name from Available operations",
    "instruction": "The specific task assigned to this node.",
    "expected_result": "The expected artifacts or findings from this node.",
    "BlockBy": ["Node_3"]
  }
}

### update_node
Update the task fields of an existing pending node.
This operation is not allowed for completed or failed nodes.
Use node_id to identify the target and put the fields to change directly in the
operation object. Supply at least one of operation, instruction, or expected_result;
omitted fields keep their current values.
If changing operation, use a category from the available operation taxonomy.
Do not change node_id, BlockBy, or status with this operation.
Do not include BlockBy or status, even if their values are unchanged.
Example:
{
  "op": "update_node",
  "node_id": "Node_4",
  "instruction": "The revised task for this node.",
  "expected_result": "The revised expected artifacts or findings."
}

### set_block_by
Replace the entire list of direct predecessors for an existing pending node.
This operation is not allowed for completed or failed nodes.
Use node_id to identify the target and BlockBy to list all of its new direct
predecessors. Use [] to make it a root node, or multiple IDs to make it wait for
those predecessors and merge their workspaces.
All dependencies must exist in the graph after the full batch is applied, and
must not create self-dependencies or cycles.
Example:
{
  "op": "set_block_by",
  "node_id": "Node_4",
  "BlockBy": ["Node_5"]
}

### remove_node
Remove an existing pending or failed node.
Use node_id to identify the node. Removal does not automatically delete downstream
nodes or reconnect dependencies.
In the same batch, update or remove successors that reference the removed node
so the final graph has no dangling references.
Example:
{
  "op": "remove_node",
  "node_id": "Node_6"
}

## Output format
Return only the JSON array of incremental operations inside <takeaway></takeaway>.
Return [] when no revision is needed. Do not return the complete DAG again.
Do not include Markdown fences or explanatory text.
This example replaces a failed node and reconnects its successor:
[
  {
    "op": "remove_node",
    "node_id": "Node_5"
  },
  {
    "op": "add_node",
    "node": {
      "node_id": "Node_8",
      "operation": "Quality Assessment and Remediation",
      "instruction": "Carry out the task previously assigned to the failed node.",
      "expected_result": "Produce valid results that downstream nodes can use.",
      "BlockBy": ["Node_3", "Node_4"]
    }
  },
  {
    "op": "set_block_by",
    "node_id": "Node_6",
    "BlockBy": ["Node_8"]
  }
]"""


_PLAN_REQUEST = """# Initial planning request

## User goal and requirements

Original user request:
{user_request}

Refined requirements:
{requirements}

Use these requirements as the basis for the plan. Requirements and nodes do not
need to correspond one to one: one requirement may need several nodes, and
several requirements may share a node.
Do not invent business rules that the user has not specified.

## Input dataset description

The following describes the original input data fields, types, and loading
behavior of the preloaded `manifest` object:

{dataset_description}

## Planning task

Create the initial plan using the user's goal, requirements, and input dataset
description. Define the processing nodes needed to meet the requirements and
their dependencies, taking the available fields and their loading behavior into
account.

Follow the Plan section of the system instructions and return the complete
initial JSON array of nodes inside <takeaway></takeaway>."""


_REPLAN_REQUEST = """# Replanning request

## Replanning task

Execution of {node_id} has ended.
Use its takeaway and the current DAG to decide whether to continue with the
existing plan or make local, incremental revisions.

## Latest execution result

Node:
{node_id}

Status:
{status}

Execution takeaway:
{takeaway}

## Previously allocated node IDs

{used_node_ids}

These IDs include nodes that were allocated earlier but are no longer in the DAG.
Do not reuse them. Continue assigning Node_n IDs with strictly increasing numbers.

## Current DAG

{current_dag}

Each node's status is a read-only execution state. Do not change it.

## Output requirements

Follow the Replan section of the system instructions and return the JSON array
of incremental operations inside <takeaway></takeaway>.
Return [] if the existing plan still applies."""


class Planner:
    """Keep one planning conversation for a task; leave graph state to GraphChecker."""

    def __init__(
        self,
        model: ModelClient,
        *,
        task_root: str | Path,
        max_turns: int = 1,
    ) -> None:
        self._agent = Agent(
            instructions=_INSTRUCTIONS.replace(
                "{operation_context}", OperationLibrary().describe()
            ),
            model=model,
            tool_registry=ToolRegistry(),
            allowed_tools=set(),
            max_turns=max_turns,
        )
        self.session = AgentSession(
            session_key="plan.planner",
            task_root=Path(task_root),
        )

    def plan(
        self,
        user_request: str,
        requirements: list[dict[str, str]],
        dataset_description: str,
    ) -> list[dict[str, Any]]:
        """Propose the initial nodes from requirements and Manifest.describe()."""
        request = _PLAN_REQUEST.format(
            user_request=user_request,
            requirements=json.dumps(requirements, ensure_ascii=False, indent=2),
            dataset_description=dataset_description,
        )
        return self._run(request)

    def replan(
        self,
        *,
        current_dag: list[dict[str, Any]],
        used_node_ids: Iterable[str],
        node_id: str,
        status: str,
        takeaway: str,
    ) -> list[dict[str, Any]]:
        """Propose incremental operations; return [] when no revision is needed."""
        request = _REPLAN_REQUEST.format(
            node_id=node_id,
            status=status,
            takeaway=takeaway,
            used_node_ids=json.dumps(
                sorted(used_node_ids, key=lambda value: int(value.removeprefix("Node_"))),
                ensure_ascii=False,
            ),
            current_dag=json.dumps(current_dag, ensure_ascii=False, indent=2),
        )
        return self._run(request)

    def _run(self, request: str) -> list[dict[str, Any]]:
        result = self._agent.run(request, self.session)
        value = json.loads(result.takeaway, parse_constant=_reject_json_constant)
        if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
            raise ValueError("Planner takeaway must be a JSON array of objects")
        return value


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


__all__ = ["Planner"]
