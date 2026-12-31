"""Stateful validation and incremental updates for the Planner DAG."""

from __future__ import annotations

import copy
import re
from collections import deque
from collections.abc import Mapping
from typing import Any


NODE_ID_PATTERN = re.compile(r"^Node_([1-9][0-9]*)$")
STATUSES = {"pending", "completed", "failed"}
NODE_FIELDS = {"node_id", "operation", "instruction", "expected_result", "BlockBy", "status"}
NODE_DEFINITION_FIELDS = NODE_FIELDS - {"status"}
UPDATE_FIELDS = {"operation", "instruction", "expected_result"}


class GraphValidationError(ValueError):
    """A plan or incremental Patch violates the DAG contract."""


class GraphChecker:
    """Maintain the accepted plan and validate every candidate DAG in memory."""

    def __init__(self, operation_taxonomy: set[str] | Mapping[str, Any]) -> None:
        self.operation_taxonomy = set(operation_taxonomy)
        self._current_plan: list[dict[str, Any]] | None = None
        self._allocated_node_ids: set[str] = set()

    def initialize(self, initial_plan: list[dict[str, Any]]) -> None:
        """Validate and accept the first complete plan."""
        if self._current_plan is not None:
            raise GraphValidationError("The graph has already been initialized")
        if not isinstance(initial_plan, list):
            raise GraphValidationError("Initial plan must be a JSON array")
        if not initial_plan:
            raise GraphValidationError("Initial plan must contain at least one node")

        candidate = [self._normalize_initial_node(node) for node in initial_plan]
        allocated = {node["node_id"] for node in candidate}
        self._validate_plan(candidate, allocated)
        self._current_plan = candidate
        self._allocated_node_ids = allocated

    def current_plan(self) -> list[dict[str, Any]]:
        """Return a detached copy of the currently accepted plan."""
        if self._current_plan is None:
            raise GraphValidationError("The graph has not been initialized")
        return copy.deepcopy(self._current_plan)

    def allocated_node_ids(self) -> set[str]:
        """Return all node IDs allocated during this GraphChecker lifetime."""
        return set(self._allocated_node_ids)

    def apply_patch(self, operations: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Apply a Patch atomically, returning the newly accepted plan.

        Operations are applied in the documented order. If validation fails,
        both the accepted plan and the allocated-ID set remain unchanged.
        """
        if self._current_plan is None:
            raise GraphValidationError("The graph has not been initialized")
        if not isinstance(operations, list):
            raise GraphValidationError("Patch must be a JSON array")

        candidate = copy.deepcopy(self._current_plan)
        allocated = set(self._allocated_node_ids)
        by_id = {node["node_id"]: node for node in candidate}

        grouped: dict[str, list[dict[str, Any]]] = {
            "add_node": [],
            "update_node": [],
            "set_block_by": [],
            "remove_node": [],
        }
        for operation in operations:
            if not isinstance(operation, dict):
                raise GraphValidationError("Each Patch operation must be an object")
            name = operation.get("op")
            if name not in grouped:
                raise GraphValidationError(f"Unsupported Patch operation: {name!r}")
            grouped[name].append(operation)

        for operation in grouped["add_node"]:
            self._add_node(operation, candidate, by_id, allocated)
        for operation in grouped["update_node"]:
            self._update_node(operation, by_id)
        for operation in grouped["set_block_by"]:
            self._set_block_by(operation, by_id)
        for operation in grouped["remove_node"]:
            self._remove_node(operation, candidate, by_id)

        self._validate_plan(candidate, allocated)
        self._current_plan = candidate
        self._allocated_node_ids = allocated
        return copy.deepcopy(candidate)

    def mark_completed(self, node_id: str) -> None:
        """Transition one pending node to completed."""
        self._mark_status(node_id, "completed")

    def mark_failed(self, node_id: str) -> None:
        """Transition one pending node to failed."""
        self._mark_status(node_id, "failed")

    def _mark_status(self, node_id: str, status: str) -> None:
        if self._current_plan is None:
            raise GraphValidationError("The graph has not been initialized")
        node = self._node_by_id(node_id)
        if node["status"] != "pending":
            raise GraphValidationError(
                f"{node_id} has status {node['status']!r}; only pending nodes can change status"
            )
        node["status"] = status

    def _node_by_id(self, node_id: str) -> dict[str, Any]:
        assert self._current_plan is not None
        for node in self._current_plan:
            if node["node_id"] == node_id:
                return node
        raise GraphValidationError(f"Unknown node: {node_id}")

    @staticmethod
    def _normalize_initial_node(node: Any) -> dict[str, Any]:
        if not isinstance(node, dict):
            raise GraphValidationError("Each node must be an object")
        if set(node) == NODE_DEFINITION_FIELDS:
            normalized = copy.deepcopy(node)
            normalized["status"] = "pending"
            return normalized
        if set(node) == NODE_FIELDS:
            return copy.deepcopy(node)
        raise GraphValidationError(
            "Initial nodes must contain node_id, operation, instruction, "
            "expected_result, and BlockBy, with optional status"
        )

    def _add_node(
        self,
        operation: dict[str, Any],
        candidate: list[dict[str, Any]],
        by_id: dict[str, dict[str, Any]],
        allocated: set[str],
    ) -> None:
        if set(operation) != {"op", "node"}:
            raise GraphValidationError("add_node requires exactly op and node")
        node = operation["node"]
        if not isinstance(node, dict) or set(node) != NODE_DEFINITION_FIELDS:
            raise GraphValidationError(
                "add_node.node must contain exactly the five node definition fields"
            )
        new_node = copy.deepcopy(node)
        node_id = new_node["node_id"]
        self._validate_node_id(node_id)
        if node_id in allocated:
            raise GraphValidationError(f"Node ID has already been allocated: {node_id}")
        if node_id in by_id:
            raise GraphValidationError(f"Duplicate node ID: {node_id}")
        allocated_numbers = [
            int(existing.removeprefix("Node_")) for existing in allocated
        ]
        if allocated_numbers and int(node_id.removeprefix("Node_")) <= max(allocated_numbers):
            raise GraphValidationError(
                f"New node ID must be greater than all allocated IDs: {node_id}"
            )
        new_node["status"] = "pending"
        candidate.append(new_node)
        by_id[node_id] = new_node
        allocated.add(node_id)

    def _update_node(self, operation: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> None:
        if "op" not in operation or "node_id" not in operation:
            raise GraphValidationError("update_node requires op and node_id")
        if set(operation) - ({"op", "node_id"} | UPDATE_FIELDS):
            raise GraphValidationError("update_node contains an unsupported field")
        if not set(operation) & UPDATE_FIELDS:
            raise GraphValidationError("update_node must change at least one task field")
        node_id = operation["node_id"]
        node = self._require_node(by_id, node_id)
        self._ensure_pending(node)
        for field in UPDATE_FIELDS:
            if field in operation:
                node[field] = copy.deepcopy(operation[field])

    def _set_block_by(self, operation: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> None:
        if set(operation) != {"op", "node_id", "BlockBy"}:
            raise GraphValidationError("set_block_by requires exactly op, node_id, and BlockBy")
        node = self._require_node(by_id, operation["node_id"])
        self._ensure_pending(node)
        block_by = operation["BlockBy"]
        if not isinstance(block_by, list) or not all(isinstance(item, str) for item in block_by):
            raise GraphValidationError("BlockBy must be a list of node ID strings")
        node["BlockBy"] = copy.deepcopy(block_by)

    @staticmethod
    def _remove_node(
        operation: dict[str, Any],
        candidate: list[dict[str, Any]],
        by_id: dict[str, dict[str, Any]],
    ) -> None:
        if set(operation) != {"op", "node_id"}:
            raise GraphValidationError("remove_node requires exactly op and node_id")
        node_id = operation["node_id"]
        node = GraphChecker._require_node(by_id, node_id)
        if node["status"] == "completed":
            raise GraphValidationError(f"Completed node cannot be removed: {node_id}")
        candidate.remove(node)
        del by_id[node_id]

    @staticmethod
    def _require_node(by_id: dict[str, dict[str, Any]], node_id: Any) -> dict[str, Any]:
        if not isinstance(node_id, str) or node_id not in by_id:
            raise GraphValidationError(f"Unknown node: {node_id}")
        return by_id[node_id]

    @staticmethod
    def _ensure_pending(node: dict[str, Any]) -> None:
        if node["status"] != "pending":
            raise GraphValidationError(
                f"Only pending nodes can be changed; {node['node_id']} is {node['status']}"
            )

    def _validate_plan(self, plan: list[dict[str, Any]], allocated: set[str]) -> None:
        if not plan:
            raise GraphValidationError("The graph must contain at least one node")
        ids: set[str] = set()
        signatures: set[tuple[Any, ...]] = set()
        for node in plan:
            if not isinstance(node, dict) or set(node) != NODE_FIELDS:
                raise GraphValidationError("Every accepted node must have the complete node schema")
            node_id = node["node_id"]
            self._validate_node_id(node_id)
            if node_id in ids:
                raise GraphValidationError(f"Duplicate node ID: {node_id}")
            ids.add(node_id)
            if node_id not in allocated:
                raise GraphValidationError(f"Node ID is not allocated: {node_id}")
            self._validate_node_content(node)
            signature = (
                node["operation"],
                node["instruction"],
                node["expected_result"],
                tuple(sorted(node["BlockBy"])),
            )
            if signature in signatures:
                raise GraphValidationError(f"Equivalent duplicate node: {node_id}")
            signatures.add(signature)

        for node in plan:
            for predecessor in node["BlockBy"]:
                if predecessor not in ids:
                    raise GraphValidationError(
                        f"{node['node_id']} BlockBy references unknown node {predecessor}"
                    )
                if predecessor == node["node_id"]:
                    raise GraphValidationError(f"{node['node_id']} cannot depend on itself")
        self._check_acyclic(plan)

    @staticmethod
    def _validate_node_id(node_id: Any) -> None:
        if not isinstance(node_id, str) or NODE_ID_PATTERN.fullmatch(node_id) is None:
            raise GraphValidationError("node_id must match Node_n with a positive integer n")

    def _validate_node_content(self, node: dict[str, Any]) -> None:
        if not isinstance(node["operation"], str) or node["operation"] not in self.operation_taxonomy:
            raise GraphValidationError(
                f"{node['node_id']} uses an unsupported operation: {node['operation']!r}"
            )
        for field in ("instruction", "expected_result"):
            if not isinstance(node[field], str) or not node[field].strip():
                raise GraphValidationError(f"{node['node_id']} must have a non-empty {field}")
        status = node["status"]
        if not isinstance(status, str) or status not in STATUSES:
            raise GraphValidationError(f"{node['node_id']} has an invalid status: {status!r}")
        block_by = node["BlockBy"]
        if not isinstance(block_by, list) or not all(isinstance(item, str) for item in block_by):
            raise GraphValidationError(f"{node['node_id']} BlockBy must be a list of strings")
        if len(block_by) != len(set(block_by)):
            raise GraphValidationError(f"{node['node_id']} BlockBy contains duplicates")

    @staticmethod
    def _check_acyclic(plan: list[dict[str, Any]]) -> None:
        indegree = {node["node_id"]: len(node["BlockBy"]) for node in plan}
        successors = {node["node_id"]: [] for node in plan}
        for node in plan:
            for predecessor in node["BlockBy"]:
                successors[predecessor].append(node["node_id"])

        ready = deque(node_id for node_id, degree in indegree.items() if degree == 0)
        visited = 0
        while ready:
            node_id = ready.popleft()
            visited += 1
            for successor in successors[node_id]:
                indegree[successor] -= 1
                if indegree[successor] == 0:
                    ready.append(successor)
        if visited != len(plan):
            remaining = sorted(node_id for node_id, degree in indegree.items() if degree > 0)
            raise GraphValidationError(
                "Dependency cycle detected involving: " + ", ".join(remaining)
            )


__all__ = ["GraphChecker", "GraphValidationError"]
