"""Command-line entry point for the dynamic data-curation workflow."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import yaml

from cores import HttpModelClient, ModelClientConfig, SystemOneClientConfig
from dataset import Manifest
from decomposer import Decomposer
from execution_agent import ExecutionAgent
from graph_checker import GraphChecker
from merge_agent import MergeAgent
from planner import Planner
from preview.server import PreviewHttpServer
from scheduler import Scheduler
from taxonomy import OPERATION_TAXONOMY
from workspace_manager import WorkspaceManager


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().with_name("config.yaml"),
        help="Model and system configuration (default: project config.yaml)",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Open a local browser preview while running the workflow",
    )
    args = parser.parse_args()

    config_path = args.config.resolve()
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    system = config["system"]
    model = HttpModelClient(ModelClientConfig.from_yaml(config_path))
    system_one_config = SystemOneClientConfig(**config["system_one"])
    metadata_path = (config_path.parent / system["metadata"]).resolve()
    manifest_config_path = (config_path.parent / system["manifest"]).resolve()

    print("Loading the dataset...", flush=True)
    manifest = Manifest(
        metadata_path, manifest_config_path, encoding=system["encoding"],
    )
    dataset_description = manifest.describe()

    print("Creating the task workspace...", flush=True)
    manager = WorkspaceManager.from_yaml(
        config_path, attachments=manifest.config.attachments,
    )
    print(f"Task directory: {manager.task_root}", flush=True)
    preview_server = None
    if args.preview:
        preview_server = PreviewHttpServer(
            config_path.parent / config["workspace"]["root"],
            default_run=manager.task_id,
            model_name=str(config.get("model", "")),
        ).start()

    print("Decomposing the request...", flush=True)
    decomposer = Decomposer(
        model,
        input_description=dataset_description,
        task_root=manager.task_root,
    )
    requirements = decomposer.decompose(system["request"])

    print("Creating the initial plan...", flush=True)
    planner = Planner(model, task_root=manager.task_root)
    initial_plan = planner.plan(system["request"], requirements, dataset_description)

    print("Checking the initial plan...", flush=True)
    checker = GraphChecker(OPERATION_TAXONOMY)
    checker.initialize(initial_plan)

    execution_agent_factory = partial(
        ExecutionAgent,
        model,
        task_root=manager.task_root,
        metadata_path=metadata_path,
        config_path=manifest_config_path,
        system_one_config=system_one_config,
        encoding=system["encoding"],
        turn_reminder_threshold=system["turn_reminder_threshold"],
    )
    merge_agent_factory = partial(
        MergeAgent,
        model,
        task_root=manager.task_root,
        turn_reminder_threshold=system["turn_reminder_threshold"],
    )
    takeaway_store: dict[str, str] = {}
    scheduler = Scheduler(
        workspace_manager=manager,
        execution_agent_factory=execution_agent_factory,
        merge_agent_factory=merge_agent_factory,
        planner=planner,
        takeaway_store=takeaway_store,
        graph_checker=checker,
        task_root=manager.task_root,
        dataset_description=dataset_description,
        max_merge_retries=system["max_merge_retries"],
    )

    print("Executing tasks and replanning...", flush=True)
    scheduler.run_until_complete()

    final_plan = checker.current_plan()
    print("\nFinal execution status:")
    for status in ("completed", "failed", "pending"):
        node_ids = [node["node_id"] for node in final_plan if node["status"] == status]
        print(f"{status}: {', '.join(node_ids) if node_ids else 'none'}")
    if all(node["status"] == "completed" for node in final_plan):
        print("All tasks completed.")
    else:
        print("Execution stopped with failed or pending tasks.")

    predecessors = {node_id for node in final_plan for node_id in node["BlockBy"]}
    print("\nCompleted terminal workspaces:")
    for node in final_plan:
        node_id = node["node_id"]
        if node["status"] == "completed" and node_id not in predecessors:
            print(f"{node_id}: {manager.records[node_id]['worktree']}")
    print(f"\nTask directory: {manager.task_root}")
    if preview_server is not None:
        try:
            preview_server.wait()
        finally:
            preview_server.close()


if __name__ == "__main__":
    main()
