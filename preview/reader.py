"""Incrementally read only DAG snapshots and the four allowed Agent log folders."""

from __future__ import annotations

import json
import re
from pathlib import Path
from threading import RLock
from uuid import uuid4


STAGES = ("decompose", "plan", "execute", "merge")


class PreviewDataReader:
    def __init__(
        self, root: str | Path, default_run: str | None = None, model_name: str = "",
    ):
        self.root = Path(root).resolve()
        self.default_run = default_run
        self.model_name = model_name
        self._files: dict[Path, dict] = {}
        self._lock = RLock()

    def _path(self, *parts: str) -> Path:
        if any(not re.fullmatch(r"[\w.-]+", part) or part in {".", ".."} for part in parts):
            raise ValueError("Invalid log path")
        path = self.root.joinpath(*parts)
        # Do not follow symlinks/junctions out of the allowed directory tree.
        if path.resolve() != path:
            raise ValueError("Linked preview paths are not allowed")
        return path

    def _read(self, path: Path) -> dict:
        """Cache complete lines; never consume a writer's unfinished UTF-8 tail."""
        with self._lock:
            try:
                stat = path.stat()
            except FileNotFoundError:
                self._files.pop(path, None)
                return {"rows": [], "cursor": 0, "revision": "missing", "warnings": [], "mtime": 0}
            cached = self._files.get(path)
            signature = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
            if cached and cached["signature"] == signature:
                return cached
            if (not cached or cached["signature"][0] != stat.st_ino
                    or stat.st_size < cached["signature"][1]
                    or stat.st_size == cached["signature"][1]):
                cached = {"rows": [], "cursor": 0, "offset": 0,
                          "revision": uuid4().hex, "warnings": []}
            with path.open("rb") as stream:
                stream.seek(cached["offset"])
                for raw in stream:
                    if not raw.endswith(b"\n"):
                        break
                    cached["offset"] += len(raw)
                    cached["cursor"] += 1
                    try:
                        value = json.loads(raw.decode("utf-8-sig"), parse_constant=self._reject_constant)
                        cached["rows"].append({"index": cached["cursor"], "value": value})
                    except (UnicodeError, ValueError):
                        cached["warnings"].append(f"{path.name}: invalid JSON at line {cached['cursor']}")
            cached.update(signature=signature, mtime=stat.st_mtime)
            self._files[path] = cached
            return cached

    @staticmethod
    def _reject_constant(value: str):
        raise ValueError(f"Invalid JSON constant: {value}")

    @staticmethod
    def _is_graph(value) -> bool:
        return isinstance(value, list) and all(
            isinstance(node, dict) and isinstance(node.get("node_id"), str)
            and isinstance(node.get("operation"), str)
            and isinstance(node.get("instruction"), str)
            and isinstance(node.get("expected_result"), str)
            and node.get("status") in {"pending", "completed", "failed"}
            and isinstance(node.get("BlockBy"), list)
            and all(isinstance(item, str) for item in node["BlockBy"])
            for node in value
        ) and len({node["node_id"] for node in value}) == len(value)

    def _run(self, run_id: str) -> dict:
        directory = self._path(run_id)
        if not directory.is_dir():
            raise FileNotFoundError("Run does not exist")
        dag = self._read(self._path(run_id, "dags.jsonl"))
        snapshots = []
        warnings = list(dag["warnings"])
        for row in dag["rows"]:
            if self._is_graph(row["value"]):
                snapshots.append({"index": row["index"], "nodes": row["value"]})
            else:
                warnings.append(f"dags.jsonl: invalid graph at line {row['index']}")
        sessions = []
        title = "Data curation workflow"
        for stage in STAGES:
            folder = self._path(run_id, "logs", stage)
            for path in sorted(folder.glob("*.jsonl")):
                try:
                    path = self._path(run_id, "logs", stage, path.name)
                    log = self._read(path)
                except (OSError, ValueError):
                    continue
                messages = [row for row in log["rows"] if self._is_message(row["value"])]
                sessions.append({"id": f"{stage}/{path.stem}", "stage": stage,
                                 "name": path.stem, "count": len(messages),
                                 "updated_at": log["mtime"],
                                 "source": f"logs/{stage}/{path.name}"})
                warnings.extend(log["warnings"])
                if stage == "decompose":
                    request = next((row["value"]["content"] for row in messages
                                    if row["value"]["role"] == "user"), "")
                    request = request.removeprefix("Start processing the following user request:").strip()
                    if request:
                        title = request.splitlines()[0][:160]
        latest = snapshots[-1]["nodes"] if snapshots else []
        counts = {status: sum(node["status"] == status for node in latest)
                  for status in ("completed", "failed", "pending")}
        status = ("completed" if latest and counts["completed"] == len(latest)
                  else "failed" if counts["failed"] else "pending")
        return {"id": run_id, "title": title, "status": status, "counts": counts,
                "model_name": self.model_name,
                "updated_at": max([dag["mtime"], *[s["updated_at"] for s in sessions]]),
                "sessions": sessions, "snapshots": snapshots, "cursor": dag["cursor"],
                "revision": dag["revision"], "warnings": warnings}

    @staticmethod
    def _is_message(value) -> bool:
        return (isinstance(value, dict) and value.get("role") in {"system", "user", "assistant"}
                and isinstance(value.get("content"), str))

    def runs(self) -> dict:
        with self._lock:
            items = []
            if self.root.exists():
                for directory in self.root.iterdir():
                    try:
                        if directory.is_dir():
                            run = self._run(directory.name)
                            if run["sessions"] or run["snapshots"] or run["id"] == self.default_run:
                                items.append({k: v for k, v in run.items()
                                              if k not in {"snapshots", "sessions", "warnings", "revision"}})
                    except (OSError, ValueError):
                        continue
            items.sort(key=lambda run: (run["id"] == self.default_run, run["updated_at"]), reverse=True)
            return {"default_run": self.default_run, "runs": items}

    def run(self, run_id: str, after: int = 0, revision: str = "") -> dict:
        with self._lock:
            run = self._run(run_id)
            run["reset"] = revision != run["revision"] or after > run["cursor"]
            if not run["reset"]:
                run["snapshots"] = [s for s in run["snapshots"] if s["index"] > after]
            return run

    def messages(self, run_id: str, stage: str, name: str, after: int = 0, revision: str = "") -> dict:
        if stage not in STAGES:
            raise ValueError("Unknown Agent stage")
        self._path(run_id)
        with self._lock:
            log = self._read(self._path(run_id, "logs", stage, name + ".jsonl"))
            reset = revision != log["revision"] or after > log["cursor"]
            messages = [{"index": row["index"], **row["value"]} for row in log["rows"]
                        if self._is_message(row["value"]) and (reset or row["index"] > after)]
            return {"messages": messages, "cursor": log["cursor"], "revision": log["revision"],
                    "reset": reset, "warnings": log["warnings"]}
