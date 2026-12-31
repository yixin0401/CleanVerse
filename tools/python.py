"""Persistent Python execution tool used by execution and merge agents."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from cores import SystemOneClientConfig, Tool


_WORKER_SOURCE = r'''import contextlib
import io
import json
import os
import sys
import traceback

metadata_path, config_path, encoding, workspace = json.loads(sys.argv[1])
namespace = {"__name__": "__main__"}
if metadata_path is not None:
    from dataset import Manifest

    namespace["manifest"] = Manifest(metadata_path, config_path, encoding=encoding)

initialization = json.loads(sys.stdin.readline())
if initialization["system_one"] is not None:
    from cores import SystemOneClient, SystemOneClientConfig

    system_one = SystemOneClient(
        SystemOneClientConfig(**initialization["system_one"]),
        task_root=initialization["task_root"],
        session_key=initialization["session_key"],
    )
    namespace["call_judge"] = system_one.decide

for line in sys.stdin:
    request = json.loads(line)
    if request.get("command") == "close":
        break

    code = request["code"]
    stdout = io.StringIO()
    stderr = io.StringIO()
    error = None
    try:
        os.chdir(workspace)
        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                exec(code, namespace, namespace)
        finally:
            os.chdir(workspace)
    except BaseException:
        error = traceback.format_exc()
    response = {"stdout": stdout.getvalue(), "stderr": stderr.getvalue(), "error": error}
    print(json.dumps(response, ensure_ascii=False), flush=True)
'''


class PythonProcessError(RuntimeError):
    """The persistent node Python process stopped or returned invalid data."""


class PersistentPythonProcess:
    """Run code serially in one Python process with a persistent namespace."""

    def __init__(
        self,
        *,
        workspace: str | Path,
        metadata_path: str | Path | None = None,
        config_path: str | Path | None = None,
        encoding: str = "utf-8-sig",
        system_one_config: SystemOneClientConfig | None = None,
        task_root: str | Path | None = None,
        session_key: str | None = None,
    ) -> None:
        if (metadata_path is None) != (config_path is None):
            raise ValueError("metadata_path and config_path must be provided together")
        if system_one_config is not None and (task_root is None or session_key is None):
            raise ValueError("SystemOne requires task_root and session_key")
        initialization = json.dumps(
            {
                "system_one": (
                    asdict(system_one_config) if system_one_config is not None else None
                ),
                "task_root": str(Path(task_root).resolve()) if task_root is not None else None,
                "session_key": session_key,
            },
            ensure_ascii=False,
        )
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        arguments = json.dumps(
            [
                str(Path(metadata_path).resolve()) if metadata_path is not None else None,
                str(Path(config_path).resolve()) if config_path is not None else None,
                encoding,
                str(self.workspace),
            ],
            ensure_ascii=False,
        )
        environment = os.environ.copy()
        environment["PYTHONIOENCODING"] = "utf-8"
        project_root = str(Path(__file__).resolve().parent.parent)
        current_python_path = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = (
            project_root
            if not current_python_path
            else os.pathsep.join([project_root, current_python_path])
        )
        self._process = subprocess.Popen(
            [sys.executable, "-u", "-c", _WORKER_SOURCE, arguments],
            cwd=self.workspace,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=environment,
        )
        self._closed = False
        assert self._process.stdin is not None
        self._process.stdin.write(initialization + "\n")
        self._process.stdin.flush()

    def execute(self, code: str) -> dict[str, str | None]:
        if self._closed:
            raise PythonProcessError("The Python process is closed")
        if not isinstance(code, str):
            raise TypeError("Python tool code must be a string")
        assert self._process.stdin is not None
        assert self._process.stdout is not None
        self._process.stdin.write(json.dumps({"code": code}, ensure_ascii=False) + "\n")
        self._process.stdin.flush()
        line = self._process.stdout.readline()
        if not line:
            error = ""
            if self._process.stderr is not None:
                error = self._process.stderr.read().strip()
            raise PythonProcessError(
                "The Python process stopped" + (f": {error}" if error else "")
            )
        try:
            result = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PythonProcessError("The Python process returned invalid JSON") from exc
        if not isinstance(result, dict) or set(result) != {"stdout", "stderr", "error"}:
            raise PythonProcessError("The Python process returned an invalid result")
        return result

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._process.stdin is not None:
            self._process.stdin.write(json.dumps({"command": "close"}) + "\n")
            self._process.stdin.flush()
            self._process.stdin.close()
        self._process.wait()
        if self._process.stdout is not None:
            self._process.stdout.close()
        if self._process.stderr is not None:
            self._process.stderr.close()

    def __enter__(self) -> PersistentPythonProcess:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()



def create_python_tool(process: PersistentPythonProcess) -> Tool:
    """Create the Python Tool bound to one node's persistent process."""
    return Tool(
        name="python",
        description=(
            "Execute Python code in the current node workspace. The same "
            "process and namespace are reused for every call."
        ),
        parameters={
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
        },
        handler=lambda arguments: process.execute(arguments["code"]),
    )


__all__ = ["PersistentPythonProcess", "PythonProcessError", "create_python_tool"]
