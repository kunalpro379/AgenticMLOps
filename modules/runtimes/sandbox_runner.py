"""Isolated subprocess sandbox worker invoked by PythonRuntime for untrusted/isolated workloads."""

from __future__ import annotations

import importlib
import inspect
import json
import resource
import sys
import traceback
from pathlib import Path
from typing import Any


def _apply_limits(memory_mb: int, timeout_seconds: int = 300) -> None:
    try:
        mem_bytes = max(512, int(memory_mb)) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_DATA, (mem_bytes, mem_bytes))
    except Exception:
        pass
    try:
        cpu_limit = max(5, int(timeout_seconds))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit + 5))
    except Exception:
        pass


def main() -> int:
    if len(sys.argv) < 3:
        sys.stderr.write("Usage: sandbox_runner.py <request_json_path> <result_json_path>\n")
        return 2

    req_path = Path(sys.argv[1])
    res_path = Path(sys.argv[2])

    payload = json.loads(req_path.read_text(encoding="utf-8"))
    entrypoint: str = payload["entrypoint"]
    inputs: dict[str, Any] = payload.get("inputs", {})
    memory_mb: int = int(payload.get("memory_mb", 2048))
    project_root: str = payload.get("project_root", "")

    if project_root and project_root not in sys.path:
        sys.path.insert(0, project_root)

    _apply_limits(memory_mb)

    try:
        mod_name, attr_name = entrypoint.split(":", 1)
        module = importlib.import_module(mod_name)
        fn = getattr(module, attr_name)
        sig = inspect.signature(fn)
        kwargs = dict(inputs)
        if "context" in sig.parameters:
            from core.domain.models import ExecutionContext

            kwargs["context"] = ExecutionContext.model_validate(payload["context"])
        output = fn(**kwargs)
        if not isinstance(output, dict):
            output = {"result": output}
        res_path.write_text(
            json.dumps({"ok": True, "output": output}, default=str),
            encoding="utf-8",
        )
        return 0
    except Exception as exc:
        res_path.write_text(
            json.dumps(
                {
                    "ok": False,
                    "error": {
                        "type": type(exc).__name__,
                        "message": str(exc),
                        "traceback": traceback.format_exc(),
                    },
                },
                default=str,
            ),
            encoding="utf-8",
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
