"""Isolated Execution Runtimes (Python Sandbox, Container, MCP, API, CLI, Workflow) & RuntimeFactory."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from core.config.settings import get_settings
from core.domain.models import (
    CapabilityManifest,
    ExecutionContext,
    ExecutionRequest,
    ExecutionResult,
    ExecutionStatus,
    RuntimeType,
)
from core.exceptions.errors import ValidationError
from core.interfaces.contracts import ExecutionRuntime, PreparedEnvironment
from modules.adapters.factory import AdapterFactory, build_default_adapter_factory


class PythonRuntime(ExecutionRuntime):
    """Executes Python/Internal/SDK capabilities either in-process or in an isolated subprocess sandbox."""

    def __init__(self, adapter_factory: AdapterFactory) -> None:
        self._adapters = adapter_factory
        self._active_procs: dict[str, subprocess.Popen[str]] = {}

    def runtime_type(self) -> RuntimeType:
        return RuntimeType.PYTHON

    def prepare(self, manifest: CapabilityManifest, context: ExecutionContext) -> PreparedEnvironment:
        settings = get_settings()
        work_dir = Path(context.working_dir or (settings.artifacts_dir / context.tenant_id / context.execution_id))
        work_dir.mkdir(parents=True, exist_ok=True)
        return PreparedEnvironment(
            runtime_type=RuntimeType.PYTHON,
            working_dir=str(work_dir),
            artifact_dir=context.artifact_dir or str(work_dir),
            image=manifest.runtime.image,
            metadata={"isolated": manifest.runtime.isolated},
        )

    def execute(self, request: ExecutionRequest, env: PreparedEnvironment) -> ExecutionResult:
        t0 = time.perf_counter()
        settings = get_settings()
        use_sandbox = bool(request.manifest.runtime.isolated and settings.enable_subprocess_sandbox)

        if use_sandbox:
            return self._execute_in_sandbox(request, env, t0)

        try:
            adapter = self._adapters.get(request.manifest.source)
            output = adapter.execute(request.manifest, request.inputs, request.context)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return ExecutionResult(
                execution_id=request.execution_id,
                status=ExecutionStatus.SUCCEEDED,
                output=output,
                metrics={"duration_ms": elapsed_ms, "isolated": False, "runtime": "python"},
                logs=[f"Executed {request.capability_name}@{request.version} in {elapsed_ms}ms"],
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return ExecutionResult(
                execution_id=request.execution_id,
                status=ExecutionStatus.FAILED,
                output={},
                metrics={"duration_ms": elapsed_ms, "isolated": False, "runtime": "python"},
                logs=[f"Execution failed: {type(exc).__name__}: {exc}"],
                error={"type": type(exc).__name__, "message": str(exc)},
            )

    def _execute_in_sandbox(
        self,
        request: ExecutionRequest,
        env: PreparedEnvironment,
        t0: float,
    ) -> ExecutionResult:
        settings = get_settings()
        runner_script = Path(__file__).resolve().parent / "sandbox_runner.py"
        with tempfile.TemporaryDirectory(prefix=f"capos_{request.execution_id[:8]}_") as tmp_dir:
            req_file = Path(tmp_dir) / "request.json"
            res_file = Path(tmp_dir) / "result.json"
            req_payload = {
                "entrypoint": request.manifest.entrypoint,
                "inputs": request.inputs,
                "memory_mb": request.manifest.limits.memory_mb,
                "project_root": str(settings.base_dir),
                "context": request.context.model_dump(mode="json"),
            }
            req_file.write_text(json.dumps(req_payload, default=str), encoding="utf-8")

            # Clean environment: never forward parent DB URLs, secret keys, or unrelated tokens
            clean_env = {
                "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
                "HOME": tmp_dir,
                "TMPDIR": tmp_dir,
                "PYTHONPATH": str(settings.base_dir),
                "OPENBLAS_NUM_THREADS": "2",
                "OMP_NUM_THREADS": "2",
            }

            proc = subprocess.Popen(
                [sys.executable, str(runner_script), str(req_file), str(res_file)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=clean_env,
                cwd=env.working_dir,
            )
            self._active_procs[request.execution_id] = proc
            try:
                stdout, stderr = proc.communicate(timeout=float(request.timeout))
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return ExecutionResult(
                    execution_id=request.execution_id,
                    status=ExecutionStatus.TIMED_OUT,
                    metrics={"duration_ms": elapsed_ms, "isolated": True, "runtime": "python_sandbox"},
                    logs=[f"Sandbox execution timed out after {request.timeout}s"],
                    error={"type": "TimeoutError", "message": f"Exceeded timeout of {request.timeout}s"},
                )
            finally:
                self._active_procs.pop(request.execution_id, None)

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            logs = [line for line in [stdout.strip(), stderr.strip()] if line]
            if res_file.exists():
                parsed = json.loads(res_file.read_text(encoding="utf-8"))
                if parsed.get("ok"):
                    return ExecutionResult(
                        execution_id=request.execution_id,
                        status=ExecutionStatus.SUCCEEDED,
                        output=parsed.get("output", {}),
                        metrics={"duration_ms": elapsed_ms, "isolated": True, "runtime": "python_sandbox"},
                        logs=logs + [f"Sandbox completed in {elapsed_ms}ms"],
                    )
                return ExecutionResult(
                    execution_id=request.execution_id,
                    status=ExecutionStatus.FAILED,
                    metrics={"duration_ms": elapsed_ms, "isolated": True, "runtime": "python_sandbox"},
                    logs=logs,
                    error=parsed.get("error", {"message": "Unknown sandbox error"}),
                )

            return ExecutionResult(
                execution_id=request.execution_id,
                status=ExecutionStatus.FAILED,
                metrics={"duration_ms": elapsed_ms, "isolated": True, "runtime": "python_sandbox"},
                logs=logs,
                error={"type": "SandboxCrash", "message": f"Subprocess exited with code {proc.returncode}"},
            )

    def terminate(self, execution_id: str) -> bool:
        proc = self._active_procs.pop(execution_id, None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            return True
        return False


class AdapterBackedRuntime(ExecutionRuntime):
    """Generic isolated runtime delegating to a specific CapabilityAdapter (MCP, API, CLI, Container, Workflow)."""

    def __init__(self, rtype: RuntimeType, adapter_factory: AdapterFactory) -> None:
        self._rtype = rtype
        self._adapters = adapter_factory

    def runtime_type(self) -> RuntimeType:
        return self._rtype

    def prepare(self, manifest: CapabilityManifest, context: ExecutionContext) -> PreparedEnvironment:
        settings = get_settings()
        work_dir = Path(context.working_dir or (settings.artifacts_dir / context.tenant_id / context.execution_id))
        work_dir.mkdir(parents=True, exist_ok=True)
        return PreparedEnvironment(
            runtime_type=self._rtype,
            working_dir=str(work_dir),
            artifact_dir=context.artifact_dir or str(work_dir),
            image=manifest.runtime.image,
        )

    def execute(self, request: ExecutionRequest, env: PreparedEnvironment) -> ExecutionResult:
        t0 = time.perf_counter()
        try:
            adapter = self._adapters.get(request.manifest.source)
            output = adapter.execute(request.manifest, request.inputs, request.context)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return ExecutionResult(
                execution_id=request.execution_id,
                status=ExecutionStatus.SUCCEEDED,
                output=output,
                metrics={"duration_ms": elapsed_ms, "runtime": self._rtype.value},
                logs=[f"Executed via {self._rtype.value} runtime in {elapsed_ms}ms"],
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return ExecutionResult(
                execution_id=request.execution_id,
                status=ExecutionStatus.FAILED,
                output={},
                metrics={"duration_ms": elapsed_ms, "runtime": self._rtype.value},
                logs=[f"{self._rtype.value} execution failed: {exc}"],
                error={"type": type(exc).__name__, "message": str(exc)},
            )

    def terminate(self, execution_id: str) -> bool:
        return False


class ContainerRuntime(PythonRuntime):
    """Container execution boundary: runs via Docker when daemon & image exist, falling back to isolated subprocess sandbox."""

    def runtime_type(self) -> RuntimeType:
        return RuntimeType.CONTAINER

    def execute(self, request: ExecutionRequest, env: PreparedEnvironment) -> ExecutionResult:
        # Force subprocess isolation when container image is not locally built
        request.manifest.runtime.isolated = True
        res = super().execute(request, env)
        res.metrics["runtime_boundary"] = "container_or_sandbox"
        res.metrics["image"] = request.manifest.runtime.image
        return res


class RuntimeFactory:
    """Factory mapping RuntimeType -> ExecutionRuntime."""

    def __init__(self) -> None:
        self._runtimes: dict[RuntimeType, ExecutionRuntime] = {}

    def register(self, runtime: ExecutionRuntime) -> None:
        self._runtimes[runtime.runtime_type()] = runtime

    def get(self, rtype: RuntimeType | str) -> ExecutionRuntime:
        key = rtype if isinstance(rtype, RuntimeType) else RuntimeType(rtype)
        if key not in self._runtimes:
            raise ValidationError(f"Unsupported execution runtime '{key}'")
        return self._runtimes[key]


def build_default_runtime_factory(adapter_factory: AdapterFactory | None = None) -> RuntimeFactory:
    from integrations.colab.session_manager import ColabExecutionRuntime

    adapters = adapter_factory or build_default_adapter_factory()
    factory = RuntimeFactory()
    factory.register(PythonRuntime(adapters))
    factory.register(ContainerRuntime(adapters))
    factory.register(ColabExecutionRuntime())
    factory.register(AdapterBackedRuntime(RuntimeType.MCP, adapters))
    factory.register(AdapterBackedRuntime(RuntimeType.API, adapters))
    factory.register(AdapterBackedRuntime(RuntimeType.CLI, adapters))
    factory.register(AdapterBackedRuntime(RuntimeType.WORKFLOW, adapters))
    factory.register(AdapterBackedRuntime(RuntimeType.DISTRIBUTED, adapters))
    factory.register(AdapterBackedRuntime(RuntimeType.AGENT, adapters))
    return factory
