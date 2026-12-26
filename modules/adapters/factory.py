"""Universal Capability Adapters (Python, Internal, MCP, OpenAPI, CLI, SDK) & AdapterFactory."""

from __future__ import annotations

import importlib
import inspect
import json
import shlex
import subprocess
from typing import Any, Callable
from urllib.parse import urlparse

import httpx

from core.config.settings import get_settings
from core.domain.models import (
    CapabilityManifest,
    CapabilitySourceType,
    ExecutionContext,
    NetworkSpec,
    RuntimeSpec,
    RuntimeType,
    ValidationReport,
)
from core.exceptions.errors import ExecutionError, SecurityViolationError, ValidationError
from core.interfaces.contracts import CapabilityAdapter

# Allowlisted CLI binaries to prevent arbitrary command execution
ALLOWED_CLI_BINARIES: frozenset[str] = frozenset(
    {"echo", "python3", "dvc", "mlflow", "wc", "head", "jq", "sha256sum"}
)


def _import_callable(entrypoint: str) -> Callable[..., Any]:
    if ":" not in entrypoint:
        raise ValidationError(f"Entrypoint '{entrypoint}' must be formatted as 'module.path:callable'")
    mod_name, attr_name = entrypoint.split(":", 1)
    module = importlib.import_module(mod_name)
    fn = getattr(module, attr_name, None)
    if fn is None or not callable(fn):
        raise ValidationError(f"Callable '{attr_name}' not found in module '{mod_name}'")
    return fn


def _validate_egress_url(url: str, allowed_domains: list[str]) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise SecurityViolationError(f"Unsupported URL scheme '{parsed.scheme}'")
    host = (parsed.hostname or "").lower()
    if not host:
        raise SecurityViolationError("Target URL missing hostname")

    # Block cloud metadata SSRF unconditionally
    if host in ("169.254.169.254", "metadata.google.internal", "169.254.170.2"):
        raise SecurityViolationError(f"Blocked SSRF to metadata host '{host}'")

    settings = get_settings()
    if host in ("localhost", "127.0.0.1", "::1"):
        if not settings.allow_localhost_egress_in_dev and host not in allowed_domains:
            raise SecurityViolationError(f"Blocked loopback egress to '{host}'")

    if allowed_domains:
        if not any(host == d.lower() or host.endswith("." + d.lower()) for d in allowed_domains):
            raise SecurityViolationError(
                f"Host '{host}' is not in capability network.allowed_domains",
                details={"host": host, "allowed_domains": allowed_domains},
            )


class PythonAdapter(CapabilityAdapter):
    """Discovers and executes approved Python package/module callables."""

    def source_type(self) -> CapabilitySourceType:
        return CapabilitySourceType.PYTHON

    def discover(self, source_config: dict[str, Any]) -> list[CapabilityManifest]:
        module_name = source_config.get("module")
        if not module_name:
            raise ValidationError("Python source_config requires 'module'")
        mod = importlib.import_module(module_name)
        category = source_config.get("category", "python.custom")
        manifests: list[CapabilityManifest] = []
        target_names = source_config.get("functions")

        for name, obj in inspect.getmembers(mod, inspect.isfunction):
            if name.startswith("_"):
                continue
            if target_names and name not in target_names:
                continue
            if obj.__module__ != mod.__name__:
                continue
            sig = inspect.signature(obj)
            props: dict[str, Any] = {}
            req: list[str] = []
            for p_name, param in sig.parameters.items():
                if p_name in ("context", "ctx"):
                    continue
                props[p_name] = {"type": "string"}
                if param.default is inspect.Parameter.empty:
                    req.append(p_name)
            manifests.append(
                CapabilityManifest(
                    name=f"{source_config.get('prefix', mod.__name__.split('.')[-1])}_{name}",
                    version="1.0.0",
                    source=CapabilitySourceType.PYTHON,
                    category=category,
                    description=(inspect.getdoc(obj) or f"Python function {module_name}:{name}").strip(),
                    tags=[CapabilitySourceType.PYTHON.value, module_name.split(".")[-1]],
                    runtime=RuntimeSpec(type=RuntimeType.PYTHON, isolated=bool(source_config.get("isolated", False))),
                    entrypoint=f"{module_name}:{name}",
                    input_schema={"type": "object", "properties": props, "required": req},
                    output_schema={"type": "object"},
                )
            )
        return manifests

    def validate(self, manifest: CapabilityManifest) -> ValidationReport:
        errors: list[str] = []
        if not manifest.entrypoint:
            errors.append("Python capability requires 'entrypoint'")
        else:
            try:
                _import_callable(manifest.entrypoint)
            except Exception as exc:
                errors.append(str(exc))
        return ValidationReport(valid=len(errors) == 0, errors=errors)

    def execute(
        self,
        manifest: CapabilityManifest,
        inputs: dict[str, Any],
        context: ExecutionContext,
    ) -> dict[str, Any]:
        fn = _import_callable(manifest.entrypoint or "")
        sig = inspect.signature(fn)
        kwargs = dict(inputs)
        if "context" in sig.parameters:
            kwargs["context"] = context
        result = fn(**kwargs)
        return result if isinstance(result, dict) else {"result": result}


class InternalToolAdapter(PythonAdapter):
    """Executes internal platform capabilities through the same normalized Python contract."""

    def source_type(self) -> CapabilitySourceType:
        return CapabilitySourceType.INTERNAL


class OpenAPIAdapter(CapabilityAdapter):
    """Imports OpenAPI 3.x specs into capabilities and invokes REST endpoints with egress checks."""

    def source_type(self) -> CapabilitySourceType:
        return CapabilitySourceType.OPENAPI

    def discover(self, source_config: dict[str, Any]) -> list[CapabilityManifest]:
        spec = source_config.get("spec")
        if spec is None and source_config.get("spec_url"):
            url = source_config["spec_url"]
            _validate_egress_url(url, source_config.get("allowed_domains", []))
            resp = httpx.get(url, timeout=15.0)
            resp.raise_for_status()
            spec = resp.json()
        if not isinstance(spec, dict):
            raise ValidationError("OpenAPI source_config requires 'spec' dict or 'spec_url'")

        servers = spec.get("servers") or []
        base_url = source_config.get("base_url") or (servers[0].get("url") if servers else "")
        allowed_domains = list(source_config.get("allowed_domains", []))
        if base_url:
            host = urlparse(base_url).hostname
            if host and host not in allowed_domains:
                allowed_domains.append(host)

        prefix = source_config.get("name", spec.get("info", {}).get("title", "api")).lower().replace(" ", "_")
        manifests: list[CapabilityManifest] = []
        for path, path_item in (spec.get("paths") or {}).items():
            if not isinstance(path_item, dict):
                continue
            for method, op in path_item.items():
                if method.lower() not in ("get", "post", "put", "patch", "delete"):
                    continue
                op_id = op.get("operationId") or f"{method}_{path.strip('/').replace('/', '_')}"
                clean_name = f"{prefix}_{op_id}".replace("-", "_").lower()
                input_props: dict[str, Any] = {}
                required: list[str] = []
                for param in op.get("parameters", []):
                    p_name = param.get("name")
                    if p_name:
                        input_props[p_name] = param.get("schema", {"type": "string"})
                        if param.get("required"):
                            required.append(p_name)
                if "requestBody" in op:
                    input_props["body"] = {"type": "object"}

                manifests.append(
                    CapabilityManifest(
                        name=clean_name,
                        version=str(spec.get("info", {}).get("version", "1.0.0")),
                        source=CapabilitySourceType.OPENAPI,
                        category=source_config.get("category", "integrations.openapi"),
                        description=op.get("summary") or op.get("description") or f"{method.upper()} {path}",
                        tags=["openapi", method.lower(), prefix],
                        runtime=RuntimeSpec(
                            type=RuntimeType.API,
                            openapi_base_url=base_url,
                            http_method=method.upper(),
                            http_path=path,
                        ),
                        permissions=source_config.get("permissions", ["api.invoke"]),
                        network=NetworkSpec(allowed_domains=allowed_domains, allow_egress=True),
                        input_schema={"type": "object", "properties": input_props, "required": required},
                        output_schema={"type": "object"},
                    )
                )
        return manifests

    def validate(self, manifest: CapabilityManifest) -> ValidationReport:
        errors: list[str] = []
        if not manifest.runtime.openapi_base_url:
            errors.append("OpenAPI capability requires runtime.openapi_base_url")
        if not manifest.runtime.http_path or not manifest.runtime.http_method:
            errors.append("OpenAPI capability requires runtime.http_method and runtime.http_path")
        return ValidationReport(valid=len(errors) == 0, errors=errors)

    def execute(
        self,
        manifest: CapabilityManifest,
        inputs: dict[str, Any],
        context: ExecutionContext,
    ) -> dict[str, Any]:
        base = (manifest.runtime.openapi_base_url or "").rstrip("/")
        path = manifest.runtime.http_path or "/"
        params = dict(inputs)
        body = params.pop("body", None)
        for key in list(params.keys()):
            token = "{" + key + "}"
            if token in path:
                path = path.replace(token, str(params.pop(key)))
        url = f"{base}{path}"
        _validate_egress_url(url, manifest.network.allowed_domains)

        headers = {"X-Correlation-ID": context.correlation_id or context.execution_id}
        if "api_key" in context.resolved_credentials:
            headers["Authorization"] = f"Bearer {context.resolved_credentials['api_key']}"

        method = (manifest.runtime.http_method or "GET").upper()
        with httpx.Client(timeout=float(manifest.limits.timeout_seconds)) as client:
            resp = client.request(method, url, params=params or None, json=body, headers=headers)
            resp.raise_for_status()
            try:
                data = resp.json()
            except Exception:
                data = {"text": resp.text}
        return {"status_code": resp.status_code, "data": data}


class MCPAdapter(CapabilityAdapter):
    """Connects to MCP servers (JSON-RPC / local definitions) and normalizes MCP tools."""

    def source_type(self) -> CapabilitySourceType:
        return CapabilitySourceType.MCP

    def discover(self, source_config: dict[str, Any]) -> list[CapabilityManifest]:
        server_name = source_config.get("name", "mcp_server")
        server_url = source_config.get("endpoint") or source_config.get("mcp_server_url", "")
        tools = source_config.get("tools")

        if tools is None and server_url:
            _validate_egress_url(server_url, source_config.get("allowed_domains", []))
            payload = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
            resp = httpx.post(server_url, json=payload, timeout=15.0)
            resp.raise_for_status()
            body = resp.json()
            tools = (body.get("result") or {}).get("tools", [])

        if not isinstance(tools, list):
            raise ValidationError("MCP source_config requires 'tools' list or reachable MCP JSON-RPC 'endpoint'")

        allowed_domains = list(source_config.get("allowed_domains", []))
        if server_url:
            host = urlparse(server_url).hostname
            if host and host not in allowed_domains:
                allowed_domains.append(host)

        manifests: list[CapabilityManifest] = []
        for tool in tools:
            t_name = tool.get("name")
            if not t_name:
                continue
            manifests.append(
                CapabilityManifest(
                    name=f"mcp_{server_name}_{t_name}".lower().replace("-", "_"),
                    version="1.0.0",
                    source=CapabilitySourceType.MCP,
                    category=source_config.get("category", "integrations.mcp"),
                    description=tool.get("description") or f"MCP tool {t_name} from {server_name}",
                    tags=["mcp", server_name, t_name],
                    runtime=RuntimeSpec(type=RuntimeType.MCP, mcp_server_url=server_url),
                    entrypoint=t_name,
                    permissions=source_config.get("permissions", ["mcp.invoke"]),
                    network=NetworkSpec(allowed_domains=allowed_domains, allow_egress=bool(server_url)),
                    input_schema=tool.get("inputSchema") or {"type": "object", "properties": {}},
                    output_schema={"type": "object"},
                    metadata={"mcp_server_name": server_name, "mcp_tool_name": t_name},
                )
            )
        return manifests

    def validate(self, manifest: CapabilityManifest) -> ValidationReport:
        errors: list[str] = []
        if not manifest.entrypoint:
            errors.append("MCP capability requires entrypoint set to MCP tool name")
        return ValidationReport(valid=len(errors) == 0, errors=errors)

    def execute(
        self,
        manifest: CapabilityManifest,
        inputs: dict[str, Any],
        context: ExecutionContext,
    ) -> dict[str, Any]:
        server_url = manifest.runtime.mcp_server_url
        tool_name = manifest.entrypoint or manifest.name
        if not server_url:
            # Built-in loopback handler for mock/local MCP definitions during offline testing
            return {
                "mcp_tool": tool_name,
                "status": "invoked_local_stub",
                "arguments": inputs,
                "execution_id": context.execution_id,
            }
        _validate_egress_url(server_url, manifest.network.allowed_domains)
        rpc_req = {
            "jsonrpc": "2.0",
            "id": context.execution_id,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": inputs},
        }
        with httpx.Client(timeout=float(manifest.limits.timeout_seconds)) as client:
            resp = client.post(server_url, json=rpc_req)
            resp.raise_for_status()
            data = resp.json()
        if "error" in data and data["error"]:
            raise ExecutionError(f"MCP tool error: {data['error']}")
        return data.get("result", data)


class CLIAdapter(CapabilityAdapter):
    """Executes strictly allowlisted CLI commands without shell injection."""

    def source_type(self) -> CapabilitySourceType:
        return CapabilitySourceType.CLI

    def discover(self, source_config: dict[str, Any]) -> list[CapabilityManifest]:
        commands = source_config.get("commands", [])
        manifests: list[CapabilityManifest] = []
        for cmd_cfg in commands:
            binary = cmd_cfg.get("binary", "")
            if binary not in ALLOWED_CLI_BINARIES:
                raise SecurityViolationError(f"CLI binary '{binary}' is not in ALLOWED_CLI_BINARIES")
            manifests.append(
                CapabilityManifest(
                    name=cmd_cfg["name"],
                    version=cmd_cfg.get("version", "1.0.0"),
                    source=CapabilitySourceType.CLI,
                    category=cmd_cfg.get("category", "tools.cli"),
                    description=cmd_cfg.get("description", f"Allowlisted CLI command {binary}"),
                    tags=["cli", binary],
                    runtime=RuntimeSpec(
                        type=RuntimeType.CLI,
                        command=[binary] + list(cmd_cfg.get("base_args", [])),
                    ),
                    permissions=cmd_cfg.get("permissions", ["cli.exec"]),
                    input_schema=cmd_cfg.get(
                        "input_schema",
                        {
                            "type": "object",
                            "properties": {"args": {"type": "array", "items": {"type": "string"}}},
                        },
                    ),
                    output_schema={"type": "object"},
                )
            )
        return manifests

    def validate(self, manifest: CapabilityManifest) -> ValidationReport:
        errors: list[str] = []
        cmd = manifest.runtime.command or []
        if not cmd:
            errors.append("CLI capability requires runtime.command")
        elif cmd[0] not in ALLOWED_CLI_BINARIES:
            errors.append(f"Binary '{cmd[0]}' is not allowlisted")
        return ValidationReport(valid=len(errors) == 0, errors=errors)

    def execute(
        self,
        manifest: CapabilityManifest,
        inputs: dict[str, Any],
        context: ExecutionContext,
    ) -> dict[str, Any]:
        cmd = list(manifest.runtime.command or [])
        if not cmd or cmd[0] not in ALLOWED_CLI_BINARIES:
            raise SecurityViolationError("Attempted to run non-allowlisted CLI binary")
        extra_args = inputs.get("args", [])
        if isinstance(extra_args, str):
            extra_args = shlex.split(extra_args)
        full_cmd = cmd + [str(a) for a in extra_args]
        completed = subprocess.run(
            full_cmd,
            capture_output=True,
            text=True,
            timeout=manifest.limits.timeout_seconds,
            shell=False,
            env={"PATH": "/usr/local/bin:/usr/bin:/bin"},
        )
        if completed.returncode != 0:
            raise ExecutionError(
                f"CLI exited with code {completed.returncode}: {completed.stderr.strip()}"
            )
        stdout = completed.stdout.strip()
        try:
            parsed = json.loads(stdout)
            return {"stdout": stdout, "parsed": parsed, "returncode": 0}
        except Exception:
            return {"stdout": stdout, "returncode": 0}


class SDKAdapter(PythonAdapter):
    """Wraps external SDK client methods under the unified CapabilityAdapter interface."""

    def source_type(self) -> CapabilitySourceType:
        return CapabilitySourceType.SDK


class AdapterFactory:
    """Registry/factory mapping CapabilitySourceType -> CapabilityAdapter without if/else sprawl."""

    def __init__(self) -> None:
        self._adapters: dict[CapabilitySourceType, CapabilityAdapter] = {}

    def register(self, adapter: CapabilityAdapter) -> None:
        self._adapters[adapter.source_type()] = adapter

    def get(self, source: CapabilitySourceType | str) -> CapabilityAdapter:
        key = source if isinstance(source, CapabilitySourceType) else CapabilitySourceType(source)
        if key not in self._adapters:
            raise ValidationError(f"Unsupported capability source '{key}'")
        return self._adapters[key]

    def supported_sources(self) -> list[str]:
        return [s.value for s in self._adapters]


def build_default_adapter_factory() -> AdapterFactory:
    factory = AdapterFactory()
    factory.register(PythonAdapter())
    factory.register(InternalToolAdapter())
    factory.register(OpenAPIAdapter())
    factory.register(MCPAdapter())
    factory.register(CLIAdapter())
    factory.register(SDKAdapter())
    return factory
