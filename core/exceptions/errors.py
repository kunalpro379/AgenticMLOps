"""Structured domain exception hierarchy with standardized API error codes."""

from __future__ import annotations

from typing import Any


class CapabilityOSError(Exception):
    """Base exception for all Capability OS domain errors."""

    error_code: str = "CAPABILITY_OS_ERROR"
    http_status: int = 500

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self, correlation_id: str | None = None) -> dict[str, Any]:
        return {
            "error": {
                "code": self.error_code,
                "message": self.message,
                "correlation_id": correlation_id,
                "details": self.details,
            }
        }


class NotFoundError(CapabilityOSError):
    error_code = "NOT_FOUND"
    http_status = 404


class ConflictError(CapabilityOSError):
    error_code = "CONFLICT"
    http_status = 409


class ValidationError(CapabilityOSError):
    error_code = "VALIDATION_ERROR"
    http_status = 422


class PolicyDeniedError(CapabilityOSError):
    error_code = "POLICY_DENIED"
    http_status = 403


class TenantIsolationError(CapabilityOSError):
    error_code = "CROSS_TENANT_ACCESS_DENIED"
    http_status = 403


class ApprovalRequiredError(CapabilityOSError):
    error_code = "APPROVAL_REQUIRED"
    http_status = 202


class DependencyResolutionError(CapabilityOSError):
    error_code = "DEPENDENCY_RESOLUTION_ERROR"
    http_status = 422


class ExecutionError(CapabilityOSError):
    error_code = "EXECUTION_ERROR"
    http_status = 500


class ExecutionTimeoutError(CapabilityOSError):
    error_code = "EXECUTION_TIMED_OUT"
    http_status = 504


class WorkflowCompilationError(CapabilityOSError):
    error_code = "WORKFLOW_COMPILATION_ERROR"
    http_status = 422


class SecurityViolationError(CapabilityOSError):
    error_code = "SECURITY_VIOLATION"
    http_status = 403


class InsufficientDataSignalError(CapabilityOSError):
    error_code = "INSUFFICIENT_DATA_SIGNAL"
    http_status = 422
