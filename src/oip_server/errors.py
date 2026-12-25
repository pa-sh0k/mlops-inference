"""Error types shared by the REST and gRPC front ends.

Each error carries the HTTP status and the gRPC status code name it maps to, so
the core never imports either transport.
"""

from __future__ import annotations


class ServiceError(Exception):
    http_status = 500
    grpc_code = "INTERNAL"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InvalidRequest(ServiceError):
    """The client sent something the protocol or the model signature does not allow."""

    http_status = 400
    grpc_code = "INVALID_ARGUMENT"


class NotFound(ServiceError):
    """Unknown model, model version, route or entity."""

    http_status = 404
    grpc_code = "NOT_FOUND"


class PayloadTooLarge(ServiceError):
    http_status = 413
    grpc_code = "RESOURCE_EXHAUSTED"


class Unavailable(ServiceError):
    """The model is not loaded yet (or a backing service is unreachable)."""

    http_status = 503
    grpc_code = "UNAVAILABLE"


class FeatureStoreError(ServiceError):
    """The feature store answered, but the stored value cannot be used."""


def preview(value: object, limit: int = 40) -> str:
    """A short, printable rendering of client-supplied data for error messages."""
    text = repr(value)
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    # repr() of a str escapes lone surrogates, so the result always encodes as UTF-8.
    return text
