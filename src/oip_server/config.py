"""Service settings, read from environment variables (standard library only)."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from . import DEFAULT_VERSION

SERVER_NAME = "mlops-inference"
DEFAULT_MODEL_NAME = "mnist-mlp"
DEFAULT_MODEL_PATH = "/opt/model/model.safetensors"
DEFAULT_MAX_BODY_BYTES = 8 * 1024 * 1024
LOG_LEVELS = ("critical", "error", "warning", "info", "debug", "trace")

# RFC 3986 unreserved characters, so the name can be used in URL paths as is.
_URL_SAFE_NAME = re.compile(r"[A-Za-z0-9._~-]+")


class ConfigError(ValueError):
    pass


def available_cpus() -> int:
    """CPUs this process may use: affinity mask, capped by a cgroup v2 CPU quota."""
    try:
        count = len(os.sched_getaffinity(0))
    except AttributeError:  # not available on macOS
        count = os.cpu_count() or 1
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            count = min(count, max(1, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return max(1, count)


def _get(env: Mapping[str, str], name: str) -> str | None:
    value = env.get(name)
    if value is None or value.strip() == "":
        return None
    return value.strip()


def _int(env: Mapping[str, str], name: str, default: int, low: int, high: int) -> int:
    raw = _get(env, name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from None
    if not low <= value <= high:
        raise ConfigError(f"{name} must be between {low} and {high}, got {value}")
    return value


def _bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = _get(env, name)
    if raw is None:
        return default
    lowered = raw.lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"{name} must be a boolean (true/false), got {raw!r}")


def _name(env: Mapping[str, str], name: str, default: str) -> str:
    value = _get(env, name) or default
    if not _URL_SAFE_NAME.fullmatch(value) or value in (".", ".."):
        raise ConfigError(
            f"{name} must contain only letters, digits and '.', '_', '~', '-', got {value!r}"
        )
    return value


@dataclass(frozen=True)
class Settings:
    model_name: str = DEFAULT_MODEL_NAME
    model_path: Path = Path(DEFAULT_MODEL_PATH)
    service_version: str = DEFAULT_VERSION
    model_version: str = DEFAULT_VERSION
    host: str = "0.0.0.0"
    http_port: int = 8080
    grpc_port: int | None = None
    workers: int = 1
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    log_level: str = "info"
    access_log: bool = False
    load_interval: float = 1.0
    feature_db_host: str | None = None
    feature_db_port: int = 6379
    feature_db_username: str | None = None
    feature_db_password: str | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        service_version = _name(env, "SERVICE_VERSION", DEFAULT_VERSION)
        port_var = "HTTP_PORT" if _get(env, "HTTP_PORT") is not None else "PORT"
        grpc_port = _int(env, "GRPC_PORT", 0, 1, 65535) if _get(env, "GRPC_PORT") else None
        log_level = (_get(env, "LOG_LEVEL") or "info").lower()
        if log_level not in LOG_LEVELS:
            raise ConfigError(f"LOG_LEVEL must be one of {', '.join(LOG_LEVELS)}")
        settings = cls(
            model_name=_name(env, "MODEL_NAME", DEFAULT_MODEL_NAME),
            model_path=Path(_get(env, "MODEL_PATH") or DEFAULT_MODEL_PATH),
            service_version=service_version,
            model_version=_name(env, "MODEL_VERSION", service_version),
            host=_get(env, "HOST") or "0.0.0.0",
            http_port=_int(env, port_var, 8080, 1, 65535),
            grpc_port=grpc_port,
            workers=_int(env, "WORKERS", min(4, available_cpus()), 1, 64),
            max_body_bytes=_int(env, "MAX_BODY_BYTES", DEFAULT_MAX_BODY_BYTES, 1024, 1 << 30),
            log_level=log_level,
            access_log=_bool(env, "ACCESS_LOG", False),
            feature_db_host=_get(env, "FEATURE_DB_HOST"),
            feature_db_port=_int(env, "FEATURE_DB_PORT", 6379, 1, 65535),
            feature_db_username=_get(env, "FEATURE_DB_USERNAME"),
            feature_db_password=env.get("FEATURE_DB_PASSWORD") or None,
        )
        if settings.grpc_port is not None and settings.grpc_port == settings.http_port:
            raise ConfigError("GRPC_PORT must differ from the HTTP port")
        return settings
