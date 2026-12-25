"""FastAPI application: the OIP v2 REST endpoints.

Handlers read the raw body and validate it with the hand-written codec, so the
framework never coerces types. Every non-2xx response is ``{"error": "..."}``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .codec import parse_json
from .config import SERVER_NAME, Settings
from .errors import PayloadTooLarge, ServiceError
from .model import SIGNATURE
from .openapi import build_openapi
from .service import InferenceService

log = logging.getLogger("oip_server")


def error_response(
    status: int, message: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status, headers=headers)


# An oversized upload is read and discarded up to this many times the limit before the
# 413 is sent; closing earlier would reset the connection and hide the response.
DRAIN_FACTOR = 8


async def read_body(request: Request, limit: int) -> bytes:
    """Read the request body, refusing anything larger than ``limit`` bytes."""
    declared = request.headers.get("content-length")
    too_large = declared is not None and declared.isdecimal() and int(declared[:20]) > limit
    chunks: list[bytes] = []
    received = 0
    async for chunk in request.stream():
        received += len(chunk)
        if received > limit:
            too_large = True
            chunks.clear()
        if received > limit * DRAIN_FACTOR:
            break
        if not too_large:
            chunks.append(chunk)
    if too_large:
        raise PayloadTooLarge(f"request body is larger than {limit} bytes")
    return b"".join(chunks)


def _configure_logging(level: str) -> None:
    numeric = logging.DEBUG if level == "trace" else getattr(logging, level.upper())
    log.setLevel(numeric)
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s:     %(name)s: %(message)s"))
        log.addHandler(handler)
        log.propagate = False


def create_app(
    settings: Settings | None = None, service: InferenceService | None = None
) -> FastAPI:
    settings = settings or Settings.from_env()
    _configure_logging(settings.log_level)
    service = service or InferenceService(settings)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        loader = asyncio.create_task(service.load_until_ready())
        grpc_server = None
        if settings.grpc_port is not None:
            from .grpc_server import start_grpc_server

            grpc_server = await start_grpc_server(service, settings)
        try:
            yield
        finally:
            loader.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await loader
            if grpc_server is not None:
                await grpc_server.stop(grace=1)

    app = FastAPI(
        title=SERVER_NAME,
        version=settings.service_version,
        description=(
            "Open Inference Protocol (KServe v2) REST API serving the "
            f"`{settings.model_name}` model."
        ),
        redirect_slashes=False,
        lifespan=lifespan,
    )
    app.state.service = service
    app.state.settings = settings
    # Replace the framework-derived schema with the exact hand-built one.
    openapi_document = build_openapi(settings, SIGNATURE)
    app.openapi = lambda: openapi_document

    # ---- error handling: one JSON shape for every failure ----------------------------

    @app.exception_handler(ServiceError)
    async def service_error(_: Request, exc: ServiceError) -> JSONResponse:
        return error_response(exc.http_status, exc.message)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return error_response(exc.status_code, str(exc.detail), headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return error_response(400, "invalid request")

    @app.exception_handler(Exception)
    async def unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error", exc_info=exc)
        return error_response(500, "internal server error")

    # ---- health ------------------------------------------------------------------------

    @app.get("/v2/health/live", tags=["health"])
    async def server_live() -> JSONResponse:
        return JSONResponse({"live": True})

    @app.get("/v2/health/ready", tags=["health"])
    async def server_ready() -> JSONResponse:
        if not service.ready:
            return error_response(503, f"model '{settings.model_name}' is not loaded yet")
        return JSONResponse({"ready": True})

    @app.get("/v2/models/{model_name}/ready", tags=["health"])
    async def model_ready(model_name: str) -> JSONResponse:
        return JSONResponse(service.model_ready(model_name))

    @app.get("/v2/models/{model_name}/versions/{model_version}/ready", tags=["health"])
    async def model_version_ready(model_name: str, model_version: str) -> JSONResponse:
        return JSONResponse(service.model_ready(model_name, model_version))

    # ---- metadata ----------------------------------------------------------------------

    @app.get("/v2", tags=["metadata"])
    async def server_metadata() -> JSONResponse:
        return JSONResponse(service.server_metadata())

    @app.get("/v2/", tags=["metadata"], include_in_schema=False)
    async def server_metadata_slash() -> JSONResponse:
        return JSONResponse(service.server_metadata())

    @app.get("/v2/models", tags=["metadata"])
    async def list_models() -> JSONResponse:
        return JSONResponse({"models": [settings.model_name]})

    @app.post("/v2/repository/index", tags=["metadata"])
    async def repository_index() -> JSONResponse:
        return JSONResponse(service.model_index())

    @app.get("/v2/models/{model_name}", tags=["metadata"])
    async def model_metadata(model_name: str) -> JSONResponse:
        return JSONResponse(service.model_metadata(model_name))

    @app.get("/v2/models/{model_name}/versions/{model_version}", tags=["metadata"])
    async def model_version_metadata(model_name: str, model_version: str) -> JSONResponse:
        return JSONResponse(service.model_metadata(model_name, model_version))

    # ---- inference ---------------------------------------------------------------------

    async def infer(request: Request, model_name: str, model_version: str | None) -> Any:
        # Consume the body first so that every answer leaves the connection reusable.
        body = await read_body(request, settings.max_body_bytes)
        service.check_model(model_name, model_version)
        service.require_model()
        return JSONResponse(await service.infer(parse_json(body)))

    @app.post("/v2/models/{model_name}/infer", tags=["inference"])
    async def model_infer(model_name: str, request: Request) -> JSONResponse:
        return await infer(request, model_name, None)

    @app.post("/v2/models/{model_name}/versions/{model_version}/infer", tags=["inference"])
    async def model_version_infer(
        model_name: str, model_version: str, request: Request
    ) -> JSONResponse:
        return await infer(request, model_name, model_version)

    return app
