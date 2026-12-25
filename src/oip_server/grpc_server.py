"""Opt-in gRPC front end (``GRPC_PORT``): the OIP ``GRPCInferenceService``.

Runs on the same event loop as the REST application and shares its service state,
validation rules and error types.
"""

from __future__ import annotations

import functools
import logging
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import grpc
import numpy as np

from .codec import select_outputs
from .config import Settings
from .datatypes import numpy_dtype
from .errors import InvalidRequest, ServiceError, preview
from .model import ModelSignature, TensorSpec
from .pb import open_inference_grpc_pb2 as pb
from .pb import open_inference_grpc_pb2_grpc as pb_grpc
from .service import InferenceService

log = logging.getLogger("oip_server")

# OIP datatype -> InferTensorContents field that carries it.
CONTENT_FIELDS = {
    "BOOL": "bool_contents",
    "INT8": "int_contents",
    "INT16": "int_contents",
    "INT32": "int_contents",
    "INT64": "int64_contents",
    "UINT8": "uint_contents",
    "UINT16": "uint_contents",
    "UINT32": "uint_contents",
    "UINT64": "uint64_contents",
    "FP32": "fp32_contents",
    "FP64": "fp64_contents",
}


def _decode_values(tensor: Any, raw: bytes | None, spec: TensorSpec) -> np.ndarray:
    dtype = numpy_dtype(spec.datatype)
    where = f"input '{spec.name}'"
    if raw is not None:
        if tensor.HasField("contents"):
            raise InvalidRequest(f"{where} has both contents and raw_input_contents")
        expected = spec.size * dtype.itemsize
        if len(raw) != expected:
            raise InvalidRequest(f"{where} has {len(raw)} raw bytes, expected {expected}")
        values = np.frombuffer(raw, dtype=dtype)
    else:
        field = CONTENT_FIELDS[spec.datatype]
        contents = getattr(tensor.contents, field)
        if len(contents) != spec.size:
            raise InvalidRequest(
                f"{where} has {len(contents)} values in {field}, "
                f"shape {list(spec.shape)} needs {spec.size}"
            )
        values = np.array(contents, dtype=dtype)
    if not np.all(np.isfinite(values)):
        raise InvalidRequest(f"{where} contains NaN or infinite values")
    return values.reshape(spec.shape)


def decode_inputs(request: Any, signature: ModelSignature) -> dict[str, np.ndarray]:
    if len(request.inputs) != len(signature.inputs):
        raise InvalidRequest(
            f"expected {len(signature.inputs)} input tensor(s), got {len(request.inputs)}"
        )
    raw = request.raw_input_contents
    if raw and len(raw) != len(request.inputs):
        raise InvalidRequest("raw_input_contents must have one entry per input tensor")
    decoded: dict[str, np.ndarray] = {}
    for index, tensor in enumerate(request.inputs):
        spec = next((s for s in signature.inputs if s.name == tensor.name), None)
        if spec is None:
            expected = ", ".join(f"'{s.name}'" for s in signature.inputs)
            raise InvalidRequest(
                f"unknown input {preview(tensor.name)}; the model expects {expected}"
            )
        if tensor.datatype != spec.datatype:
            raise InvalidRequest(
                f"input '{spec.name}' has datatype {preview(tensor.datatype)}, "
                f"expected '{spec.datatype}'"
            )
        if tuple(tensor.shape) != spec.shape:
            raise InvalidRequest(
                f"input '{spec.name}' has shape {preview(list(tensor.shape))}, "
                f"expected {list(spec.shape)}"
            )
        decoded[spec.name] = _decode_values(tensor, raw[index] if raw else None, spec)
    return decoded


def _handler(method: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    """Translate service errors into gRPC statuses."""

    @functools.wraps(method)
    async def wrapped(self: Any, request: Any, context: grpc.aio.ServicerContext) -> Any:
        try:
            return await method(self, request, context)
        except ServiceError as exc:
            code, message = grpc.StatusCode[exc.grpc_code], exc.message
        except Exception:
            log.exception("unhandled error in %s", method.__name__)
            code, message = grpc.StatusCode.INTERNAL, "internal server error"
        await context.abort(code, message)

    return wrapped


class InferenceServicer(pb_grpc.GRPCInferenceServiceServicer):
    def __init__(self, service: InferenceService) -> None:
        self.service = service

    @_handler
    async def ServerLive(self, request, context):
        return pb.ServerLiveResponse(live=True)

    @_handler
    async def ServerReady(self, request, context):
        return pb.ServerReadyResponse(ready=self.service.ready)

    @_handler
    async def ModelReady(self, request, context):
        self.service.check_model(request.name, request.version or None)
        return pb.ModelReadyResponse(ready=self.service.ready)

    @_handler
    async def ServerMetadata(self, request, context):
        return pb.ServerMetadataResponse(**self.service.server_metadata())

    @_handler
    async def ModelMetadata(self, request, context):
        metadata = self.service.model_metadata(request.name, request.version or None)
        return pb.ModelMetadataResponse(**metadata)

    @_handler
    async def ModelInfer(self, request, context):
        self.service.check_model(request.model_name, request.model_version or None)
        model = self.service.require_model()
        inputs = decode_inputs(request, model.signature)
        names = select_outputs([output.name for output in request.outputs], model.signature)
        results = model.run(inputs[model.signature.inputs[0].name])

        response = pb.ModelInferResponse(
            model_name=self.service.settings.model_name,
            model_version=self.service.settings.model_version,
            id=request.id or str(uuid.uuid4()),
        )
        for name in names:
            spec, array = model.signature.output(name), results[name]
            output = response.outputs.add(name=name, datatype=spec.datatype, shape=array.shape)
            if request.raw_input_contents:
                raw = array.astype(numpy_dtype(spec.datatype), copy=False).tobytes()
                response.raw_output_contents.append(raw)
            else:
                getattr(output.contents, CONTENT_FIELDS[spec.datatype]).extend(array.ravel())
        return response


async def start_grpc_server(service: InferenceService, settings: Settings) -> grpc.aio.Server:
    server = grpc.aio.server(
        options=[
            # Several worker processes share the port.
            ("grpc.so_reuseport", 1),
            ("grpc.max_receive_message_length", settings.max_body_bytes),
        ]
    )
    pb_grpc.add_GRPCInferenceServiceServicer_to_server(InferenceServicer(service), server)
    port = server.add_insecure_port(f"{settings.host}:{settings.grpc_port}")
    await server.start()
    log.info("gRPC server listening on %s:%s", settings.host, port)
    return server
