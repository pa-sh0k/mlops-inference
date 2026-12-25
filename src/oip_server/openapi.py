"""Hand-built OpenAPI 3.1 document, generated from the model signature.

Request validation is manual (see ``codec``), so the framework cannot derive the
schema. Instead it is written here to describe exactly what the server accepts:
a request is schema-valid if and only if it is accepted, and every status a route
can return is listed.
"""

from __future__ import annotations

from typing import Any

from .codec import ENTITY_INPUT
from .config import SERVER_NAME, Settings
from .model import ModelSignature, TensorSpec

REF = "#/components/schemas/"


def _ref(name: str) -> dict[str, str]:
    return {"$ref": REF + name}


def _json(schema: dict[str, Any], description: str) -> dict[str, Any]:
    return {"description": description, "content": {"application/json": {"schema": schema}}}


def _errors(*statuses: int) -> dict[str, Any]:
    descriptions = {
        400: "Invalid request (malformed JSON or a tensor that does not match the signature)",
        404: "Unknown model or model version (or entity, for feature store requests)",
        413: "Request body too large",
        500: "The stored features of the entity are malformed",
        503: "Model not loaded yet (or the feature store is unavailable)",
    }
    return {str(s): _json(_ref("Error"), descriptions[s]) for s in statuses}


def _nested_array(shape: tuple[int, ...], leaf: dict[str, Any]) -> dict[str, Any]:
    schema = leaf
    for dim in reversed(shape):
        schema = {"type": "array", "minItems": dim, "maxItems": dim, "items": schema}
    return schema


def _input_schema(spec: TensorSpec) -> dict[str, Any]:
    number = {"type": "number"}
    return {
        "type": "object",
        "required": ["name", "datatype", "shape", "data"],
        "properties": {
            "name": {"type": "string", "enum": [spec.name]},
            "datatype": {"type": "string", "enum": [spec.datatype]},
            "shape": {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": len(spec.shape),
                "maxItems": len(spec.shape),
                "const": list(spec.shape),
            },
            "parameters": {
                "allOf": [_ref("Parameters")],
                "not": {"required": ["binary_data_size"]},
                "description": "Accepted and ignored. Binary tensor data is not supported.",
            },
            "data": {
                "description": (
                    f"{spec.size} numbers in row-major order, either flat or nested "
                    f"exactly as the shape {list(spec.shape)}. Any JSON number is "
                    "accepted; pixel intensities are clipped to 0-255 by the model."
                ),
                "anyOf": [
                    {
                        "type": "array",
                        "minItems": spec.size,
                        "maxItems": spec.size,
                        "items": number,
                    },
                    _nested_array(spec.shape, number),
                ],
            },
        },
    }


def _entity_schema() -> dict[str, Any]:
    schema = _input_schema(ENTITY_INPUT)
    schema["properties"]["data"] = {
        "description": "Entity whose stored features are used as the model input.",
        "type": "array",
        "minItems": 1,
        "maxItems": 1,
        "items": {"type": "string"},
    }
    return schema


def _outputs_schema(signature: ModelSignature) -> dict[str, Any]:
    names = [spec.name for spec in signature.outputs]
    item = {
        "type": "object",
        "required": ["name"],
        "properties": {
            "name": {"type": "string", "enum": names},
            "parameters": _ref("Parameters"),
        },
    }
    branches: list[dict[str, Any]] = [{"type": "array", "maxItems": 1, "items": item}]
    if len(names) > 1:
        # Several outputs: each name exactly once (any order).
        branches.append(
            {
                "type": "array",
                "minItems": len(names),
                "maxItems": len(names),
                "items": item,
                "allOf": [
                    {"contains": {"properties": {"name": {"const": name}}}} for name in names
                ],
            }
        )
    return {
        "description": "Outputs to return; absent or empty means all of them.",
        "anyOf": branches,
    }


def _example_image() -> list[int]:
    # A vertical stroke: the model reads it as the digit 1.
    return [255 if 4 <= r <= 23 and 13 <= c <= 15 else 0 for r in range(28) for c in range(28)]


def build_openapi(settings: Settings, signature: ModelSignature) -> dict[str, Any]:
    (spec,) = signature.inputs
    input_schema = _input_schema(spec)
    infer_errors = [400, 404, 413, 503]
    if settings.feature_db_host is not None:
        input_schema = {"oneOf": [input_schema, _entity_schema()]}
        infer_errors.append(500)
    model_name = {
        "name": "model_name",
        "in": "path",
        "required": True,
        "schema": {"type": "string", "enum": [settings.model_name]},
    }
    model_version = {
        "name": "model_version",
        "in": "path",
        "required": True,
        "schema": {"type": "string", "enum": [settings.model_version]},
    }
    infer_body = {
        "required": True,
        "content": {
            "application/json": {
                "schema": _ref("InferenceRequest"),
                "example": {
                    "id": "example-1",
                    "inputs": [
                        {
                            "name": spec.name,
                            "datatype": spec.datatype,
                            "shape": list(spec.shape),
                            "data": _example_image(),
                        }
                    ],
                },
            }
        },
    }

    def infer_operation(op_id: str) -> dict[str, Any]:
        return {
            "post": {
                "tags": ["inference"],
                "summary": "Inference",
                "operationId": op_id,
                "requestBody": infer_body,
                "responses": {
                    "200": _json(_ref("InferenceResponse"), "Inference result"),
                    **_errors(*infer_errors),
                },
            }
        }

    def get(op_id: str, summary: str, tag: str, response: str, *errors: int) -> dict[str, Any]:
        return {
            "get": {
                "tags": [tag],
                "summary": summary,
                "operationId": op_id,
                "responses": {"200": _json(_ref(response), "OK"), **_errors(*errors)},
            }
        }

    def with_params(item: dict[str, Any], *params: dict[str, Any]) -> dict[str, Any]:
        return {"parameters": list(params), **item}

    base = "/v2/models/{model_name}"
    versioned = base + "/versions/{model_version}"
    paths = {
        "/v2/health/live": get("server_live", "Server live", "health", "LiveResponse"),
        "/v2/health/ready": get("server_ready", "Server ready", "health", "ReadyResponse", 503),
        "/v2": get("server_metadata", "Server metadata", "metadata", "ServerMetadata"),
        "/v2/models": get("list_models", "List models", "metadata", "ModelList"),
        "/v2/repository/index": {
            "post": {
                "tags": ["metadata"],
                "summary": "Model repository index",
                "operationId": "repository_index",
                "responses": {"200": _json(_ref("RepositoryIndex"), "OK")},
            }
        },
        base: with_params(
            get("model_metadata", "Model metadata", "metadata", "ModelMetadata", 404, 503),
            model_name,
        ),
        base + "/ready": with_params(
            get("model_ready", "Model ready", "health", "ModelReadyResponse", 404, 503),
            model_name,
        ),
        base + "/infer": with_params(infer_operation("model_infer"), model_name),
        versioned: with_params(
            get(
                "model_version_metadata",
                "Model metadata (version)",
                "metadata",
                "ModelMetadata",
                404,
                503,
            ),
            model_name,
            model_version,
        ),
        versioned + "/ready": with_params(
            get(
                "model_version_ready",
                "Model ready (version)",
                "health",
                "ModelReadyResponse",
                404,
                503,
            ),
            model_name,
            model_version,
        ),
        versioned + "/infer": with_params(
            infer_operation("model_version_infer"), model_name, model_version
        ),
    }

    tensor_metadata = {
        "type": "object",
        "required": ["name", "datatype", "shape"],
        "properties": {
            "name": {"type": "string"},
            "datatype": {"type": "string"},
            "shape": {"type": "array", "items": {"type": "integer"}},
        },
    }
    schemas: dict[str, Any] = {
        "Error": {
            "type": "object",
            "required": ["error"],
            "properties": {"error": {"type": "string"}},
        },
        "Parameters": {
            "type": "object",
            "additionalProperties": {
                "anyOf": [{"type": "string"}, {"type": "number"}, {"type": "boolean"}]
            },
        },
        "LiveResponse": {
            "type": "object",
            "required": ["live"],
            "properties": {"live": {"type": "boolean"}},
        },
        "ReadyResponse": {
            "type": "object",
            "required": ["ready"],
            "properties": {"ready": {"type": "boolean"}},
        },
        "ModelReadyResponse": {
            "type": "object",
            "required": ["name", "ready"],
            "properties": {"name": {"type": "string"}, "ready": {"type": "boolean"}},
        },
        "ServerMetadata": {
            "type": "object",
            "required": ["name", "version", "extensions"],
            "properties": {
                "name": {"type": "string"},
                "version": {"type": "string"},
                "extensions": {"type": "array", "items": {"type": "string"}},
            },
        },
        "ModelList": {
            "type": "object",
            "required": ["models"],
            "properties": {"models": {"type": "array", "items": {"type": "string"}}},
        },
        "RepositoryIndex": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "version", "state", "reason"],
                "properties": {
                    "name": {"type": "string"},
                    "version": {"type": "string"},
                    "state": {"type": "string", "enum": ["READY", "UNAVAILABLE"]},
                    "reason": {"type": "string"},
                },
            },
        },
        "MetadataTensor": tensor_metadata,
        "ModelMetadata": {
            "type": "object",
            "required": ["name", "versions", "platform", "inputs", "outputs"],
            "properties": {
                "name": {"type": "string"},
                "versions": {"type": "array", "items": {"type": "string"}},
                "platform": {"type": "string"},
                "inputs": {"type": "array", "items": _ref("MetadataTensor")},
                "outputs": {"type": "array", "items": _ref("MetadataTensor")},
            },
        },
        "InferenceRequest": {
            "type": "object",
            "required": ["inputs"],
            "properties": {
                "id": {"type": "string", "description": "Echoed back; generated if absent."},
                "parameters": _ref("Parameters"),
                "inputs": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 1,
                    "items": input_schema,
                },
                "outputs": _outputs_schema(signature),
            },
        },
        "ResponseOutput": {
            "type": "object",
            "required": ["name", "datatype", "shape", "data"],
            "properties": {
                "name": {"type": "string", "enum": [s.name for s in signature.outputs]},
                "datatype": {"type": "string"},
                "shape": {"type": "array", "items": {"type": "integer"}},
                "data": {"type": "array", "items": {"type": "number"}},
            },
        },
        "InferenceResponse": {
            "type": "object",
            "required": ["model_name", "model_version", "id", "outputs"],
            "properties": {
                "model_name": {"type": "string"},
                "model_version": {"type": "string"},
                "id": {"type": "string"},
                "parameters": _ref("Parameters"),
                "outputs": {"type": "array", "items": _ref("ResponseOutput")},
            },
        },
    }
    return {
        "openapi": "3.1.0",
        "info": {
            "title": SERVER_NAME,
            "version": settings.service_version,
            "description": (
                "Open Inference Protocol (KServe v2) REST API. Model "
                f"`{settings.model_name}` (version `{settings.model_version}`): input "
                f"`{spec.name}` {spec.datatype} {list(spec.shape)}, outputs "
                + ", ".join(f"`{s.name}` {s.datatype} {list(s.shape)}" for s in signature.outputs)
                + '. Every error response is `{"error": "<message>"}`.'
            ),
            "license": {"name": "Apache-2.0", "identifier": "Apache-2.0"},
        },
        "paths": paths,
        "components": {"schemas": schemas},
    }
