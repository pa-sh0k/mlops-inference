"""The published schema must describe exactly what the server accepts."""

from __future__ import annotations

import copy
from typing import Any

import pytest
from fastapi.routing import APIRoute
from jsonschema import Draft202012Validator

from oip_server.codec import decode_request
from oip_server.config import Settings
from oip_server.errors import InvalidRequest
from oip_server.model import SIGNATURE
from oip_server.openapi import build_openapi
from oip_server.rest import create_app

SETTINGS = Settings(model_name="mnist-mlp", service_version="1.2.3", model_version="1.2.3")
DOCUMENT = build_openapi(SETTINGS, SIGNATURE)
FLAT = [float(i % 256) for i in range(784)]
NESTED = [[[FLAT[r * 28 : (r + 1) * 28] for r in range(28)]]]
MISSING = object()


def body(tensor: dict[str, Any] | None = None, **top) -> dict[str, Any]:
    image = {"name": "image", "datatype": "FP32", "shape": [1, 1, 28, 28], "data": FLAT}
    for key, value in (tensor or {}).items():
        if value is MISSING:
            image.pop(key)
        else:
            image[key] = value
    return {"inputs": [image], **top}


def replace_value(value: Any) -> list[Any]:
    data = list(FLAT)
    data[10] = value
    return data


VALID = {
    "flat": body(),
    "nested": body({"data": NESTED}),
    "integers": body({"data": [7] * 784}),
    "extreme numbers": body({"data": replace_value(1e300)}),
    "negative numbers": body({"data": replace_value(-5)}),
    "id": body(id="42"),
    "empty id": body(id=""),
    "parameters": body({"parameters": {"a": 1, "b": "x", "c": True}}, parameters={"d": 1.5}),
    "empty outputs": body(outputs=[]),
    "one output": body(outputs=[{"name": "label"}]),
    "both outputs": body(outputs=[{"name": "label"}, {"name": "probabilities"}]),
    "output parameters": body(outputs=[{"name": "label", "parameters": {"x": 1}}]),
    "unknown fields": body({"extra": [1]}, extra={"y": None}),
}
INVALID = {
    "array body": [],
    "string body": "x",
    "null body": None,
    "no inputs": {"id": "1"},
    "inputs object": {"inputs": {}},
    "zero inputs": {"inputs": []},
    "two inputs": {"inputs": body()["inputs"] * 2},
    "input not object": {"inputs": ["image"]},
    "id number": body(id=1),
    "id null": body(id=None),
    "wrong name": body({"name": "input0"}),
    "missing name": body({"name": MISSING}),
    "lowercase datatype": body({"datatype": "fp32"}),
    "other datatype": body({"datatype": "FP64"}),
    "missing datatype": body({"datatype": MISSING}),
    "flat shape": body({"shape": [784]}),
    "wrong shape": body({"shape": [1, 28, 28, 1]}),
    "boolean shape": body({"shape": [True, 1, 28, 28]}),
    "string shape": body({"shape": "1,1,28,28"}),
    "missing shape": body({"shape": MISSING}),
    "missing data": body({"data": MISSING}),
    "783 values": body({"data": FLAT[:-1]}),
    "785 values": body({"data": [*FLAT, 1.0]}),
    "no values": body({"data": []}),
    "half flattened": body({"data": [FLAT]}),
    "ragged": body({"data": [[[*NESTED[0][0][:-1], [1.0]]]]}),
    "too deep": body({"data": [[[[[v] for v in row] for row in NESTED[0][0]]]]}),
    "boolean value": body({"data": replace_value(True)}),
    "string value": body({"data": replace_value("1")}),
    "null value": body({"data": replace_value(None)}),
    "string data": body({"data": "1,2,3"}),
    "parameters array": body(parameters=[]),
    "null parameter": body(parameters={"a": None}),
    "nested parameter": body({"parameters": {"a": {"b": 1}}}),
    "binary tensor": body({"parameters": {"binary_data_size": 3136}}),
    "outputs object": body(outputs={"name": "label"}),
    "outputs null": body(outputs=None),
    "unknown output": body(outputs=[{"name": "logits"}]),
    "nameless output": body(outputs=[{}]),
    "duplicate outputs": body(outputs=[{"name": "label"}, {"name": "label"}]),
    "disguised duplicate": body(outputs=[{"name": "label"}, {"name": "label", "parameters": {}}]),
    "three outputs": body(
        outputs=[{"name": "label"}, {"name": "probabilities"}, {"name": "label"}]
    ),
}


def schema_accepts(value: Any) -> bool:
    schema = {
        "$ref": "#/components/schemas/InferenceRequest",
        "components": DOCUMENT["components"],
    }
    return Draft202012Validator(schema).is_valid(value)


def server_accepts(value: Any) -> bool:
    try:
        decode_request(copy.deepcopy(value), SIGNATURE)
    except InvalidRequest:
        return False
    return True


@pytest.mark.parametrize("name", VALID)
def test_valid_requests_match_schema_and_server(name):
    assert schema_accepts(VALID[name])
    assert server_accepts(VALID[name])


@pytest.mark.parametrize("name", INVALID)
def test_invalid_requests_fail_schema_and_server(name):
    assert not schema_accepts(INVALID[name])
    assert not server_accepts(INVALID[name])


def test_component_schemas_are_valid_json_schema():
    for schema in DOCUMENT["components"]["schemas"].values():
        Draft202012Validator.check_schema(schema)


def test_documented_example_is_accepted_and_reads_as_one(model):
    path = "/v2/models/{model_name}/infer"
    media = DOCUMENT["paths"][path]["post"]["requestBody"]["content"]["application/json"]
    request = decode_request(media["example"], SIGNATURE)
    assert model.run(request.inputs["image"])["label"].tolist() == [1]


def test_signature_constant_matches_loaded_graph(model):
    assert model.signature == SIGNATURE


def test_every_route_is_documented_and_nothing_else():
    app = create_app(SETTINGS)
    assert app.openapi()["paths"] == DOCUMENT["paths"]
    served = {
        (route.path, method.lower())
        for route in app.routes
        if isinstance(route, APIRoute) and route.include_in_schema
        for method in route.methods
    }
    documented = {
        (path, method)
        for path, item in DOCUMENT["paths"].items()
        for method in item
        if method != "parameters"
    }
    assert served == documented
