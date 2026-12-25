"""Request validation and response encoding for the OIP JSON (REST) form.

Validation is written by hand on purpose: no type coercion (``"1"`` is not a
number, ``true`` is not 1.0, ``28.0`` is not a dimension), no recursion over
client-controlled nesting, and every rejection is an ``InvalidRequest`` with a
readable message.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import InvalidRequest, preview
from .model import ModelSignature, TensorSpec

# Integers longer than this are not converted to int (CPython limits int parsing
# to 4300 digits, and huge conversions are slow); they become floats instead.
MAX_INT_DIGITS = 300


# Alternative input when a feature store is configured: the server looks the tensor up.
ENTITY_INPUT = TensorSpec("entity_id", "BYTES", (1,))


class JsonBigInt(float):
    """A JSON integer literal too long to parse as int; holds its float value (maybe inf)."""


def _parse_int(text: str) -> int | float:
    if len(text) > MAX_INT_DIGITS:
        return JsonBigInt(text)
    return int(text)


def _reject_constant(name: str) -> None:
    raise InvalidRequest(f"{name} is not valid JSON")


def parse_json(body: bytes) -> Any:
    """Parse a request body as strict JSON (UTF-8, no NaN/Infinity literals)."""
    if not body:
        raise InvalidRequest("request body is empty")
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidRequest("request body is not valid UTF-8") from exc
    try:
        return json.loads(text, parse_int=_parse_int, parse_constant=_reject_constant)
    except RecursionError as exc:
        raise InvalidRequest("request body is nested too deeply") from exc
    except json.JSONDecodeError as exc:
        raise InvalidRequest(
            f"request body is not valid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})"
        ) from exc


def is_number(value: Any) -> bool:
    """JSON number check (excludes booleans, which are ints in Python)."""
    cls = type(value)
    return cls is int or cls is float or cls is JsonBigInt


def is_utf8_string(value: Any) -> bool:
    """A str that can be encoded back to UTF-8 (JSON escapes can produce lone surrogates)."""
    if type(value) is not str:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def check_parameters(value: Any, where: str) -> dict[str, Any]:
    """Validate an OIP ``$parameters`` object: string keys, string/number/boolean values."""
    if type(value) is not dict:
        raise InvalidRequest(f"{where} must be a JSON object")
    for key, item in value.items():
        if not (is_utf8_string(item) or is_number(item) or type(item) is bool):
            raise InvalidRequest(
                f"{where}[{preview(key)}] must be a string, number or boolean, got {preview(item)}"
            )
    return value


@dataclass(frozen=True)
class InferenceRequest:
    """A validated request: either input tensors or the id of an entity with stored features."""

    id: str
    inputs: dict[str, np.ndarray]
    outputs: tuple[str, ...]
    entity_id: str | None = None


def _field(obj: dict[str, Any], name: str, where: str) -> Any:
    if name not in obj:
        raise InvalidRequest(f"{where} is missing required field '{name}'")
    return obj[name]


def decode_tensor_data(data: Any, spec: TensorSpec, where: str) -> np.ndarray:
    """Turn JSON tensor data (flat or nested) into a float32 array of ``spec.shape``."""
    if type(data) is not list:
        raise InvalidRequest(f"{where}.data must be an array")
    if data and type(data[0]) is list:
        # Nested form: walk level by level; each level must match the shape exactly.
        level: list[Any] = [data]
        for depth, dim in enumerate(spec.shape):
            nxt: list[Any] = []
            for node in level:
                if type(node) is not list:
                    raise InvalidRequest(
                        f"{where}.data nesting does not match shape {list(spec.shape)}: "
                        f"expected an array at depth {depth}"
                    )
                if len(node) != dim:
                    raise InvalidRequest(
                        f"{where}.data nesting does not match shape {list(spec.shape)}: "
                        f"array of length {len(node)} at depth {depth}, expected {dim}"
                    )
                nxt.extend(node)
            level = nxt
        values = level
    else:
        values = data
        if len(values) != spec.size:
            raise InvalidRequest(
                f"{where}.data has {len(values)} values, shape {list(spec.shape)} needs {spec.size}"
            )
    for value in values:
        if not is_number(value):
            raise InvalidRequest(f"{where}.data values must be numbers, got {preview(value)}")
    with np.errstate(over="ignore"):
        array = np.array(values, dtype=np.float64).astype(np.float32)
    return array.reshape(spec.shape)


def _decode_input(tensor: Any, index: int, specs: tuple[TensorSpec, ...]) -> tuple[str, Any]:
    where = f"inputs[{index}]"
    if type(tensor) is not dict:
        raise InvalidRequest(f"{where} must be a JSON object")
    name = _field(tensor, "name", where)
    if type(name) is not str:
        raise InvalidRequest(f"{where}.name must be a string")
    spec = next((s for s in specs if s.name == name), None)
    if spec is None:
        expected = " or ".join(f"'{s.name}'" for s in specs)
        raise InvalidRequest(f"unknown input {preview(name)}; expected {expected}")
    where = f"input '{spec.name}'"

    datatype = _field(tensor, "datatype", where)
    if datatype != spec.datatype or type(datatype) is not str:
        raise InvalidRequest(
            f"{where} has datatype {preview(datatype)}, expected '{spec.datatype}'"
        )

    shape = _field(tensor, "shape", where)
    if (
        type(shape) is not list
        or any(type(dim) is not int for dim in shape)
        or tuple(shape) != spec.shape
    ):
        raise InvalidRequest(
            f"{where} has shape {preview(shape)}, expected {list(spec.shape)} "
            "(an array of integers)"
        )

    if "parameters" in tensor:
        parameters = check_parameters(tensor["parameters"], f"{where}.parameters")
        if "binary_data_size" in parameters:
            raise InvalidRequest("binary tensor data is not supported; send JSON 'data'")

    data = _field(tensor, "data", where)
    if spec is ENTITY_INPUT:
        if type(data) is not list or len(data) != 1 or not is_utf8_string(data[0]):
            raise InvalidRequest(f"{where}.data must be an array with one string")
        return spec.name, data[0]
    return spec.name, decode_tensor_data(data, spec, where)


def select_outputs(requested: list[str], signature: ModelSignature) -> tuple[str, ...]:
    """Resolve requested output names (none means all) into model order."""
    known = tuple(spec.name for spec in signature.outputs)
    seen: set[str] = set()
    for name in requested:
        if name not in known:
            names = ", ".join(f"'{n}'" for n in known)
            raise InvalidRequest(f"unknown output {preview(name)}; the model produces {names}")
        if name in seen:
            raise InvalidRequest(f"output '{name}' is requested more than once")
        seen.add(name)
    return tuple(name for name in known if name in seen) if seen else known


def _decode_outputs(value: Any, signature: ModelSignature) -> tuple[str, ...]:
    if type(value) is not list:
        raise InvalidRequest("'outputs' must be an array")
    requested: list[str] = []
    for index, item in enumerate(value):
        where = f"outputs[{index}]"
        if type(item) is not dict:
            raise InvalidRequest(f"{where} must be a JSON object")
        name = _field(item, "name", where)
        if type(name) is not str:
            raise InvalidRequest(f"{where}.name must be a string")
        if "parameters" in item:
            check_parameters(item["parameters"], f"{where}.parameters")
        requested.append(name)
    return select_outputs(requested, signature)


def decode_request(
    payload: Any, signature: ModelSignature, *, allow_entity: bool = False
) -> InferenceRequest:
    """Validate a parsed JSON inference request against the model signature.

    With ``allow_entity`` a single ``entity_id`` input is accepted in place of the
    model inputs.
    """
    if type(payload) is not dict:
        raise InvalidRequest("request body must be a JSON object")

    request_id = payload.get("id")
    if "id" in payload:
        if not is_utf8_string(request_id):
            raise InvalidRequest("'id' must be a string")
    else:
        request_id = str(uuid.uuid4())

    if "parameters" in payload:
        check_parameters(payload["parameters"], "parameters")

    inputs = _field(payload, "inputs", "request")
    if type(inputs) is not list:
        raise InvalidRequest("'inputs' must be an array")
    if len(inputs) != len(signature.inputs):
        raise InvalidRequest(f"expected {len(signature.inputs)} input tensor(s), got {len(inputs)}")
    decoded: dict[str, Any] = {}
    specs = (*signature.inputs, ENTITY_INPUT) if allow_entity else signature.inputs
    for index, tensor in enumerate(inputs):
        name, array = _decode_input(tensor, index, specs)
        if name in decoded:
            raise InvalidRequest(f"input '{name}' is given more than once")
        decoded[name] = array

    outputs = _decode_outputs(payload.get("outputs", []), signature)
    entity_id = decoded.pop(ENTITY_INPUT.name, None)
    return InferenceRequest(id=request_id, inputs=decoded, outputs=outputs, entity_id=entity_id)


def encode_outputs(
    results: dict[str, np.ndarray], requested: tuple[str, ...], signature: ModelSignature
) -> list[dict[str, Any]]:
    encoded = []
    for name in requested:
        spec = signature.output(name)
        array = results[name]
        encoded.append(
            {
                "name": name,
                "datatype": spec.datatype,
                "shape": [int(dim) for dim in array.shape],
                "data": array.ravel().tolist(),
            }
        )
    return encoded


def encode_response(
    *,
    model_name: str,
    model_version: str,
    request_id: str,
    outputs: list[dict[str, Any]],
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    response = {"model_name": model_name, "model_version": model_version, "id": request_id}
    if parameters is not None:
        response["parameters"] = parameters
    response["outputs"] = outputs
    return response
