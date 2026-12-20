from __future__ import annotations

import contextlib
import copy
import json

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from oip_server.codec import decode_request, encode_outputs, parse_json
from oip_server.errors import InvalidRequest
from oip_server.model import ModelSignature, TensorSpec

SIGNATURE = ModelSignature(
    inputs=(TensorSpec("image", "FP32", (1, 1, 28, 28)),),
    outputs=(TensorSpec("probabilities", "FP32", (1, 10)), TensorSpec("label", "INT64", (1,))),
)
FLAT = [float(i % 256) for i in range(784)]


def nested(values: list) -> list:
    return [[[values[r * 28 : (r + 1) * 28] for r in range(28)]]]


def request(**overrides) -> dict:
    body = {
        "id": "req-1",
        "inputs": [{"name": "image", "datatype": "FP32", "shape": [1, 1, 28, 28], "data": FLAT}],
    }
    tensor_overrides = overrides.pop("tensor", {})
    body["inputs"][0].update(tensor_overrides)
    body.update(overrides)
    return body


def decode(body) -> np.ndarray:
    return decode_request(body, SIGNATURE).inputs["image"]


def rejects(body, match: str | None = None) -> None:
    with pytest.raises(InvalidRequest, match=match):
        decode_request(body, SIGNATURE)


# ---- parse_json ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        (b"", "empty"),
        (b"\xff\xfe{}", "UTF-8"),
        (b'{"inputs": [', "not valid JSON"),
        (b"NaN", "NaN"),
        (b'{"a": Infinity}', "Infinity"),
        (b"[-Infinity]", "Infinity"),
        (b"[" * 10_000 + b"]" * 10_000, "nested too deeply"),
    ],
)
def test_parse_json_rejects(raw, match):
    with pytest.raises(InvalidRequest, match=match):
        parse_json(raw)


def test_parse_json_accepts_any_number_literal():
    values = parse_json(b"[1e400, -1e400, -0.0, 1e-45, " + b"9" * 400 + b"]")
    assert values[0] == float("inf") and values[1] == float("-inf")
    assert values[4] == float("inf")


# ---- top level ----------------------------------------------------------------------------


def test_accepts_flat_data():
    array = decode(request())
    assert array.dtype == np.float32 and array.shape == (1, 1, 28, 28)
    assert array.ravel().tolist() == FLAT


def test_accepts_nested_data_with_same_result():
    assert np.array_equal(decode(request(tensor={"data": nested(FLAT)})), decode(request()))


@pytest.mark.parametrize("body", [[], "x", 1, None, True])
def test_rejects_non_object_body(body):
    rejects(body, "JSON object")


def test_id_is_echoed_or_generated():
    assert decode_request(request(), SIGNATURE).id == "req-1"
    body = request()
    del body["id"]
    generated = decode_request(body, SIGNATURE).id
    assert isinstance(generated, str) and generated


@pytest.mark.parametrize("bad_id", [1, None, True, [], {}, "\ud800"])
def test_rejects_non_string_id(bad_id):
    rejects(request(id=bad_id), "'id'")


def test_unknown_fields_are_ignored():
    body = request(extra={"x": 1}, tensor={"extra": [1, 2]})
    assert decode(body).shape == (1, 1, 28, 28)


# ---- inputs -------------------------------------------------------------------------------


def test_rejects_missing_inputs():
    body = request()
    del body["inputs"]
    rejects(body, "missing required field 'inputs'")


def test_rejects_zero_and_two_inputs():
    rejects(request(inputs=[]), "expected 1 input tensor")
    two = request()
    two["inputs"].append(copy.deepcopy(two["inputs"][0]))
    rejects(two, "expected 1 input tensor")


@pytest.mark.parametrize("inputs", [{}, "image", None])
def test_rejects_non_array_inputs(inputs):
    rejects(request(inputs=inputs), "'inputs' must be an array")


def test_rejects_non_object_tensor():
    rejects(request(inputs=[[1, 2]]), "must be a JSON object")


@pytest.mark.parametrize("field", ["name", "datatype", "shape", "data"])
def test_rejects_missing_tensor_field(field):
    body = request()
    del body["inputs"][0][field]
    rejects(body, f"missing required field '{field}'")


@pytest.mark.parametrize("name", ["input0", "IMAGE", 1, None])
def test_rejects_wrong_input_name(name):
    rejects(request(tensor={"name": name}), "input")


@pytest.mark.parametrize("datatype", ["fp32", "FP64", "INT64", "BYTES", 1, None, ["FP32"]])
def test_rejects_wrong_datatype(datatype):
    rejects(request(tensor={"datatype": datatype}), "datatype")


@pytest.mark.parametrize(
    "shape",
    [
        [1, 1, 28, 28.0],
        [1.0, 1, 28, 28],
        [True, 1, 28, 28],
        [1, 1, -28, 28],
        [1, 784],
        [784],
        [1, 1, 28, 28, 1],
        [],
        "1,1,28,28",
        None,
        [1, 1, "28", 28],
    ],
)
def test_rejects_wrong_shape(shape):
    rejects(request(tensor={"shape": shape}), "shape")


# ---- tensor data --------------------------------------------------------------------------


@pytest.mark.parametrize("count", [0, 1, 783, 785, 1568])
def test_rejects_wrong_value_count(count):
    rejects(request(tensor={"data": [0.0] * count}), "values")


def test_rejects_ragged_nesting():
    data = nested(FLAT)
    data[0][0][5] = data[0][0][5][:-1]
    rejects(request(tensor={"data": data}), "length 27 at depth 3")


def test_rejects_partially_flattened_nesting():
    rejects(request(tensor={"data": [FLAT]}), "depth 1")
    rejects(request(tensor={"data": [[FLAT]]}), "depth 2")


def test_rejects_nesting_deeper_than_shape():
    data = nested([[v] for v in FLAT])  # five levels
    rejects(request(tensor={"data": data}), "numbers")


def test_rejects_extremely_deep_nesting():
    raw = (
        b'{"inputs":[{"name":"image","datatype":"FP32","shape":[1,1,28,28],"data":'
        + b"[" * 10_000
        + b"]" * 10_000
        + b"}]}"
    )
    with pytest.raises(InvalidRequest):
        decode_request(parse_json(raw), SIGNATURE)


@pytest.mark.parametrize("data", [None, "1,2,3", {"0": 1}, 5])
def test_rejects_non_array_data(data):
    rejects(request(tensor={"data": data}), "must be an array")


@pytest.mark.parametrize("bad", [True, False, "1", "1.5", None, {}, [1]])
def test_rejects_non_number_values(bad):
    data = list(FLAT)
    data[100] = bad
    rejects(request(tensor={"data": data}), "numbers")
    rejects(request(tensor={"data": nested(data)}), "numbers")


@pytest.mark.parametrize(
    ("literal", "expected"),
    [
        (b"1e400", np.inf),
        (b"-1e400", -np.inf),
        (b"3.4e38", np.float32(3.4e38)),
        (b"1e39", np.inf),
        (b"-0.0", 0.0),
        (b"1e-45", np.float32(1e-45)),
        (b"9" * 400, np.inf),
        (b"-" + b"9" * 400, -np.inf),
        (b"255", 255.0),
        (b"-7", -7.0),
    ],
)
def test_accepts_any_json_number(literal, expected):
    raw = (
        b'{"inputs":[{"name":"image","datatype":"FP32","shape":[1,1,28,28],"data":['
        + literal
        + b","
        + b",".join([b"0"] * 783)
        + b"]}]}"
    )
    array = decode_request(parse_json(raw), SIGNATURE).inputs["image"]
    assert array.ravel()[0] == expected


def test_negative_zero_keeps_sign_bit():
    data = list(FLAT)
    data[0] = -0.0
    assert np.signbit(decode(request(tensor={"data": data})).ravel()[0])


# ---- parameters ---------------------------------------------------------------------------


def test_accepts_parameters():
    body = request(
        parameters={"a": "x", "b": 1, "c": 2.5, "d": True},
        tensor={"parameters": {"content_type": "np"}},
        outputs=[{"name": "label", "parameters": {"x": False}}],
    )
    assert decode_request(body, SIGNATURE).outputs == ("label",)


@pytest.mark.parametrize("params", [[], "x", None, 1, {"a": None}, {"a": [1]}, {"a": {}}])
def test_rejects_bad_parameters(params):
    rejects(request(parameters=params), "parameters")
    rejects(request(tensor={"parameters": params}), "parameters")


def test_rejects_binary_tensor_data():
    rejects(request(tensor={"parameters": {"binary_data_size": 3136}}), "binary")


# ---- requested outputs --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("outputs", "expected"),
    [
        (None, ("probabilities", "label")),
        ([], ("probabilities", "label")),
        ([{"name": "label"}], ("label",)),
        ([{"name": "probabilities"}], ("probabilities",)),
        ([{"name": "label"}, {"name": "probabilities"}], ("probabilities", "label")),
    ],
)
def test_output_selection(outputs, expected):
    body = request() if outputs is None else request(outputs=outputs)
    assert decode_request(body, SIGNATURE).outputs == expected


@pytest.mark.parametrize(
    ("outputs", "match"),
    [
        ([{"name": "logits"}], "unknown output"),
        ([{"name": "label"}, {"name": "label"}], "more than once"),
        ([{"name": 1}], "name must be a string"),
        ([{}], "missing required field 'name'"),
        (["label"], "JSON object"),
        ({"name": "label"}, "must be an array"),
        (None, "must be an array"),
    ],
)
def test_rejects_bad_outputs(outputs, match):
    rejects(request(outputs=outputs), match)


# ---- response encoding --------------------------------------------------------------------


def test_encode_outputs_flattens_and_orders():
    results = {
        "probabilities": np.full((1, 10), 0.1, dtype=np.float32),
        "label": np.array([3], dtype=np.int64),
    }
    encoded = encode_outputs(results, ("probabilities", "label"), SIGNATURE)
    assert [o["name"] for o in encoded] == ["probabilities", "label"]
    assert encoded[0]["datatype"] == "FP32" and encoded[0]["shape"] == [1, 10]
    assert encoded[1] == {"name": "label", "datatype": "INT64", "shape": [1], "data": [3]}
    json.dumps(encoded, allow_nan=False)


# ---- property-based -----------------------------------------------------------------------

json_scalars = (
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(max_size=10)
)
json_values = st.recursive(
    json_scalars,
    lambda children: (
        st.lists(children, max_size=5) | st.dictionaries(st.text(max_size=8), children, max_size=5)
    ),
    max_leaves=30,
)
field_names = st.sampled_from(
    ["id", "inputs", "outputs", "parameters", "name", "datatype", "shape", "data"]
)
near_requests = st.recursive(
    json_scalars | st.just("image") | st.just("FP32") | st.just([1, 1, 28, 28]),
    lambda children: (
        st.lists(children, max_size=4)
        | st.dictionaries(field_names | st.text(max_size=4), children, max_size=6)
    ),
    max_leaves=40,
)
numbers = (
    st.integers(min_value=-(10**400), max_value=10**400)
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.sampled_from([0, 255, -1, 3.4e38, -3.4e38, 1e-45, -0.0])
)


def _check_decode(body) -> None:
    try:
        array = decode_request(body, SIGNATURE).inputs["image"]
    except InvalidRequest:
        return
    assert array.dtype == np.float32 and array.shape == (1, 1, 28, 28)


@settings(max_examples=500, suppress_health_check=[HealthCheck.too_slow])
@given(json_values)
def test_arbitrary_json_is_accepted_or_rejected_cleanly(body):
    _check_decode(body)


@settings(max_examples=500, suppress_health_check=[HealthCheck.too_slow])
@given(near_requests)
def test_request_shaped_json_is_accepted_or_rejected_cleanly(body):
    _check_decode(body)
    _check_decode({"inputs": [body]})


@settings(max_examples=300)
@given(st.binary(max_size=200))
def test_arbitrary_bytes_parse_or_reject_cleanly(raw):
    with contextlib.suppress(InvalidRequest):
        parse_json(raw)


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(numbers, min_size=784, max_size=784), st.booleans())
def test_any_numbers_in_valid_layout_are_accepted(values, as_nested):
    data = nested(values) if as_nested else values
    raw = json.dumps(request(tensor={"data": data})).encode()
    array = decode_request(parse_json(raw), SIGNATURE).inputs["image"]
    assert array.shape == (1, 1, 28, 28) and not np.isnan(array).any()
