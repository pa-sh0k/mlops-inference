from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from oip_server.config import Settings
from oip_server.rest import create_app
from oip_server.service import InferenceService

INFER = "/v2/models/mnist-mlp/infer"


def wait_ready(client: TestClient, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if client.get("/v2/health/ready").status_code == 200:
            return
        time.sleep(0.02)
    raise AssertionError("server did not become ready")


def make_settings(model_path: Path, **overrides) -> Settings:
    values = {
        "model_path": model_path,
        "service_version": "1.2.3",
        "model_version": "1.2.3",
        "load_interval": 0.02,
    }
    values.update(overrides)
    return Settings(**values)


@pytest.fixture(scope="module")
def client(model_path):
    app = create_app(make_settings(model_path))
    with TestClient(app, raise_server_exceptions=False) as test_client:
        wait_ready(test_client)
        yield test_client


def infer_body(pixels, **extra) -> dict:
    body = {
        "inputs": [
            {"name": "image", "datatype": "FP32", "shape": [1, 1, 28, 28], "data": list(pixels)}
        ]
    }
    body.update(extra)
    return body


def assert_error(response, status: int) -> str:
    assert response.status_code == status, response.text
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    assert set(body) == {"error"} and isinstance(body["error"], str) and body["error"]
    return body["error"]


# ---- success shapes -----------------------------------------------------------------------


def test_health(client):
    assert client.get("/v2/health/live").json() == {"live": True}
    assert client.get("/v2/health/ready").json() == {"ready": True}
    assert client.get("/v2/models/mnist-mlp/ready").json() == {"name": "mnist-mlp", "ready": True}
    response = client.get("/v2/models/mnist-mlp/versions/1.2.3/ready")
    assert response.json() == {"name": "mnist-mlp", "ready": True}


def test_server_metadata(client):
    expected = {"name": "mlops-inference", "version": "1.2.3", "extensions": []}
    assert client.get("/v2").json() == expected
    assert client.get("/v2/").json() == expected


EXPECTED_METADATA = {
    "name": "mnist-mlp",
    "versions": ["1.2.3"],
    "platform": "onnx_onnxv1",
    "inputs": [{"name": "image", "datatype": "FP32", "shape": [1, 1, 28, 28]}],
    "outputs": [
        {"name": "probabilities", "datatype": "FP32", "shape": [1, 10]},
        {"name": "label", "datatype": "INT64", "shape": [1]},
    ],
}


def test_model_metadata(client):
    assert client.get("/v2/models/mnist-mlp").json() == EXPECTED_METADATA
    assert client.get("/v2/models/mnist-mlp/versions/1.2.3").json() == EXPECTED_METADATA


def test_discovery(client):
    assert client.get("/v2/models").json() == {"models": ["mnist-mlp"]}
    assert client.post("/v2/repository/index").json() == [
        {"name": "mnist-mlp", "version": "1.2.3", "state": "READY", "reason": ""}
    ]


def test_infer_response_shape(client, mnist_samples):
    response = client.post(INFER, json=infer_body(mnist_samples[0]["pixels"], id="abc"))
    assert response.status_code == 200
    body = response.json()
    assert body["model_name"] == "mnist-mlp" and body["model_version"] == "1.2.3"
    assert body["id"] == "abc"
    probabilities, label = body["outputs"]
    assert probabilities["name"] == "probabilities" and probabilities["datatype"] == "FP32"
    assert probabilities["shape"] == [1, 10] and len(probabilities["data"]) == 10
    assert sum(probabilities["data"]) == pytest.approx(1.0, abs=1e-5)
    assert label == {"name": "label", "datatype": "INT64", "shape": [1], "data": [7]}


def test_infer_versioned_route_and_generated_id(client, mnist_samples):
    response = client.post(
        "/v2/models/mnist-mlp/versions/1.2.3/infer", json=infer_body(mnist_samples[1]["pixels"])
    )
    assert response.status_code == 200
    assert response.json()["outputs"][1]["data"] == [mnist_samples[1]["label"]]
    assert isinstance(response.json()["id"], str) and response.json()["id"]


def test_infer_matches_model_on_all_fixture_digits(client, model, mnist_samples):
    for sample in mnist_samples:
        response = client.post(INFER, json=infer_body(sample["pixels"]))
        image = np.asarray(sample["pixels"], dtype=np.float32).reshape(1, 1, 28, 28)
        expected = model.run(image)
        outputs = response.json()["outputs"]
        np.testing.assert_allclose(outputs[0]["data"], expected["probabilities"][0], rtol=1e-6)
        assert outputs[1]["data"] == expected["label"].tolist()


def test_infer_nested_data_and_output_selection(client, mnist_samples):
    pixels = mnist_samples[0]["pixels"]
    nested = [[[pixels[r * 28 : (r + 1) * 28] for r in range(28)]]]
    body = infer_body([], outputs=[{"name": "label"}])
    body["inputs"][0]["data"] = nested
    response = client.post(INFER, json=body)
    assert response.status_code == 200
    assert [o["name"] for o in response.json()["outputs"]] == ["label"]


def test_content_type_is_ignored(client, mnist_samples):
    raw = json.dumps(infer_body(mnist_samples[0]["pixels"]))
    for content_type in ("text/plain", "application/octet-stream", "application/x-www-form"):
        response = client.post(INFER, content=raw, headers={"content-type": content_type})
        assert response.status_code == 200


# ---- errors -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"null",
        b"[]",
        b'"x"',
        b"{",
        b"\xff",
        b"NaN",
        b'{"inputs": "image"}',
        b'{"inputs": [{"name": "image", "datatype": "FP32", "shape": [1, 1, 28, 28], '
        b'"data": [1, 2, 3]}]}',
    ],
)
def test_infer_rejects_bad_bodies(client, raw):
    assert_error(client.post(INFER, content=raw), 400)


def test_unknown_model_and_version(client, mnist_samples):
    body = infer_body(mnist_samples[0]["pixels"])
    for path in (
        "/v2/models/other",
        "/v2/models/other/ready",
        "/v2/models/mnist-mlp/versions/9.9.9",
        "/v2/models/mnist-mlp/versions/9.9.9/ready",
    ):
        assert_error(client.get(path), 404)
    assert_error(client.post("/v2/models/other/infer", json=body), 404)
    assert_error(client.post("/v2/models/mnist-mlp/versions/1/infer", json=body), 404)


@pytest.mark.parametrize("path", ["/", "/v1/models", "/v2/models/mnist-mlp/predict", "/v2/x/y"])
def test_unknown_routes(client, path):
    assert_error(client.get(path), 404)


def test_trailing_slashes_are_not_redirected(client):
    response = client.get("/v2/health/live/", follow_redirects=False)
    assert_error(response, 404)


@pytest.mark.parametrize(
    ("method", "path", "allow"),
    [
        ("POST", "/v2/health/live", "GET"),
        ("DELETE", "/v2/models/mnist-mlp", "GET"),
        ("GET", INFER, "POST"),
        ("PUT", INFER, "POST"),
        ("GET", "/v2/repository/index", "POST"),
    ],
)
def test_wrong_method(client, method, path, allow):
    response = client.request(method, path)
    assert_error(response, 405)
    assert response.headers["allow"] == allow


def test_body_too_large(model_path):
    app = create_app(make_settings(model_path, max_body_bytes=2048))
    with TestClient(app) as small:
        wait_ready(small)
        assert_error(small.post(INFER, content=b"[" + b"0," * 2000 + b"0]"), 413)

        def chunks():
            for _ in range(10):
                yield b" " * 1000

        # Chunked upload without Content-Length is cut off once it exceeds the limit.
        assert_error(small.post(INFER, content=chunks()), 413)
        assert_error(small.post(INFER, content=b"{}", headers={"content-length": "999999"}), 413)


def test_unexpected_error_is_500_json(model_path, mnist_samples):
    service = InferenceService(make_settings(model_path))
    app = create_app(service.settings, service)
    with TestClient(app, raise_server_exceptions=False) as broken:
        wait_ready(broken)

        def explode(image):
            raise RuntimeError("boom")

        service.model.run = explode
        response = broken.post(INFER, json=infer_body(mnist_samples[0]["pixels"]))
        assert assert_error(response, 500) == "internal server error"


# ---- lifecycle and configuration ----------------------------------------------------------


def test_not_ready_until_model_appears(tmp_path, model_path, mnist_samples):
    late_path = tmp_path / "models" / "model.safetensors"
    app = create_app(make_settings(late_path))
    with TestClient(app) as late:
        time.sleep(0.1)
        assert late.get("/v2/health/live").status_code == 200
        assert_error(late.get("/v2/health/ready"), 503)
        assert_error(late.get("/v2/models/mnist-mlp/ready"), 503)
        assert_error(late.get("/v2/models/mnist-mlp"), 503)
        assert_error(late.post(INFER, json=infer_body(mnist_samples[0]["pixels"])), 503)
        assert late.get("/v2").status_code == 200
        assert late.post("/v2/repository/index").json()[0]["state"] == "UNAVAILABLE"
        # Unknown names are still 404, not 503.
        assert_error(late.get("/v2/models/other"), 404)

        late_path.parent.mkdir()
        shutil.copy(model_path, late_path)
        wait_ready(late)
        assert late.post(INFER, json=infer_body(mnist_samples[0]["pixels"])).status_code == 200


def test_renamed_model(model_path, mnist_samples):
    app = create_app(make_settings(model_path, model_name="digits_v2", model_version="7"))
    with TestClient(app) as renamed:
        wait_ready(renamed)
        metadata = renamed.get("/v2/models/digits_v2").json()
        assert metadata["name"] == "digits_v2" and metadata["versions"] == ["7"]
        assert renamed.get("/v2/models").json() == {"models": ["digits_v2"]}
        body = infer_body(mnist_samples[0]["pixels"])
        response = renamed.post("/v2/models/digits_v2/versions/7/infer", json=body)
        assert response.json()["model_name"] == "digits_v2"
        assert response.json()["model_version"] == "7"
        assert_error(renamed.post(INFER, json=body), 404)
        assert_error(renamed.get("/v2/models/digits_v2/versions/1.2.3"), 404)


def test_settings_from_env(tmp_path):
    settings = Settings.from_env(
        {
            "MODEL_NAME": "m1",
            "MODEL_PATH": str(tmp_path / "m"),
            "SERVICE_VERSION": "2.0.0",
            "PORT": "9000",
            "WORKERS": "3",
            "ACCESS_LOG": "true",
        }
    )
    assert settings.model_name == "m1" and settings.model_version == "2.0.0"
    assert settings.http_port == 9000 and settings.workers == 3 and settings.access_log
    assert settings.grpc_port is None
    assert Settings.from_env({"HTTP_PORT": "8081", "PORT": "9000"}).http_port == 8081
    assert Settings.from_env({"MODEL_VERSION": "abc"}).model_version == "abc"
    assert 1 <= Settings.from_env({}).workers <= 4


@pytest.mark.parametrize(
    "env",
    [
        {"MODEL_NAME": "a/b"},
        {"MODEL_NAME": ".."},
        {"HTTP_PORT": "http"},
        {"HTTP_PORT": "70000"},
        {"WORKERS": "0"},
        {"ACCESS_LOG": "maybe"},
        {"LOG_LEVEL": "loud"},
        {"GRPC_PORT": "8080"},
    ],
)
def test_settings_reject_bad_values(env):
    with pytest.raises(ValueError):
        Settings.from_env(env)


# ---- property-based, over HTTP ------------------------------------------------------------

json_values = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(max_size=8),
    lambda children: (
        st.lists(children, max_size=4)
        | st.dictionaries(
            st.sampled_from(["inputs", "outputs", "id", "name", "datatype", "shape", "data"])
            | st.text(max_size=4),
            children,
            max_size=5,
        )
    ),
    max_leaves=25,
)
numbers = (
    st.integers(min_value=-(10**30), max_value=10**30)
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.sampled_from([0, 255, -1, 3.4e38, -3.4e38, 1e-45, -0.0, 10**400])
)
http_settings = settings(
    max_examples=150,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)


def _assert_clean(response) -> None:
    assert response.status_code < 500, response.text
    body = response.json()
    if response.status_code >= 400:
        assert isinstance(body.get("error"), str)


@http_settings
@given(st.binary(max_size=300))
def test_http_arbitrary_bytes(client, raw):
    _assert_clean(client.post(INFER, content=raw))


@http_settings
@given(json_values)
def test_http_arbitrary_json(client, value):
    _assert_clean(client.post(INFER, content=json.dumps(value)))
    _assert_clean(client.post(INFER, content=json.dumps({"inputs": [value]})))


@http_settings
@given(st.lists(numbers, min_size=784, max_size=784), st.booleans())
def test_http_valid_requests_succeed(client, values, as_nested):
    data = [[[values[r * 28 : (r + 1) * 28] for r in range(28)]]] if as_nested else values
    body = infer_body([])
    body["inputs"][0]["data"] = data
    response = client.post(INFER, content=json.dumps(body))
    assert response.status_code == 200, response.text
    outputs = response.json()["outputs"]
    assert [(o["name"], o["datatype"], o["shape"]) for o in outputs] == [
        ("probabilities", "FP32", [1, 10]),
        ("label", "INT64", [1]),
    ]
    assert all(np.isfinite(outputs[0]["data"]))
    assert outputs[1]["data"][0] == int(np.argmax(outputs[0]["data"]))
