from __future__ import annotations

import asyncio
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from oip_server.config import Settings
from oip_server.features import encode_command
from oip_server.model import SIGNATURE
from oip_server.openapi import build_openapi
from oip_server.rest import create_app

INFER = "/v2/models/mnist-mlp/infer"


class FakeRedis:
    """A tiny RESP2 server on a background event loop: AUTH and GET only."""

    def __init__(self, username: str = "service", password: str = "secret") -> None:
        self.credentials = (username, password)
        self.data: dict[str, bytes] = {}
        self.mode = "normal"
        self.connections = 0
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        start = asyncio.start_server(self.handle, "127.0.0.1", 0)
        self.server = asyncio.run_coroutine_threadsafe(start, self.loop).result(5)
        self.port = self.server.sockets[0].getsockname()[1]

    async def read_command(self, reader) -> list[str]:
        count = int((await reader.readline())[1:])
        parts = []
        for _ in range(count):
            length = int((await reader.readline())[1:])
            parts.append((await reader.readexactly(length + 2))[:-2].decode())
        return parts

    async def handle(self, reader, writer) -> None:
        self.connections += 1
        authenticated = False
        try:
            while not reader.at_eof():
                command = await self.read_command(reader)
                if self.mode == "hang":
                    await asyncio.sleep(30)
                if self.mode == "garbage":
                    writer.write(b"HTTP/1.1 400 Bad Request\r\n\r\n")
                    break
                if self.mode == "truncate":
                    writer.write(b"$100\r\nabc")
                    break
                if command[0] == "AUTH":
                    authenticated = tuple(command[1:]) == self.credentials
                    ok, bad = b"+OK\r\n", b"-WRONGPASS invalid username-password pair\r\n"
                    writer.write(ok if authenticated else bad)
                elif not authenticated:
                    writer.write(b"-NOAUTH Authentication required.\r\n")
                else:
                    value = self.data.get(command[1])
                    missing = value is None
                    writer.write(b"$-1\r\n" if missing else b"$%d\r\n%s\r\n" % (len(value), value))
                await writer.drain()
        except (ValueError, EOFError, ConnectionError, asyncio.CancelledError):
            pass
        finally:
            writer.close()

    def close(self) -> None:
        async def stop() -> None:
            self.server.close()
            tasks = asyncio.all_tasks() - {asyncio.current_task()}
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        asyncio.run_coroutine_threadsafe(stop(), self.loop).result(5)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(5)
        self.loop.close()


@pytest.fixture
def redis():
    server = FakeRedis()
    yield server
    server.close()


def make_client(model_path, port: int, **overrides) -> TestClient:
    values = {
        "model_path": model_path,
        "load_interval": 0.02,
        "feature_db_host": "127.0.0.1",
        "feature_db_port": port,
        "feature_db_username": "service",
        "feature_db_password": "secret",
    }
    return TestClient(create_app(Settings(**{**values, **overrides})))


def wait_ready(client: TestClient) -> None:
    for _ in range(500):
        if client.get("/v2/health/ready").status_code == 200:
            return
        time.sleep(0.02)
    raise AssertionError("not ready")


def entity_request(entity="demo", **changes) -> dict:
    tensor = {"name": "entity_id", "datatype": "BYTES", "shape": [1], "data": [entity]}
    return {"id": "r", "inputs": [{**tensor, **changes}]}


def label(response) -> int:
    assert response.status_code == 200, response.text
    return next(o for o in response.json()["outputs"] if o["name"] == "label")["data"][0]


def test_entity_request_uses_stored_features(model_path, mnist_samples, redis):
    seven, two = mnist_samples[0], mnist_samples[1]
    redis.data["features:demo"] = json.dumps(seven["pixels"]).encode()
    with make_client(model_path, redis.port) as client:
        wait_ready(client)
        response = client.post(INFER, json=entity_request())
        assert label(response) == 7
        body = response.json()
        assert body["parameters"] == {"entity_id": "demo"} and body["id"] == "r"
        assert body["outputs"][0]["shape"] == [1, 10]

        # Changing the stored features changes the answer to the same request.
        redis.data["features:demo"] = json.dumps(two["pixels"]).encode()
        assert label(client.post(INFER, json=entity_request())) == 2

        only_label = {**entity_request(), "outputs": [{"name": "label"}]}
        assert len(client.post(INFER, json=only_label).json()["outputs"]) == 1

        # Tensors in the request still work, never touch the store, and metadata is the same.
        before = redis.connections
        tensor = {**SIGNATURE.inputs[0].to_dict(), "data": seven["pixels"]}
        response = client.post(INFER, json={"inputs": [tensor]})
        assert label(response) == 7 and "parameters" not in response.json()
        assert redis.connections == before
        metadata = client.get("/v2/models/mnist-mlp").json()
        assert metadata["inputs"] == [SIGNATURE.inputs[0].to_dict()]


def test_store_problems_map_to_statuses(model_path, redis):
    redis.data["features:short"] = b"[1, 2, 3]"
    redis.data["features:text"] = b"not json"
    with make_client(model_path, redis.port) as client:
        wait_ready(client)

        def status(entity="demo") -> int:
            response = client.post(INFER, json=entity_request(entity))
            assert isinstance(response.json()["error"], str)
            return response.status_code

        assert status("nobody") == 404
        assert status("") == 404
        assert status("evil\r\nFLUSHALL\r\n") == 404
        assert status("проверка") == 404
        assert status("short") == 500
        assert status("text") == 500
        for mode in ("garbage", "truncate"):
            redis.mode = mode
            assert status() == 503
        redis.mode = "hang"
        client.app.state.service.feature_store.timeout = 0.2
        started = time.monotonic()
        assert status() == 503
        assert time.monotonic() - started < 2
        # The store never affects readiness.
        assert client.get("/v2/health/ready").status_code == 200


def test_wrong_credentials_and_unreachable_store(model_path, redis):
    redis.data["features:demo"] = b"[]"
    with make_client(model_path, redis.port, feature_db_password="wrong") as client:
        wait_ready(client)
        response = client.post(INFER, json=entity_request())
        assert response.status_code == 503 and "wrong" not in response.text
    port = redis.port
    with make_client(model_path, port, feature_db_password=None) as client:
        wait_ready(client)
        assert client.post(INFER, json=entity_request()).status_code == 503
    with make_client(model_path, 9) as client:
        wait_ready(client)
        assert client.post(INFER, json=entity_request()).status_code == 503


BAD_ENTITY_REQUESTS = [
    entity_request(data=[]),
    entity_request(data=["a", "b"]),
    entity_request(data=[1]),
    entity_request(data=[None]),
    entity_request(data=[["demo"]]),
    entity_request(data="demo"),
    entity_request(datatype="STRING"),
    entity_request(shape=[]),
    entity_request(shape=[1, 1]),
    {"inputs": entity_request()["inputs"] * 2},
]


def test_invalid_entity_requests(model_path, redis):
    settings = Settings(feature_db_host="db")
    document = build_openapi(settings, SIGNATURE)
    schema = {"$ref": "#/components/schemas/InferenceRequest", **document}
    validator = Draft202012Validator(schema)
    tensor = {**SIGNATURE.inputs[0].to_dict(), "data": [0] * 784}
    assert validator.is_valid(entity_request())
    assert validator.is_valid({"inputs": [tensor]})
    with make_client(model_path, redis.port) as client:
        wait_ready(client)
        for body in BAD_ENTITY_REQUESTS:
            assert client.post(INFER, json=body).status_code == 400, body
            assert not validator.is_valid(body), body
    assert redis.connections == 0


def test_entity_input_is_rejected_when_the_store_is_off(model_path):
    with make_client(model_path, 1, feature_db_host=None) as client:
        wait_ready(client)
        response = client.post(INFER, json=entity_request())
        assert response.status_code == 400
        assert "oneOf" not in json.dumps(client.get("/openapi.json").json())


def test_settings_and_command_encoding():
    env = {
        "FEATURE_DB_HOST": "db",
        "FEATURE_DB_PORT": "6380",
        "FEATURE_DB_USERNAME": "u",
        "FEATURE_DB_PASSWORD": " p ",
    }
    settings = Settings.from_env(env)
    assert (settings.feature_db_host, settings.feature_db_port) == ("db", 6380)
    assert (settings.feature_db_username, settings.feature_db_password) == ("u", " p ")
    assert " p " not in repr(settings)
    assert Settings.from_env({}).feature_db_host is None
    assert encode_command("GET", "ключ") == "*2\r\n$3\r\nGET\r\n$8\r\nключ\r\n".encode()
