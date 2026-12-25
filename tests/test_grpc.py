from __future__ import annotations

import asyncio
import socket

import grpc
import numpy as np
import pytest

from oip_server.config import Settings
from oip_server.grpc_server import start_grpc_server
from oip_server.pb import open_inference_grpc_pb2 as pb
from oip_server.pb import open_inference_grpc_pb2_grpc as pb_grpc
from oip_server.service import InferenceService


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def call(model_path, scenario, *, load: bool = True):
    """Run ``scenario(stub)`` against a real server on a local port."""

    async def main():
        settings = Settings(
            model_path=model_path,
            service_version="1.2.3",
            model_version="1.2.3",
            host="127.0.0.1",
            grpc_port=free_port(),
        )
        service = InferenceService(settings)
        if load:
            service.try_load()
        server = await start_grpc_server(service, settings)
        try:
            async with grpc.aio.insecure_channel(f"127.0.0.1:{settings.grpc_port}") as channel:
                return await scenario(pb_grpc.GRPCInferenceServiceStub(channel))
        finally:
            await server.stop(grace=None)

    return asyncio.run(main())


def infer_request(values: np.ndarray, *, raw: bool = False, **changes) -> pb.ModelInferRequest:
    tensor = {"name": "image", "datatype": "FP32", "shape": [1, 1, 28, 28]}
    tensor.update(changes.pop("tensor", {}))
    request = pb.ModelInferRequest(**{"model_name": "mnist-mlp", "id": "r1", **changes})
    item = request.inputs.add(**tensor)
    if raw:
        request.raw_input_contents.append(values.astype("<f4").tobytes())
    else:
        item.contents.fp32_contents.extend(values.ravel().tolist())
    return request


def test_health_and_metadata(model_path):
    async def scenario(stub):
        assert (await stub.ServerLive(pb.ServerLiveRequest())).live
        assert (await stub.ServerReady(pb.ServerReadyRequest())).ready
        assert (await stub.ModelReady(pb.ModelReadyRequest(name="mnist-mlp"))).ready
        server = await stub.ServerMetadata(pb.ServerMetadataRequest())
        assert (server.name, server.version) == ("mlops-inference", "1.2.3")
        request = pb.ModelMetadataRequest(name="mnist-mlp", version="1.2.3")
        model = await stub.ModelMetadata(request)
        assert list(model.versions) == ["1.2.3"]
        assert [(t.name, t.datatype, list(t.shape)) for t in model.inputs] == [
            ("image", "FP32", [1, 1, 28, 28])
        ]
        assert [(t.name, t.datatype, list(t.shape)) for t in model.outputs] == [
            ("probabilities", "FP32", [1, 10]),
            ("label", "INT64", [1]),
        ]

    call(model_path, scenario)


@pytest.mark.parametrize("raw", [False, True])
def test_infer_answers_in_the_representation_of_the_request(model_path, model, digit_image, raw):
    expected = model.run(digit_image)

    async def scenario(stub):
        response = await stub.ModelInfer(infer_request(digit_image, raw=raw))
        assert (response.model_name, response.model_version) == ("mnist-mlp", "1.2.3")
        assert response.id == "r1"
        assert [o.name for o in response.outputs] == ["probabilities", "label"]
        if raw:
            probabilities = np.frombuffer(response.raw_output_contents[0], "<f4")
            label = np.frombuffer(response.raw_output_contents[1], "<i8")
            assert not any(o.HasField("contents") for o in response.outputs)
        else:
            probabilities = np.array(response.outputs[0].contents.fp32_contents, "<f4")
            label = np.array(response.outputs[1].contents.int64_contents)
            assert not response.raw_output_contents
        np.testing.assert_array_equal(probabilities, expected["probabilities"][0])
        assert label.tolist() == expected["label"].tolist() == [7]

    call(model_path, scenario)


def test_output_selection_and_generated_id(model_path, digit_image):
    async def scenario(stub):
        request = infer_request(digit_image, id="")
        request.outputs.add(name="label")
        response = await stub.ModelInfer(request)
        assert [o.name for o in response.outputs] == ["label"] and response.id

    call(model_path, scenario)


def test_errors(model_path, digit_image):
    nan = digit_image.copy()
    nan[0, 0, 3, 3] = np.nan
    infinite = digit_image.copy()
    infinite[0, 0, 3, 3] = np.inf
    short_raw = infer_request(digit_image, raw=True)
    short_raw.raw_input_contents[0] = short_raw.raw_input_contents[0][:-1]
    both = infer_request(digit_image, raw=True)
    both.inputs[0].contents.fp32_contents.append(1.0)
    two_inputs = infer_request(digit_image)
    two_inputs.inputs.add(name="image")
    extra_raw = infer_request(digit_image, raw=True)
    extra_raw.raw_input_contents.append(b"")
    unknown_output = infer_request(digit_image)
    unknown_output.outputs.add(name="logits")
    invalid = [
        infer_request(digit_image.ravel()[:-1]),
        infer_request(nan),
        infer_request(nan, raw=True),
        infer_request(infinite),
        infer_request(digit_image, tensor={"name": "x"}),
        infer_request(digit_image, tensor={"datatype": "FP64"}),
        infer_request(digit_image, tensor={"shape": [784]}),
        short_raw,
        both,
        two_inputs,
        extra_raw,
        unknown_output,
        pb.ModelInferRequest(model_name="mnist-mlp"),
    ]
    missing = [
        infer_request(digit_image, model_name="other"),
        infer_request(digit_image, model_version="9"),
    ]

    async def code(awaitable) -> grpc.StatusCode:
        with pytest.raises(grpc.aio.AioRpcError) as caught:
            await awaitable
        assert caught.value.details()
        return caught.value.code()

    async def scenario(stub):
        for request in invalid:
            assert await code(stub.ModelInfer(request)) == grpc.StatusCode.INVALID_ARGUMENT
        for request in missing:
            assert await code(stub.ModelInfer(request)) == grpc.StatusCode.NOT_FOUND
        unknown = pb.ModelMetadataRequest(name="other")
        assert await code(stub.ModelMetadata(unknown)) == grpc.StatusCode.NOT_FOUND
        unknown = pb.ModelReadyRequest(name="other")
        assert await code(stub.ModelReady(unknown)) == grpc.StatusCode.NOT_FOUND
        # The server still works afterwards.
        assert (await stub.ModelInfer(infer_request(digit_image))).id == "r1"

    call(model_path, scenario)


def test_not_ready_before_the_model_is_loaded(model_path, digit_image):
    async def scenario(stub):
        assert (await stub.ServerLive(pb.ServerLiveRequest())).live
        assert not (await stub.ServerReady(pb.ServerReadyRequest())).ready
        assert not (await stub.ModelReady(pb.ModelReadyRequest(name="mnist-mlp"))).ready
        with pytest.raises(grpc.aio.AioRpcError) as caught:
            await stub.ModelInfer(infer_request(digit_image))
        assert caught.value.code() == grpc.StatusCode.UNAVAILABLE

    call(model_path, scenario, load=False)
