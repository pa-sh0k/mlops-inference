"""The served model: safetensors weights -> ONNX graph -> onnx reference evaluator.

``dacorvo/mnist-mlp`` is a three-layer perceptron trained on MNIST with the usual
``ToTensor`` + ``Normalize(0.1307, 0.3081)`` preprocessing. The whole pipeline,
preprocessing included, is expressed as one ONNX graph:

    image -> Clip(0, 255) -> Div(255) -> Sub(0.1307) -> Div(0.3081) -> Flatten
          -> Gemm -> Relu -> Gemm -> Relu -> Gemm -> Softmax -> probabilities
                                                   probabilities -> ArgMax -> label

Clipping to the pixel range bounds every intermediate value, so any finite (or
even infinite) input yields finite probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
from safetensors.numpy import load_file

from .datatypes import ONNX_TO_OIP

OPSET = 21
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081
INPUT_NAME = "image"
INPUT_SHAPE = (1, 1, 28, 28)
NUM_CLASSES = 10

# Tensor name -> expected shape, in the order the layers are applied.
EXPECTED_TENSORS: dict[str, tuple[int, ...]] = {
    "input_layer.weight": (256, 784),
    "input_layer.bias": (256,),
    "mid_layer.weight": (256, 256),
    "mid_layer.bias": (256,),
    "output_layer.weight": (NUM_CLASSES, 256),
    "output_layer.bias": (NUM_CLASSES,),
}


class ModelLoadError(Exception):
    """The weights file is missing, unreadable or does not match the architecture."""


@dataclass(frozen=True)
class TensorSpec:
    name: str
    datatype: str
    shape: tuple[int, ...]

    @property
    def size(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64))

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "datatype": self.datatype, "shape": list(self.shape)}


@dataclass(frozen=True)
class ModelSignature:
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]

    def output(self, name: str) -> TensorSpec | None:
        return next((spec for spec in self.outputs if spec.name == name), None)


# The signature the graph below exposes. It is fixed by the architecture, so the API
# schema can be published before the weights are loaded; tests check that the loaded
# graph reports exactly this.
SIGNATURE = ModelSignature(
    inputs=(TensorSpec(INPUT_NAME, "FP32", INPUT_SHAPE),),
    outputs=(
        TensorSpec("probabilities", "FP32", (1, NUM_CLASSES)),
        TensorSpec("label", "INT64", (1,)),
    ),
)


def load_weights(path: str | Path) -> dict[str, np.ndarray]:
    """Read and validate the six float32 tensors of the MLP."""
    try:
        tensors = load_file(str(path))
    except FileNotFoundError as exc:
        raise ModelLoadError(f"model file not found: {path}") from exc
    except Exception as exc:  # safetensors raises several error types for corrupt files
        raise ModelLoadError(f"cannot read {path}: {exc}") from exc

    missing = sorted(set(EXPECTED_TENSORS) - set(tensors))
    unexpected = sorted(set(tensors) - set(EXPECTED_TENSORS))
    if missing or unexpected:
        raise ModelLoadError(
            f"{path}: tensor names do not match the MLP "
            f"(missing: {missing or 'none'}, unexpected: {unexpected or 'none'})"
        )
    for name, shape in EXPECTED_TENSORS.items():
        tensor = tensors[name]
        if tensor.shape != shape:
            raise ModelLoadError(
                f"{path}: tensor {name} has shape {list(tensor.shape)}, expected {list(shape)}"
            )
        if tensor.dtype != np.float32:
            raise ModelLoadError(f"{path}: tensor {name} has dtype {tensor.dtype}, expected F32")
        if not np.all(np.isfinite(tensor)):
            raise ModelLoadError(f"{path}: tensor {name} contains non-finite values")
    return tensors


def build_graph(weights: dict[str, np.ndarray]) -> onnx.ModelProto:
    """Build and check the ONNX model (preprocessing + MLP + argmax)."""

    def scalar(name: str, value: float) -> TensorProto:
        return numpy_helper.from_array(np.array(value, dtype=np.float32), name)

    initializers = [numpy_helper.from_array(weights[name], name) for name in EXPECTED_TENSORS]
    initializers += [
        scalar("pixel_min", 0.0),
        scalar("pixel_max", 255.0),
        scalar("pixel_scale", 255.0),
        scalar("mean", MNIST_MEAN),
        scalar("std", MNIST_STD),
    ]
    nodes = [
        helper.make_node("Clip", [INPUT_NAME, "pixel_min", "pixel_max"], ["clipped"]),
        helper.make_node("Div", ["clipped", "pixel_scale"], ["scaled"]),
        helper.make_node("Sub", ["scaled", "mean"], ["centered"]),
        helper.make_node("Div", ["centered", "std"], ["normalized"]),
        helper.make_node("Flatten", ["normalized"], ["flat"], axis=1),
        helper.make_node(
            "Gemm", ["flat", "input_layer.weight", "input_layer.bias"], ["h1"], transB=1
        ),
        helper.make_node("Relu", ["h1"], ["a1"]),
        helper.make_node("Gemm", ["a1", "mid_layer.weight", "mid_layer.bias"], ["h2"], transB=1),
        helper.make_node("Relu", ["h2"], ["a2"]),
        helper.make_node(
            "Gemm", ["a2", "output_layer.weight", "output_layer.bias"], ["logits"], transB=1
        ),
        helper.make_node("Softmax", ["logits"], ["probabilities"], axis=-1),
        helper.make_node("ArgMax", ["probabilities"], ["label"], axis=-1, keepdims=0),
    ]
    graph = helper.make_graph(
        nodes,
        "mnist_mlp",
        inputs=[helper.make_tensor_value_info(INPUT_NAME, TensorProto.FLOAT, list(INPUT_SHAPE))],
        outputs=[
            helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [1, NUM_CLASSES]),
            helper.make_tensor_value_info("label", TensorProto.INT64, [1]),
        ],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", OPSET)],
        producer_name="oip_server",
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def _spec(value_info: onnx.ValueInfoProto) -> TensorSpec:
    tensor_type = value_info.type.tensor_type
    return TensorSpec(
        name=value_info.name,
        datatype=ONNX_TO_OIP[tensor_type.elem_type],
        shape=tuple(int(dim.dim_value) for dim in tensor_type.shape.dim),
    )


class Model:
    """A loaded, ready-to-run model."""

    platform = "onnx_onnxv1"

    def __init__(self, model_proto: onnx.ModelProto) -> None:
        self._evaluator = ReferenceEvaluator(model_proto)
        graph = model_proto.graph
        self.signature = ModelSignature(
            inputs=tuple(_spec(v) for v in graph.input),
            outputs=tuple(_spec(v) for v in graph.output),
        )
        self._output_names = [spec.name for spec in self.signature.outputs]

    def run(self, image: np.ndarray) -> dict[str, np.ndarray]:
        """Run inference on a float32 array of shape ``[1, 1, 28, 28]``."""
        results = self._evaluator.run(None, {INPUT_NAME: image})
        return dict(zip(self._output_names, results, strict=True))


def load_model(path: str | Path) -> Model:
    return Model(build_graph(load_weights(path)))
