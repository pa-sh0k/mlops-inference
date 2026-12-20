from __future__ import annotations

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from oip_server.model import EXPECTED_TENSORS, ModelLoadError, load_model, load_weights


def numpy_forward(weights: dict[str, np.ndarray], image: np.ndarray) -> np.ndarray:
    """Independent reference: torchvision-style preprocessing followed by the MLP."""
    x = np.clip(image.astype(np.float64), 0, 255) / 255.0
    x = ((x - 0.1307) / 0.3081).reshape(image.shape[0], -1)
    h = np.maximum(x @ weights["input_layer.weight"].T + weights["input_layer.bias"], 0)
    h = np.maximum(h @ weights["mid_layer.weight"].T + weights["mid_layer.bias"], 0)
    logits = h @ weights["output_layer.weight"].T + weights["output_layer.bias"]
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def test_signature(model):
    sig = model.signature
    assert [s.to_dict() for s in sig.inputs] == [
        {"name": "image", "datatype": "FP32", "shape": [1, 1, 28, 28]}
    ]
    assert [s.to_dict() for s in sig.outputs] == [
        {"name": "probabilities", "datatype": "FP32", "shape": [1, 10]},
        {"name": "label", "datatype": "INT64", "shape": [1]},
    ]


def test_matches_independent_numpy_forward_pass(model, model_path):
    weights = load_file(str(model_path))
    rng = np.random.default_rng(1)
    for scale in (1.0, 255.0, 1000.0):
        image = (rng.standard_normal((1, 1, 28, 28)) * scale + 100).astype(np.float32)
        out = model.run(image)
        np.testing.assert_allclose(out["probabilities"], numpy_forward(weights, image), atol=1e-5)


def test_output_types_and_invariants(model, digit_image):
    out = model.run(digit_image)
    assert out["probabilities"].dtype == np.float32 and out["probabilities"].shape == (1, 10)
    assert out["label"].dtype == np.int64 and out["label"].shape == (1,)
    assert out["probabilities"].sum() == pytest.approx(1.0, abs=1e-5)
    assert out["label"][0] == np.argmax(out["probabilities"][0])


@pytest.mark.parametrize("value", [np.inf, -np.inf, 3.4e38, -3.4e38, 1e-45, -0.0, 0.0, 255.0])
def test_extreme_inputs_give_finite_outputs(model, value):
    out = model.run(np.full((1, 1, 28, 28), value, dtype=np.float32))
    assert np.all(np.isfinite(out["probabilities"]))
    assert out["probabilities"].sum() == pytest.approx(1.0, abs=1e-5)
    assert out["label"][0] == np.argmax(out["probabilities"][0])


def test_mixed_extreme_inputs_give_finite_outputs(model):
    rng = np.random.default_rng(2)
    choices = np.array([np.inf, -np.inf, 3.4e38, -3.4e38, 0, 255, 128], dtype=np.float32)
    for _ in range(50):
        out = model.run(rng.choice(choices, size=(1, 1, 28, 28)).astype(np.float32))
        assert np.all(np.isfinite(out["probabilities"]))
        assert out["label"][0] == np.argmax(out["probabilities"][0])


def test_labels_real_mnist_digits(model, mnist_samples):
    # The model scores 96.57% on the full 10 000-digit test split; among these 20
    # digits only #8 (a "5" that reads like a "6") is misclassified.
    predicted = {
        s["index"]: int(
            model.run(np.asarray(s["pixels"], dtype=np.float32).reshape(1, 1, 28, 28))["label"][0]
        )
        for s in mnist_samples
    }
    wrong = sorted(s["index"] for s in mnist_samples if predicted[s["index"]] != s["label"])
    assert wrong == [8]


def _random_weights() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {n: rng.standard_normal(s).astype(np.float32) for n, s in EXPECTED_TENSORS.items()}


def test_loads_any_weights_with_the_right_layout(tmp_path):
    path = tmp_path / "m.safetensors"
    save_file(_random_weights(), str(path))
    model = load_model(path)
    out = model.run(np.zeros((1, 1, 28, 28), dtype=np.float32))
    assert out["probabilities"].shape == (1, 10)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda w: w.pop("mid_layer.bias"), "missing: \\['mid_layer.bias'\\]"),
        (lambda w: w.__setitem__("extra", np.zeros(1, np.float32)), "unexpected: \\['extra'\\]"),
        (
            lambda w: w.__setitem__("output_layer.weight", np.zeros((10, 255), np.float32)),
            "output_layer.weight has shape",
        ),
        (
            lambda w: w.__setitem__("input_layer.bias", np.zeros(256, np.float64)),
            "input_layer.bias has dtype",
        ),
        (
            lambda w: w.__setitem__("mid_layer.bias", np.full(256, np.nan, np.float32)),
            "non-finite",
        ),
    ],
)
def test_rejects_mismatched_weights(tmp_path, mutate, message):
    weights = _random_weights()
    mutate(weights)
    path = tmp_path / "m.safetensors"
    save_file(weights, str(path))
    with pytest.raises(ModelLoadError, match=message):
        load_weights(path)


def test_missing_and_corrupt_files(tmp_path):
    with pytest.raises(ModelLoadError, match="not found"):
        load_weights(tmp_path / "absent.safetensors")
    corrupt = tmp_path / "corrupt.safetensors"
    corrupt.write_bytes(b"\x00garbage")
    with pytest.raises(ModelLoadError, match="cannot read"):
        load_weights(corrupt)
