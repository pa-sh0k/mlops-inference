from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from oip_server.fetch import fetch
from oip_server.model import Model, load_model

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent / "data"

MODEL_URL = (
    "https://huggingface.co/dacorvo/mnist-mlp/resolve/"
    "7ed1e96d182395fd7380ea8495b9eb2364ce9dc1/model.safetensors"
)
MODEL_SHA256 = "59dfd2968fc0c60192c8e41ecff29f9271ec625684c9c3368ceae4166d089aec"


@pytest.fixture(scope="session")
def model_path() -> Path:
    """The real weights: $TEST_MODEL_PATH, else model/model.safetensors (downloaded if absent)."""
    if override := os.environ.get("TEST_MODEL_PATH"):
        return Path(override)
    path = ROOT / "model" / "model.safetensors"
    fetch(MODEL_URL, MODEL_SHA256, path)
    return path


@pytest.fixture(scope="session")
def model(model_path: Path) -> Model:
    return load_model(model_path)


@pytest.fixture(scope="session")
def mnist_samples() -> list[dict]:
    return json.loads((DATA / "mnist_samples.json").read_text())["samples"]


@pytest.fixture(scope="session")
def digit_image(mnist_samples) -> np.ndarray:
    """First fixture digit (a 7) as a [1, 1, 28, 28] float32 array."""
    return np.asarray(mnist_samples[0]["pixels"], dtype=np.float32).reshape(1, 1, 28, 28)
