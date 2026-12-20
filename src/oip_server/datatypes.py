"""Open Inference Protocol tensor datatypes and their numpy / ONNX counterparts."""

from __future__ import annotations

import numpy as np
from onnx import TensorProto

# OIP datatype name -> numpy dtype (little-endian, as the binary forms require).
OIP_TO_NUMPY: dict[str, np.dtype] = {
    "BOOL": np.dtype("bool"),
    "UINT8": np.dtype("<u1"),
    "UINT16": np.dtype("<u2"),
    "UINT32": np.dtype("<u4"),
    "UINT64": np.dtype("<u8"),
    "INT8": np.dtype("<i1"),
    "INT16": np.dtype("<i2"),
    "INT32": np.dtype("<i4"),
    "INT64": np.dtype("<i8"),
    "FP16": np.dtype("<f2"),
    "FP32": np.dtype("<f4"),
    "FP64": np.dtype("<f8"),
}

# Every datatype name the protocol defines (BYTES has no fixed-size numpy dtype).
OIP_DATATYPES: frozenset[str] = frozenset({*OIP_TO_NUMPY, "BYTES"})

# ONNX element type -> OIP datatype name.
ONNX_TO_OIP: dict[int, str] = {
    TensorProto.BOOL: "BOOL",
    TensorProto.UINT8: "UINT8",
    TensorProto.UINT16: "UINT16",
    TensorProto.UINT32: "UINT32",
    TensorProto.UINT64: "UINT64",
    TensorProto.INT8: "INT8",
    TensorProto.INT16: "INT16",
    TensorProto.INT32: "INT32",
    TensorProto.INT64: "INT64",
    TensorProto.FLOAT16: "FP16",
    TensorProto.FLOAT: "FP32",
    TensorProto.DOUBLE: "FP64",
    TensorProto.STRING: "BYTES",
}


def numpy_dtype(datatype: str) -> np.dtype:
    """Return the numpy dtype for an OIP datatype name (KeyError if it has none)."""
    return OIP_TO_NUMPY[datatype]
