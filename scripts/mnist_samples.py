"""Development helper: export MNIST test digits and measure model accuracy.

Not part of the service or the image. The digits come from the test split of the
Hugging Face dataset ``ylecun/mnist`` (MIT license), pinned to one revision.

Export digits (needs pyarrow and pillow, which are not project dependencies):

    uv run --no-project --with pyarrow --with pillow python scripts/mnist_samples.py \
        export --count 20 --out tests/data/mnist_samples.json

Measure accuracy of the served graph on exported digits (project virtualenv):

    PYTHONPATH=src .venv/bin/python scripts/mnist_samples.py \
        evaluate --samples /tmp/mnist_10000.json --model model/model.safetensors
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.request
from pathlib import Path

DATASET_REVISION = "77f3279092a1c1579b2250db8eafed0ad422088c"
PARQUET_URL = (
    "https://huggingface.co/datasets/ylecun/mnist/resolve/"
    f"{DATASET_REVISION}/mnist/test-00000-of-00001.parquet"
)


def export(count: int, out: Path) -> None:
    import pyarrow.parquet as pq
    from PIL import Image

    with urllib.request.urlopen(PARQUET_URL, timeout=60) as response:
        table = pq.read_table(io.BytesIO(response.read()))
    rows = table.slice(0, count).to_pylist()
    samples = []
    for index, row in enumerate(rows):
        image = Image.open(io.BytesIO(row["image"]["bytes"]))
        if image.size != (28, 28) or image.mode != "L":
            raise SystemExit(f"row {index}: unexpected image {image.size} {image.mode}")
        samples.append(
            {"index": index, "label": int(row["label"]), "pixels": list(image.tobytes())}
        )
    document = {
        "source": f"ylecun/mnist@{DATASET_REVISION} test split, rows 0..{count - 1}",
        "license": "MIT",
        "format": "28x28 grayscale, row-major, 0-255, white digit on black",
        "samples": samples,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, separators=(",", ":")) + "\n")
    print(f"wrote {len(samples)} digits to {out}")


def evaluate(samples_path: Path, model_path: Path) -> None:
    import numpy as np

    from oip_server.model import load_model

    model = load_model(model_path)
    samples = json.loads(samples_path.read_text())["samples"]
    correct = 0
    for sample in samples:
        image = np.asarray(sample["pixels"], dtype=np.float32).reshape(1, 1, 28, 28)
        correct += int(model.run(image)["label"][0]) == sample["label"]
    total = len(samples)
    print(f"accuracy: {correct}/{total} = {correct / total:.4f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_export = sub.add_parser("export", help="export test digits to JSON")
    p_export.add_argument("--count", type=int, default=20)
    p_export.add_argument("--out", type=Path, required=True)
    p_eval = sub.add_parser("evaluate", help="measure accuracy on exported digits")
    p_eval.add_argument("--samples", type=Path, required=True)
    p_eval.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "export":
        export(args.count, args.out)
    else:
        evaluate(args.samples, args.model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
