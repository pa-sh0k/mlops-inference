#!/usr/bin/env python3
"""Fail if an image contains a Python package outside the allow-list.

    syft <image> -o syft-json=sbom.json
    python scripts/check_sbom.py sbom.json

The allow-list (``sbom-allowlist.txt``) is the locked runtime closure of fastapi,
uvicorn, grpcio, onnx and safetensors; ``make lock`` regenerates it.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ALLOWLIST = Path(__file__).with_name("sbom-allowlist.txt")
REQUIRED = {"fastapi", "uvicorn", "grpcio", "onnx", "safetensors"}


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} SBOM.json (syft-json format)", file=sys.stderr)
        return 2
    artifacts = json.loads(Path(sys.argv[1]).read_text())["artifacts"]
    found = {normalize(a["name"]): a["version"] for a in artifacts if a["type"] == "python"}
    allowed = {normalize(line) for line in ALLOWLIST.read_text().split()}

    for name, version in sorted(found.items()):
        print(f"{'ok  ' if name in allowed else 'DENY'}  {name}=={version}")
    denied = sorted(set(found) - allowed)
    missing = sorted(REQUIRED - set(found))
    if denied:
        print(f"packages outside the allow-list: {', '.join(denied)}", file=sys.stderr)
    if missing:
        print(f"expected packages not found: {', '.join(missing)}", file=sys.stderr)
    print(f"{len(found)} Python packages, {len(denied)} not allowed")
    return 1 if denied or missing else 0


if __name__ == "__main__":
    sys.exit(main())
