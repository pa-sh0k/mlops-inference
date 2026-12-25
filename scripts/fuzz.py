#!/usr/bin/env python3
"""Black-box fuzzer for an Open Inference Protocol v2 REST server (stdlib only).

    python scripts/fuzz.py --url http://localhost:8080 [--container NAME]

It knows nothing about the model in advance: the name comes from ``GET /v2/models``
and the input signature from the model metadata. Three phases:

1. valid requests with random and boundary values, flat and nested: must be 200 and
   match the output signature;
2. malformed requests: must be 4xx with a JSON ``{"error": "..."}`` body;
3. concurrent bursts mixing both.

Afterwards the server must still be live and ready and, when ``--container`` names
its Docker container, its memory must not have grown past ``--max-growth-mb``.
Exits non-zero on any violation.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import random
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

BOUNDARY = [
    0, 1, 255, 256, -1, -255, 0.5, -0.0, 1e-45, -1e-45, 1.1754944e-38, 3.4e38, -3.4e38,
    3.5e38, 1e308, -1e308, 2**31, 2**63, 2**64, -(2**63), 10**30, 10**400, -(10**400),
]  # fmt: skip
INTEGER_TYPES = {"INT8", "INT16", "INT32", "INT64", "UINT8", "UINT16", "UINT32", "UINT64"}


class Violation(Exception):
    pass


class Client:
    """One keep-alive connection per thread; reconnects once if the server closed it."""

    def __init__(self, url: str, timeout: float = 30.0) -> None:
        parts = urlsplit(url)
        self.host, self.port = parts.hostname, parts.port or 80
        self.timeout = timeout
        self.local = threading.local()

    def request(self, method: str, path: str, body=None, headers=None):
        for attempt in range(2):
            conn = getattr(self.local, "conn", None)
            if conn is None:
                conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
                self.local.conn = conn
            try:
                conn.request(method, path, body=body, headers=headers or {})
                response = conn.getresponse()
                return response.status, response.read()
            except (http.client.HTTPException, ConnectionError, TimeoutError) as exc:
                conn.close()
                self.local.conn = None
                if attempt == 1 or isinstance(exc, TimeoutError):
                    raise Violation(f"{method} {path[:80]}: {type(exc).__name__}: {exc}") from exc
        raise AssertionError("unreachable")

    def get_json(self, path: str):
        status, body = self.request("GET", path)
        if status != 200:
            raise Violation(f"GET {path}: status {status}, body {body[:200]!r}")
        return json.loads(body)


def nest(values: list, shape: list[int]) -> list:
    for dim in reversed(shape[1:]):
        values = [values[i : i + dim] for i in range(0, len(values), dim)]
    return values


class Fuzzer:
    def __init__(self, url: str, seed: int) -> None:
        self.client = Client(url)
        self.seed = seed
        self.stats: Counter[str] = Counter()
        self.lock = threading.Lock()
        self.model = self.client.get_json("/v2/models")["models"][0]
        self.base = f"/v2/models/{self.model}"
        self.metadata = self.client.get_json(self.base)
        self.inputs = self.metadata["inputs"]
        self.outputs = self.metadata["outputs"]
        if any(-1 in spec["shape"] for spec in self.inputs):
            raise Violation("dynamic dimensions are not supported by this fuzzer")

    def count(self, key: str) -> None:
        with self.lock:
            self.stats[key] += 1

    # ---- valid requests --------------------------------------------------------------

    def values(self, rng: random.Random, size: int) -> list:
        kind = rng.randrange(6)
        if kind == 0:
            return [rng.randint(0, 255) for _ in range(size)]
        if kind == 1:
            return [rng.uniform(0, 255) for _ in range(size)]
        if kind == 2:
            return [rng.choice(BOUNDARY)] * size
        if kind == 3:
            return [rng.choice(BOUNDARY) for _ in range(size)]
        if kind == 4:
            return [rng.uniform(-1, 1) * 10 ** rng.randint(-40, 40) for _ in range(size)]
        return [rng.gauss(0, 1) for _ in range(size)]

    def valid_request(self, rng: random.Random) -> dict:
        tensors = []
        for spec in self.inputs:
            data = self.values(rng, math.prod(spec["shape"]))
            if rng.random() < 0.5:
                data = nest(data, spec["shape"])
            tensors.append({**spec, "data": data})
        request: dict = {"inputs": tensors}
        if rng.random() < 0.5:
            request["id"] = rng.choice(["", "42", "проверка", "id \U0001f600", "x" * 500])
        if rng.random() < 0.3:
            request["parameters"] = {"trace": True, "n": 1, "s": "x"}
        if rng.random() < 0.3:
            names = [spec["name"] for spec in self.outputs]
            chosen = rng.sample(names, rng.randint(0, len(names)))
            request["outputs"] = [{"name": name} for name in chosen]
        return request

    def check_valid(self, rng: random.Random) -> None:
        request = self.valid_request(rng)
        status, body = self.client.request(
            "POST",
            f"{self.base}/infer",
            json.dumps(request),
            {"Content-Type": "application/json"},
        )
        if status != 200:
            raise Violation(f"valid request rejected: {status} {body[:300]!r}")
        response = json.loads(body)
        if response.get("model_name") != self.model:
            raise Violation(f"wrong model_name in {body[:200]!r}")
        if "id" in request and response.get("id") != request["id"]:
            raise Violation(f"id not echoed: sent {request['id']!r}, got {response.get('id')!r}")
        wanted = {o["name"] for o in request.get("outputs") or self.outputs}
        expected = [spec for spec in self.outputs if spec["name"] in wanted]
        got = [{k: o[k] for k in ("name", "datatype", "shape")} for o in response["outputs"]]
        if got != expected:
            raise Violation(f"outputs {got} do not match the metadata {expected}")
        by_name = {}
        for output in response["outputs"]:
            data = output["data"]
            by_name[output["name"]] = data
            if len(data) != math.prod(output["shape"]):
                raise Violation(f"{output['name']}: {len(data)} values for {output['shape']}")
            kinds = (int,) if output["datatype"] in INTEGER_TYPES else (int, float)
            if any(type(v) not in kinds or not math.isfinite(v) for v in data):
                raise Violation(f"{output['name']}: bad values {data[:10]}")
        if {"probabilities", "label"} <= by_name.keys():
            probabilities = by_name["probabilities"]
            if abs(sum(probabilities) - 1) > 1e-4:
                raise Violation(f"probabilities sum to {sum(probabilities)}")
            if by_name["label"] != [probabilities.index(max(probabilities))]:
                raise Violation("label is not the argmax of probabilities")
        self.count("valid")

    # ---- malformed requests ------------------------------------------------------------

    def malformed_cases(self) -> list[tuple[str, str, str, bytes | None]]:
        spec = self.inputs[0]
        size = math.prod(spec["shape"])
        zeros = [0] * size
        infer = f"{self.base}/infer"

        def tensor(**changes) -> dict:
            merged = {**spec, "data": zeros, **changes}
            return {"inputs": [{k: v for k, v in merged.items() if v is not ...}]}

        bodies: dict[str, object] = {
            "null": None, "number": 1, "string": "x", "array": [], "bool": True, "empty object": {},
            "inputs null": {"inputs": None}, "inputs object": {"inputs": {}},
            "inputs empty": {"inputs": []}, "inputs scalar": {"inputs": [1]},
            "inputs nested array": {"inputs": [[]]},
            "two inputs": {"inputs": tensor()["inputs"] * 2},
            "id number": {**tensor(), "id": 1}, "id null": {**tensor(), "id": None},
            "id object": {**tensor(), "id": {}},
            "parameters array": {**tensor(), "parameters": []},
            "parameters null": {**tensor(), "parameters": None},
            "outputs string": {**tensor(), "outputs": "label"},
            "outputs unknown": {**tensor(), "outputs": [{"name": "no-such-output"}]},
            "outputs nameless": {**tensor(), "outputs": [{}]},
            "outputs duplicated": {
                **tensor(), "outputs": [{"name": self.outputs[0]["name"]}] * 2
            },
        }  # fmt: skip
        for key in ("name", "datatype", "shape", "data"):
            bodies[f"tensor without {key}"] = tensor(**{key: ...})
            for bad in (None, 1, True, {}, "bogus", [None]):
                bodies[f"tensor {key}={bad!r}"] = tensor(**{key: bad})
        for datatype in ("fp32", "FP16", "FP64", "INT64", "BOOL", "BYTES", "", "FP32 "):
            if datatype != spec["datatype"]:
                bodies[f"datatype {datatype!r}"] = tensor(datatype=datatype)
        shape = spec["shape"]
        for bad_shape in (
            [], [size], shape[:-1], [*shape, 1], [0] * len(shape), [-1] * len(shape),
            [2**63] * len(shape), [2, *shape[1:]], [str(d) for d in shape],
            [d + 0.5 for d in shape], [10**400, *shape[1:]],
        ):  # fmt: skip
            bodies[f"shape {str(bad_shape)[:40]}"] = tensor(shape=bad_shape)
        for count in (0, 1, size - 1, size + 1, size * 2):
            bodies[f"{count} values"] = tensor(data=[0] * count)
        for bad in (True, None, "0", "NaN", {}, [0]):
            bodies[f"element {bad!r}"] = tensor(data=[*zeros[:-1], bad])
            bodies[f"nested element {bad!r}"] = tensor(data=nest([*zeros[:-1], bad], shape))
        ragged = nest(list(zeros), shape)
        inner = ragged
        while isinstance(inner[0], list):
            inner = inner[0]
        inner.pop()
        bodies["ragged"] = tensor(data=ragged)
        bodies["too deep by one"] = tensor(data=nest([[0]] * size, shape))
        bodies["half flattened"] = tensor(data=[zeros])

        prefix = json.dumps(tensor(data=0))[: -len("0}]}")].encode()
        full = json.dumps(tensor()).encode()
        raw: dict[str, bytes] = {
            "empty body": b"", "whitespace": b"  \n", "not JSON": b"hello",
            "invalid UTF-8": b"\xff\xfe",
            "NUL bytes": b"\x00" * 64, "truncated": full[: len(full) // 2],
            "trailing junk": full + b"x",
            "two documents": full + full, "UTF-16": full.decode().encode("utf-16"),
            "NaN literal": prefix + b"[" + b"NaN," * (size - 1) + b"0]}]}",
            "Infinity literal": prefix + b"[" + b"-Infinity," * (size - 1) + b"0]}]}",
            "single quotes": b"{'inputs': []}", "form data": b"inputs=1&x=2",
            "deep data": prefix + b"[" * 100_000 + b"]" * 100_000 + b"}]}",
            "deep document": b"[" * 100_000, "deep objects": b'{"a":' * 50_000,
            "lone surrogate id": b'{"id":"\\ud800",' + full[1:],
        }  # fmt: skip
        cases = [(name, "POST", infer, json.dumps(body).encode()) for name, body in bodies.items()]
        cases += [(name, "POST", infer, body) for name, body in raw.items()]
        cases += [
            ("oversized body", "POST", infer, b" " * (9 * 1024 * 1024) + full),
            ("unknown model", "GET", "/v2/models/no-such-model", None),
            ("unknown model infer", "POST", "/v2/models/no-such-model/infer", full),
            ("unknown version", "GET", f"{self.base}/versions/no-such-version", None),
            ("unknown version infer", "POST", f"{self.base}/versions/0/infer", full),
            ("empty model name", "GET", "/v2/models//ready", None),
            ("encoded slash", "GET", f"/v2/models/{self.model}%2Fx", None),
            ("path traversal", "GET", "/v2/models/..%2f..%2fetc%2fpasswd", None),
            ("NUL in path", "GET", "/v2/models/%00", None),
            ("bad percent escape", "GET", "/v2/models/%ff%fe", None),
            ("long model name", "GET", "/v2/models/" + "a" * 5000, None),
            ("unknown route", "GET", "/nope", None),
            ("v1 route", "POST", f"/v1/models/{self.model}:predict", full),
        ]
        for method in ("GET", "PUT", "DELETE", "PATCH"):
            cases.append((f"{method} infer", method, infer, None))
        for path in ("/v2", "/v2/health/live", "/v2/health/ready", "/v2/models", self.base):
            for method in ("POST", "DELETE"):
                cases.append((f"{method} {path}", method, path, b"{}"))
        return cases

    def check_malformed(self, case: tuple[str, str, str, bytes | None]) -> None:
        name, method, path, body = case
        status, answer = self.client.request(method, path, body)
        if not 400 <= status < 500:
            raise Violation(f"{name}: expected 4xx, got {status} {answer[:200]!r}")
        try:
            message = json.loads(answer)["error"]
        except (ValueError, KeyError, TypeError):
            raise Violation(f"{name}: {status} without a JSON error: {answer[:200]!r}") from None
        if not isinstance(message, str) or not message:
            raise Violation(f"{name}: empty error message")
        self.count("malformed")

    def check_mutated(self, rng: random.Random) -> None:
        """Random byte damage to a valid request: any answer but a 5xx is fine."""
        body = bytearray(json.dumps(self.valid_request(rng)).encode())
        for _ in range(rng.randint(1, 8)):
            position = rng.randrange(len(body))
            action = rng.randrange(3)
            if action == 0:
                body[position] = rng.randrange(256)
            elif action == 1:
                del body[position : position + rng.randint(1, 20)]
            else:
                body[position:position] = rng.randbytes(rng.randint(1, 8))
            if not body:
                break
        status, answer = self.client.request("POST", f"{self.base}/infer", bytes(body))
        if status not in (200, 400):
            raise Violation(f"mutated request: got {status} {answer[:200]!r}")
        json.loads(answer)
        self.count("mutated")


def container_memory_mb(container: str) -> float:
    usage = subprocess.run(
        ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", container],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split("/")[0]
    number, unit = re.fullmatch(r"\s*([\d.]+)\s*([KMG]?i?B)\s*", usage).groups()
    return float(number) * {"B": 1 / 2**20, "KiB": 1 / 1024, "MiB": 1, "GiB": 1024}[unit]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--valid", type=int, default=3000, help="number of valid requests")
    parser.add_argument("--mutated", type=int, default=1000, help="number of damaged requests")
    parser.add_argument("--bursts", type=int, default=5)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--container", help="Docker container to watch for memory growth")
    parser.add_argument("--max-growth-mb", type=float, default=150)
    args = parser.parse_args()

    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2**32)
    violations: list[str] = []

    def guarded(check, argument) -> None:
        try:
            check(argument)
        except Violation as exc:
            violations.append(str(exc))

    started = time.monotonic()
    try:
        fuzzer = Fuzzer(args.url, seed)
        print(f"seed {seed}; model {fuzzer.model}; inputs {fuzzer.inputs}")
        rng = random.Random(seed)
        for _ in range(200):  # warm up before the memory baseline
            fuzzer.check_valid(rng)
        before = container_memory_mb(args.container) if args.container else None

        for _ in range(args.valid):
            guarded(fuzzer.check_valid, rng)
        cases = fuzzer.malformed_cases()
        for case in cases:
            guarded(fuzzer.check_malformed, case)
        for _ in range(args.mutated):
            guarded(fuzzer.check_mutated, rng)

        with ThreadPoolExecutor(args.concurrency) as pool:
            for burst in range(args.bursts):
                jobs = [
                    pool.submit(guarded, fuzzer.check_valid, random.Random(f"{seed}/{burst}/{i}"))
                    for i in range(400)
                ]
                jobs += [pool.submit(guarded, fuzzer.check_malformed, case) for case in cases]
                for job in jobs:
                    job.result()

        for path in ("/v2/health/live", "/v2/health/ready", f"{fuzzer.base}/ready"):
            fuzzer.client.get_json(path)
        fuzzer.check_valid(rng)
        if before is not None:
            after = container_memory_mb(args.container)
            print(f"memory: {before:.0f} MiB -> {after:.0f} MiB")
            if after - before > args.max_growth_mb:
                violations.append(f"memory grew by {after - before:.0f} MiB")
        print(
            f"{fuzzer.stats['valid']} valid, {fuzzer.stats['malformed']} malformed, "
            f"{fuzzer.stats['mutated']} mutated requests in {time.monotonic() - started:.1f}s"
        )
    except Violation as exc:
        violations.append(str(exc))

    if violations:
        print(f"{len(violations)} violation(s):", file=sys.stderr)
        for text in violations[:20]:
            print(f"  - {text}", file=sys.stderr)
        return 1
    print("no violations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
