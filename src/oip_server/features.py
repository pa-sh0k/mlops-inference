"""Feature store lookup: a minimal asynchronous Redis client (RESP2, stdlib only).

Stored features are looked up by entity id: key ``features:<entity_id>`` holds a JSON
array with one number per input element. Every lookup opens its own connection, so
changed features are visible at once and a restarted database needs no reconnect logic.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging

import numpy as np

from .codec import decode_tensor_data, parse_json
from .config import Settings
from .errors import FeatureStoreError, InvalidRequest, NotFound, Unavailable, preview
from .model import TensorSpec

log = logging.getLogger("oip_server")

KEY_PREFIX = "features:"
MAX_VALUE_BYTES = 1024 * 1024


class RedisError(Exception):
    """The server answered with an error or something that is not RESP2."""


def encode_command(*parts: str) -> bytes:
    encoded = [part.encode("utf-8") for part in parts]
    out = [b"*%d\r\n" % len(encoded)]
    out += [b"$%d\r\n%s\r\n" % (len(part), part) for part in encoded]
    return b"".join(out)


async def read_reply(reader: asyncio.StreamReader) -> bytes | None:
    """Read one simple string, error or bulk string reply (None for a null bulk string)."""
    line = await reader.readline()
    if not line.endswith(b"\r\n"):
        raise RedisError("connection closed by the server")
    kind, rest = line[:1], line[1:-2]
    if kind == b"+":
        return rest
    if kind == b"-":
        raise RedisError(rest.decode("utf-8", "replace"))
    if kind == b"$":
        try:
            length = int(rest)
        except ValueError:
            raise RedisError("malformed reply") from None
        if length == -1:
            return None
        if not 0 <= length <= MAX_VALUE_BYTES:
            raise RedisError(f"value of {length} bytes is too large")
        return (await reader.readexactly(length + 2))[:-2]
    raise RedisError("unexpected reply type")


class FeatureStore:
    def __init__(
        self,
        host: str,
        port: int = 6379,
        username: str | None = None,
        password: str | None = None,
        timeout: float = 2.0,
    ) -> None:
        self.host = host
        self.port = port
        self.username = username
        self.password = password
        self.timeout = timeout

    @classmethod
    def from_settings(cls, settings: Settings) -> FeatureStore | None:
        if settings.feature_db_host is None:
            return None
        return cls(
            settings.feature_db_host,
            settings.feature_db_port,
            settings.feature_db_username,
            settings.feature_db_password,
        )

    async def get(self, key: str) -> bytes | None:
        """GET ``key``; raises Unavailable if the database cannot answer."""
        try:
            async with asyncio.timeout(self.timeout):
                reader, writer = await asyncio.open_connection(self.host, self.port)
            try:
                async with asyncio.timeout(self.timeout):
                    if self.password is not None:
                        user = [self.username] if self.username else []
                        writer.write(encode_command("AUTH", *user, self.password))
                        await read_reply(reader)
                    writer.write(encode_command("GET", key))
                    return await read_reply(reader)
            finally:
                writer.close()
                with contextlib.suppress(OSError, TimeoutError):
                    async with asyncio.timeout(self.timeout):
                        await writer.wait_closed()
        except (OSError, EOFError, ValueError, RedisError) as exc:  # OSError covers timeouts
            log.warning("feature store lookup failed: %s: %s", type(exc).__name__, exc)
            raise Unavailable("feature store is unavailable") from exc

    async def features(self, entity_id: str, spec: TensorSpec) -> np.ndarray:
        """The stored vector of ``entity_id`` as an array matching ``spec``."""
        value = await self.get(KEY_PREFIX + entity_id)
        if value is None:
            raise NotFound(f"no features stored for entity {preview(entity_id)}")
        try:
            return decode_tensor_data(parse_json(value), spec, "stored features")
        except InvalidRequest as exc:
            # Bad stored data is the server's problem, not the client's.
            log.error("features of entity %r are malformed: %s", entity_id, exc.message)
            raise FeatureStoreError(
                f"stored features of entity {preview(entity_id)} are malformed"
            ) from exc
