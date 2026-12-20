"""Download a file, verify its SHA-256 and move it into place atomically.

    python -m oip_server.fetch --url URL --sha256 HEX --dest PATH

Standard library only, so the same image can run it as a Kubernetes Job. The
download streams into ``<dest>.part`` and is renamed over ``dest`` only after the
checksum matches, so readers never see a partial file. If ``dest`` already has
the expected checksum, nothing is downloaded. Exit status is 0 on success and 1
on any failure; a failed run leaves no file behind.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

CHUNK_SIZE = 1 << 16
USER_AGENT = "mlops-inference-fetch/1.0"
# HTTP statuses worth retrying; any other 4xx is permanent.
RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}


class FetchError(Exception):
    """Download failed permanently."""


class ChecksumMismatch(FetchError):
    """Downloaded content does not have the expected SHA-256."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _log(message: str) -> None:
    print(f"fetch: {message}", file=sys.stderr, flush=True)


def _download_once(url: str, part: Path, timeout: float) -> str:
    """Stream ``url`` into ``part`` and return the SHA-256 of what was written."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    digest = hashlib.sha256()
    with urllib.request.urlopen(request, timeout=timeout) as response, part.open("wb") as out:
        while chunk := response.read(CHUNK_SIZE):
            digest.update(chunk)
            out.write(chunk)
        out.flush()
        os.fsync(out.fileno())
    return digest.hexdigest()


def fetch(
    url: str,
    sha256: str,
    dest: Path,
    *,
    retries: int = 5,
    backoff: float = 1.0,
    timeout: float = 30.0,
) -> bool:
    """Make ``dest`` hold the file at ``url`` with checksum ``sha256``.

    Returns True if a download happened, False if ``dest`` was already correct.
    Raises FetchError (or ChecksumMismatch) on failure, leaving no file behind.
    """
    expected = sha256.strip().lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise FetchError(f"invalid sha256 {sha256!r}")

    if dest.is_file() and sha256_of(dest) == expected:
        _log(f"{dest} already present with the expected checksum")
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    attempts = max(1, retries)
    for attempt in range(1, attempts + 1):
        try:
            actual = _download_once(url, part, timeout)
        except urllib.error.HTTPError as exc:
            part.unlink(missing_ok=True)
            if exc.code not in RETRYABLE_STATUS:
                raise FetchError(f"HTTP {exc.code} from {url}") from exc
            problem = f"HTTP {exc.code}"
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            part.unlink(missing_ok=True)
            problem = f"{type(exc).__name__}: {exc}"
        else:
            if actual != expected:
                part.unlink(missing_ok=True)
                raise ChecksumMismatch(f"sha256 mismatch for {url}: got {actual}, want {expected}")
            os.chmod(part, 0o644)
            os.replace(part, dest)
            _log(f"saved {dest} ({dest.stat().st_size} bytes, sha256 {actual})")
            return True

        if attempt == attempts:
            raise FetchError(f"giving up on {url} after {attempts} attempts: {problem}")
        delay = backoff * 2 ** (attempt - 1)
        _log(f"attempt {attempt}/{attempts} failed ({problem}); retrying in {delay:.1f}s")
        time.sleep(delay)
    raise AssertionError("unreachable")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m oip_server.fetch",
        description="Download a file, verify its SHA-256, and move it into place atomically.",
    )
    parser.add_argument("--url", required=True, help="source URL")
    parser.add_argument("--sha256", required=True, help="expected SHA-256 (hex)")
    parser.add_argument("--dest", required=True, type=Path, help="destination file path")
    parser.add_argument("--retries", type=int, default=5, help="download attempts (default 5)")
    parser.add_argument("--backoff", type=float, default=1.0, help="initial retry delay, seconds")
    parser.add_argument("--timeout", type=float, default=30.0, help="socket timeout, seconds")
    args = parser.parse_args(argv)
    try:
        fetch(
            args.url,
            args.sha256,
            args.dest,
            retries=args.retries,
            backoff=args.backoff,
            timeout=args.timeout,
        )
    except (FetchError, OSError) as exc:
        _log(f"error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
