from __future__ import annotations

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from oip_server import fetch as fetch_module
from oip_server.fetch import ChecksumMismatch, FetchError, fetch, main

PAYLOAD = b"model-bytes " * 1000
PAYLOAD_SHA = hashlib.sha256(PAYLOAD).hexdigest()


class FakeServer:
    """Serves PAYLOAD at /file after answering with the queued error statuses first."""

    def __init__(self) -> None:
        self.requests = 0
        self.failures: list[int] = []
        self.always: int | None = None
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                server.requests += 1
                status = server.always or (server.failures.pop(0) if server.failures else 200)
                if self.path != "/file":
                    status = 404
                body = PAYLOAD if status == 200 else b"error"
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/file"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server():
    srv = FakeServer()
    yield srv
    srv.close()


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(fetch_module.time, "sleep", lambda _: None)


def test_downloads_and_verifies(server, tmp_path):
    dest = tmp_path / "sub" / "model.bin"
    assert fetch(server.url, PAYLOAD_SHA, dest) is True
    assert dest.read_bytes() == PAYLOAD
    assert not dest.with_name("model.bin.part").exists()
    assert server.requests == 1


def test_existing_file_with_right_hash_is_kept(server, tmp_path):
    dest = tmp_path / "model.bin"
    dest.write_bytes(PAYLOAD)
    assert main(["--url", server.url, "--sha256", PAYLOAD_SHA, "--dest", str(dest)]) == 0
    assert server.requests == 0


def test_existing_file_with_wrong_hash_is_replaced(server, tmp_path):
    dest = tmp_path / "model.bin"
    dest.write_bytes(b"stale")
    assert fetch(server.url, PAYLOAD_SHA, dest) is True
    assert dest.read_bytes() == PAYLOAD


def test_checksum_mismatch_fails_and_leaves_nothing(server, tmp_path):
    dest = tmp_path / "model.bin"
    with pytest.raises(ChecksumMismatch):
        fetch(server.url, "0" * 64, dest)
    assert main(["--url", server.url, "--sha256", "0" * 64, "--dest", str(dest)]) == 1
    assert list(tmp_path.iterdir()) == []


def test_retries_transient_errors(server, tmp_path):
    server.failures = [503, 500]
    dest = tmp_path / "model.bin"
    assert fetch(server.url, PAYLOAD_SHA, dest, retries=3) is True
    assert server.requests == 3
    assert dest.read_bytes() == PAYLOAD


def test_gives_up_after_retries(server, tmp_path):
    server.always = 503
    dest = tmp_path / "model.bin"
    assert (
        main(["--url", server.url, "--sha256", PAYLOAD_SHA, "--dest", str(dest), "--retries", "3"])
        == 1
    )
    assert server.requests == 3
    assert list(tmp_path.iterdir()) == []


def test_permanent_http_error_is_not_retried(server, tmp_path):
    dest = tmp_path / "model.bin"
    with pytest.raises(FetchError, match="HTTP 404"):
        fetch(server.url.replace("/file", "/missing"), PAYLOAD_SHA, dest)
    assert server.requests == 1
    assert list(tmp_path.iterdir()) == []


def test_unreachable_host_fails(tmp_path):
    dest = tmp_path / "model.bin"
    code = main(
        [
            "--url",
            "http://127.0.0.1:9/x",
            "--sha256",
            PAYLOAD_SHA,
            "--dest",
            str(dest),
            "--retries",
            "2",
        ]
    )
    assert code == 1
    assert list(tmp_path.iterdir()) == []


def test_rejects_malformed_checksum(tmp_path):
    with pytest.raises(FetchError, match="invalid sha256"):
        fetch("http://127.0.0.1:9/x", "abc", tmp_path / "model.bin")
