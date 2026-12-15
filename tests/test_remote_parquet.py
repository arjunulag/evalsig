"""Tests for the range-request file object, against a local HTTP server."""
import base64
import http.server
import io
import os
import socketserver
import sys
import threading

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import requests

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from remote_parquet import RangeFile, open_remote  # noqa: E402


def _noise(rng, n):
    """Random text, so the column does not compress away."""
    return base64.b64encode(rng.bytes(n)).decode("ascii")


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    directory = tmp_path_factory.mktemp("served")
    rng = np.random.default_rng(0)
    table = pa.table(
        {
            "small": pa.array(list(range(20000)), type=pa.int32()),
            "big": pa.array([_noise(rng, 500) for _ in range(20000)]),
        }
    )
    pq.write_table(table, os.path.join(str(directory), "t.parquet"), compression="snappy")

    class RangeHandler(http.server.SimpleHTTPRequestHandler):
        """SimpleHTTPRequestHandler ignores Range; this one honours it."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(directory), **kwargs)

        def log_message(self, *args):
            pass

        def do_GET(self):
            path = self.translate_path(self.path)
            with open(path, "rb") as handle:
                body = handle.read()
            rng = self.headers.get("Range")
            status = 200
            if rng and rng.startswith("bytes="):
                start, _, stop = rng[len("bytes=") :].partition("-")
                lo = int(start)
                hi = int(stop) if stop else len(body) - 1
                body = body[lo : hi + 1]
                status = 206
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_HEAD(self):
            path = self.translate_path(self.path)
            self.send_response(200)
            self.send_header("Content-Length", str(os.path.getsize(path)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), RangeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = "http://127.0.0.1:%d/t.parquet" % server.server_address[1]
    yield url, os.path.getsize(os.path.join(str(directory), "t.parquet")), table
    server.shutdown()


def test_reports_size_and_reads_a_range(served):
    url, size, _ = served
    handle = RangeFile(url)
    assert handle.size == size
    handle.seek(10)
    assert len(handle.read(32)) == 32
    assert handle.tell() == 42


def test_seek_from_end_and_clamping(served):
    url, size, _ = served
    handle = RangeFile(url)
    assert handle.seek(-8, io.SEEK_END) == size - 8
    assert len(handle.read()) == 8
    handle.seek(size + 1000)
    assert handle.tell() == size
    assert handle.read(10) == b""


def test_reads_one_column_without_the_whole_file(served):
    url, size, table = served
    buffered, raw = open_remote(url)
    got = pq.ParquetFile(buffered).read(columns=["small"])
    assert got.column("small").to_pylist() == table.column("small").to_pylist()
    # The "big" column dominates the file, so a column read must stay well under it.
    assert raw.bytes_read < size / 2, (raw.bytes_read, size)


def test_a_server_that_ignores_ranges_still_works(served):
    url, _, _ = served

    class WholeFileSession(requests.Session):
        def get(self, url, headers=None, **kwargs):
            return super().get(url, **kwargs)

    handle = RangeFile(url, session=WholeFileSession())
    handle.seek(4)
    assert len(handle.read(16)) == 16


def test_full_read_matches_a_local_read(served):
    url, _, table = served
    buffered, _ = open_remote(url)
    got = pq.ParquetFile(buffered).read()
    assert got.equals(table)
