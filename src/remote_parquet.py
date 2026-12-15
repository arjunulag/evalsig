"""Read a few columns out of a remote Parquet file over HTTP range requests.

The point is to avoid downloading whole files. A Parquet file stores each
column in its own byte range, so with range requests you can pull the footer
plus only the columns you want. For the eval files used here that is a few
kilobytes instead of ~18 MB.
"""
import io
import requests

CHUNK = 1 << 16


class RangeFile(io.RawIOBase):
    """A seekable read-only file backed by HTTP range requests."""

    def __init__(self, url, session=None, timeout=120):
        self.url = url
        self.timeout = timeout
        self.session = session or requests.Session()
        self.pos = 0
        self.bytes_read = 0
        head = self.session.head(url, allow_redirects=True, timeout=timeout)
        head.raise_for_status()
        if "Content-Length" not in head.headers:
            raise RuntimeError("server did not report a content length: " + url)
        self.size = int(head.headers["Content-Length"])

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError("bad whence: %r" % (whence,))
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self):
        return self.pos

    def readable(self):
        return True

    def seekable(self):
        return True

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        end = self.pos + n - 1
        resp = self.session.get(
            self.url,
            headers={"Range": "bytes=%d-%d" % (self.pos, end)},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.content
        if resp.status_code != 206:
            # The server ignored the Range header and sent the whole file.
            data = data[self.pos : end + 1]
        self.pos += len(data)
        self.bytes_read += len(data)
        return data

    def readinto(self, buf):
        data = self.read(len(buf))
        buf[: len(data)] = data
        return len(data)


def open_remote(url, session=None):
    """Return (buffered file object, the RangeFile underneath it)."""
    raw = RangeFile(url, session=session)
    return io.BufferedReader(raw, buffer_size=CHUNK), raw
