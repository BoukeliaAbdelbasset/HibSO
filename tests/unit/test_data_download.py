"""Resume / sha256 / skip-if-complete tests against a local HTTP server (no external network)."""
import hashlib
import http.server
import threading
from pathlib import Path

import pytest

from hibso.data import acquisition as acq

PAYLOAD = bytes(range(256)) * 4000   # ~1 MB


class _Handler(http.server.BaseHTTPRequestHandler):
    hits = []
    support_range = True

    def log_message(self, *a):
        pass

    def _headers(self, code, n, extra=None):
        self.send_response(code)
        self.send_header("Content-Length", str(n))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()

    def do_HEAD(self):
        self._headers(200, len(PAYLOAD))

    def do_GET(self):
        rng = self.headers.get("Range")
        _Handler.hits.append(rng)
        if rng and _Handler.support_range:
            start = int(rng.split("=")[1].split("-")[0])
            body = PAYLOAD[start:]
            self._headers(206, len(body), {"Content-Range": f"bytes {start}-{len(PAYLOAD)-1}/{len(PAYLOAD)}"})
        else:
            body = PAYLOAD
            self._headers(200, len(body))
        self.wfile.write(body)


@pytest.fixture()
def server():
    _Handler.hits = []
    _Handler.support_range = True
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}/f.bin"
    srv.shutdown()


def _task(tmp_path, url, **kw):
    dest = tmp_path / "raw" / "ds" / "f.bin"
    return acq.FileTask(url=url, dest=dest, key="ds/f.bin", **kw)


def test_sha256_file(tmp_path):
    f = tmp_path / "x"
    f.write_bytes(PAYLOAD)
    assert acq.sha256_file(f) == hashlib.sha256(PAYLOAD).hexdigest()


def test_download_records_sha_and_skips_when_complete(tmp_path, server):
    state = acq.StateStore(tmp_path / "state.json")
    t = _task(tmp_path, server)
    r = acq.download_file(t, state)
    assert r.status == "downloaded" and r.sha256 == hashlib.sha256(PAYLOAD).hexdigest()
    assert t.dest.read_bytes() == PAYLOAD and not t.dest.with_name("f.bin.part").exists()
    n_hits = len(_Handler.hits)
    r2 = acq.download_file(t, state)
    assert r2.status == "skipped_complete" and len(_Handler.hits) == n_hits   # no GET issued
    # state persisted
    assert acq.StateStore(tmp_path / "state.json").get("ds/f.bin")["size"] == len(PAYLOAD)


def test_resume_from_part_uses_range(tmp_path, server):
    state = acq.StateStore(tmp_path / "state.json")
    t = _task(tmp_path, server)
    t.dest.parent.mkdir(parents=True)
    part = t.dest.with_name("f.bin.part")
    part.write_bytes(PAYLOAD[:123457])
    r = acq.download_file(t, state)
    assert r.status == "resumed"
    assert _Handler.hits[-1] == "bytes=123457-"
    assert t.dest.read_bytes() == PAYLOAD
    assert r.sha256 == hashlib.sha256(PAYLOAD).hexdigest()


def test_server_ignoring_range_restarts(tmp_path, server):
    _Handler.support_range = False
    state = acq.StateStore(tmp_path / "state.json")
    t = _task(tmp_path, server)
    t.dest.parent.mkdir(parents=True)
    t.dest.with_name("f.bin.part").write_bytes(b"garbage-prefix")
    r = acq.download_file(t, state)
    assert r.status in ("downloaded", "resumed")
    assert t.dest.read_bytes() == PAYLOAD


def test_expected_sha_mismatch_fails(tmp_path, server):
    state = acq.StateStore(tmp_path / "state.json")
    t = _task(tmp_path, server, expected_sha256="0" * 64)
    r = acq.download_file(t, state, max_retries=1, sleep=lambda s: None)
    assert r.status == "failed" and not t.dest.exists()


def test_incomplete_detection(tmp_path, server):
    state = acq.StateStore(tmp_path / "state.json")
    raw = tmp_path / "raw"
    t = _task(tmp_path, server)
    acq.download_file(t, state)
    assert acq.find_incomplete(raw, state) == []
    t.dest.write_bytes(PAYLOAD[:10])                      # truncated after the fact
    (raw / "ds" / "other.bin.part").write_bytes(b"x")
    reasons = sorted(i["reason"] for i in acq.find_incomplete(raw, state))
    assert reasons == ["partial_download", "size_mismatch"]
    assert not acq.is_complete(t, state)


def test_disk_space_check(tmp_path):
    ok, free = acq.check_disk_space(tmp_path, 1, safety_margin=0)
    assert ok and free > 0
    ok, _ = acq.check_disk_space(tmp_path, 10**18, safety_margin=0)
    assert not ok


def test_geo_ftp_to_https():
    assert acq.geo_ftp_to_https("ftp://ftp.ncbi.nlm.nih.gov/geo/x") == "https://ftp.ncbi.nlm.nih.gov/geo/x"
