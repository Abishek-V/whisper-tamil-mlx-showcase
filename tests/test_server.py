"""The demo server, with a stand-in engine (no model runs here)."""

import base64
import http.client
import json
import threading
import wave
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from tamil_mlx_demo import models, server


class FakeEngine:
    def __init__(self):
        self.calls = []

    def refresh(self, key):
        return {"state": "ready", "bytes_total": 123}

    def download(self, key):
        return {"state": "ready"}

    def transcribe(self, key, audio):
        self.calls.append((key, audio))
        return {"model": key, "text": "வணக்கம்", "seconds": 0.1,
                "audio_seconds": len(audio) / 16000, "rtf": 0.1, "untested_length": False}


@pytest.fixture
def srv(tmp_path):
    engine = FakeEngine()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(engine, tmp_path))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1], engine, tmp_path
    httpd.shutdown()
    httpd.server_close()


def req(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port)
    h = {"Host": f"127.0.0.1:{port}", **(headers or {})}
    c.request(method, path, body=body, headers=h)
    r = c.getresponse()
    return r.status, r.read(), r.getheader("Content-Type")


def test_page_and_static_files(srv):
    port, _, _ = srv
    status, body, ctype = req(port, "GET", "/")
    assert status == 200 and b"Vasista Sai Lodagala" in body and ctype.startswith("text/html")
    for name in ("app.js", "style.css", "recorder-worklet.js"):
        assert req(port, "GET", f"/static/{name}")[0] == 200


@pytest.mark.parametrize("path", ["/static/../server.py", "/static/%2e%2e/server.py",
                                  "/server.py", "/static/.hidden", "/static/nope.js"])
def test_nothing_else_is_served(srv, path):
    assert req(srv[0], "GET", path)[0] == 404


def test_model_list(srv):
    status, body, _ = req(srv[0], "GET", "/api/models")
    data = json.loads(body)
    assert status == 200 and data["default"] == models.DEFAULT
    assert [m["key"] for m in data["models"]] == [m.key for m in models.MODELS]
    assert all(m["repo"] in m["snippet"] for m in data["models"])


def test_transcribe_passes_the_samples_through(srv):
    port, engine, _ = srv
    audio = (np.sin(np.arange(16000) / 10) * 0.1).astype("<f4")
    status, body, _ = req(port, "POST", "/api/transcribe?model=small-8bit", audio.tobytes(),
                          {"Content-Type": "application/octet-stream"})
    assert status == 200 and json.loads(body)["text"] == "வணக்கம்"
    key, got = engine.calls[0]
    assert key == "small-8bit" and np.array_equal(got, audio)


def test_bad_requests(srv):
    port = srv[0]
    assert req(port, "POST", "/api/transcribe?model=nope", b"\0" * 8)[0] == 400
    assert req(port, "POST", "/api/transcribe?model=small-8bit", b"\0" * 7)[0] == 400
    assert req(port, "POST", "/api/transcribe?model=small-8bit", b"")[0] == 400
    assert req(port, "POST", "/api/download", json.dumps({"key": "x"}))[0] == 400
    too_big = {"Content-Length": str(server.MAX_BODY * 2 + 4)}
    c = http.client.HTTPConnection("127.0.0.1", port)
    c.putrequest("POST", "/api/transcribe?model=small-8bit", skip_host=True)
    c.putheader("Host", f"127.0.0.1:{port}")
    c.putheader("Content-Length", too_big["Content-Length"])
    c.endheaders()
    assert c.getresponse().status == 413


def test_only_this_machine_may_talk_to_it(srv):
    port = srv[0]
    assert req(port, "GET", "/api/models", headers={"Host": "evil.example"})[0] == 403
    assert req(port, "POST", "/api/transcribe?model=small-8bit", b"\0" * 8,
               {"Origin": "https://evil.example"})[0] == 403
    assert req(port, "POST", "/api/transcribe?model=small-8bit", b"\0" * 8,
               {"Origin": f"http://localhost:{port}"})[0] == 200


def test_save_writes_wav_and_text(srv):
    port, _, folder = srv
    audio = np.linspace(-1, 1, 1600, dtype="<f4")
    body = json.dumps({"audio": base64.b64encode(audio.tobytes()).decode(),
                       "transcripts": [{"model": "small-8bit", "text": "வணக்கம்"}]})
    status, out, _ = req(port, "POST", "/api/save", body, {"Content-Type": "application/json"})
    paths = json.loads(out)
    assert status == 200
    with wave.open(paths["wav"]) as w:
        assert (w.getframerate(), w.getnchannels(), w.getnframes()) == (16000, 1, 1600)
    assert "வணக்கம்" in open(paths["txt"], encoding="utf-8").read()
    assert paths["wav"].startswith(str(folder))


def test_refuses_other_machines(monkeypatch):
    monkeypatch.setattr(server.sys, "platform", "linux")
    assert "Apple Silicon" in server.supported()
