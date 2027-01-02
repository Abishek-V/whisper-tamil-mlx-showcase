"""Local demo: a small web page on this Mac that transcribes Tamil speech with the MLX models.

Run it with `tamil-mlx-demo`. The server listens on 127.0.0.1 only. The browser records or
decodes the audio, resamples it to 16 kHz mono and sends the raw samples here; nothing leaves
the machine except the one-time model downloads from Hugging Face.
"""

import argparse
import base64
import json
import os
import platform
import sys
import threading
import time
import wave
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np  # noqa: E402

from tamil_mlx_demo import models  # noqa: E402

SAMPLE_RATE = 16_000
MAX_BODY = models.MAX_SECONDS * SAMPLE_RATE * 4  # float32 samples
SAVE_DIR = Path.home() / "Downloads" / "tamil-mlx-demo"
# For testing before a model is on Hugging Face: folders (separated by ":") holding model
# folders named like the repos, e.g. whisper-tamil-small-mlx-8bit/. Not needed normally.
LOCAL_ENV = "TAMIL_MLX_DEMO_LOCAL"
STATIC_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml",
                ".json": "application/json", ".mp3": "audio/mpeg"}


def _hub_dir(repo: str) -> Path:
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}"


def _local_copy(repo: str) -> Path | None:
    for folder in filter(None, os.environ.get(LOCAL_ENV, "").split(":")):
        p = Path(folder) / repo.split("/")[-1]
        if (p / "weights.safetensors").exists():
            return p
    return None


class Engine:
    """Downloads, loads and runs the models. MLX work runs one call at a time."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.warm: set[str] = set()
        self.status: dict[str, dict] = {m.key: {"state": "unknown"} for m in models.MODELS}
        self.paths: dict[str, Path] = {}

    # --- downloads ------------------------------------------------------------------------
    def refresh(self, key: str) -> dict:
        m, st = models.BY_KEY[key], self.status[key]
        if st["state"] in ("downloading", "error"):
            if st["state"] == "downloading":
                st["bytes_done"] = self._bytes_on_disk(m.repo)
            return st
        path = self.find(m)
        if path is not None:
            self.paths[key] = path
            st.update(state="ready", bytes_total=self._folder_bytes(path))
        else:
            st["state"] = "not_downloaded"
            if st.get("bytes_total") is None:
                st["bytes_total"] = self._remote_bytes(m.repo)
        return st

    def find(self, m: models.Model) -> Path | None:
        local = _local_copy(m.repo)
        if local is not None:
            return local
        from huggingface_hub import try_to_load_from_cache

        hit = try_to_load_from_cache(m.repo, "weights.safetensors")
        cfg = try_to_load_from_cache(m.repo, "config.json")
        if isinstance(hit, str) and isinstance(cfg, str):
            return Path(hit).parent
        return None

    @staticmethod
    def _folder_bytes(path: Path) -> int:
        return sum(p.stat().st_size for p in path.iterdir() if p.is_file())

    @staticmethod
    def _bytes_on_disk(repo: str) -> int:
        blobs = _hub_dir(repo) / "blobs"
        return sum(p.stat().st_size for p in blobs.iterdir()) if blobs.exists() else 0

    @staticmethod
    def _remote_bytes(repo: str) -> int | None:
        try:
            from huggingface_hub import HfApi

            info = HfApi().model_info(repo, files_metadata=True)
            return sum(s.size or 0 for s in info.siblings)
        except Exception:  # offline, or not published yet
            return None

    def download(self, key: str) -> dict:
        st = self.refresh(key)
        if st["state"] in ("ready", "downloading"):
            return st
        st.update(state="downloading", bytes_done=0, error=None)

        def work() -> None:
            try:
                from huggingface_hub import snapshot_download

                snapshot_download(models.BY_KEY[key].repo)
                st["state"] = "unknown"
                self.refresh(key)
            except Exception as e:  # shown on the page
                st.update(state="error", error=str(e)[:300])

        threading.Thread(target=work, daemon=True).start()
        return st

    # --- transcription --------------------------------------------------------------------
    def transcribe(self, key: str, audio: np.ndarray) -> dict:
        if self.refresh(key)["state"] != "ready":
            raise LookupError(f"{key} isn't downloaded yet")
        with self.lock:
            result = timed_transcribe(self.paths[key], audio, warm=key not in self.warm)
            self.warm.add(key)
        return {"model": key, **result}


def timed_transcribe(path: Path | str, audio: np.ndarray, warm: bool) -> dict:
    """Transcribe with the cards' settings. Loading the model (and, when `warm`, a first call
    that compiles the GPU kernels) happens outside the timing. Callers serialise calls."""
    import mlx.core as mx
    import mlx_whisper
    from mlx_whisper.transcribe import ModelHolder

    path = str(path)

    def run(a: np.ndarray) -> dict:
        return mlx_whisper.transcribe(a, path_or_hf_repo=path, language=models.LANGUAGE,
                                      verbose=None,
                                      **models.decode_options(len(a) / SAMPLE_RATE))

    ModelHolder.get_model(path, mx.float16)  # load (or switch) outside the timing
    if warm:
        run(np.zeros(SAMPLE_RATE, dtype=np.float32))
    seconds = len(audio) / SAMPLE_RATE
    t0 = time.perf_counter()
    result = run(audio)
    elapsed = time.perf_counter() - t0
    return {"text": result["text"].strip(), "seconds": round(elapsed, 3),
            "audio_seconds": round(seconds, 2),
            "rtf": round(elapsed / seconds, 3) if seconds else None,
            "untested_length": seconds > models.TESTED_SECONDS}


def save(audio: np.ndarray, transcripts: list[dict], folder: Path) -> dict:
    """Write the recording (16-bit WAV) and the transcripts, only when the user asks."""
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / datetime.now().strftime("recording-%Y%m%d-%H%M%S")
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(stem.with_suffix(".wav")), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    lines = [f"{models.BY_KEY[t['model']].label} ({models.BY_KEY[t['model']].repo}):\n"
             f"{t['text']}\n" for t in transcripts if t.get("model") in models.BY_KEY]
    stem.with_suffix(".txt").write_text("\n".join(lines), encoding="utf-8")
    return {"wav": str(stem.with_suffix(".wav")), "txt": str(stem.with_suffix(".txt"))}


def model_list(engine: Engine) -> dict:
    return {"default": models.DEFAULT, "tested_seconds": models.TESTED_SECONDS,
            "max_seconds": models.MAX_SECONDS, "save_dir": str(SAVE_DIR),
            "models": [{"key": m.key, "label": m.label, "repo": m.repo, "original": m.original,
                        "size": m.size, "bits": m.bits, "snippet": models.snippet(m),
                        **engine.refresh(m.key)} for m in models.MODELS]}


def make_handler(engine: Engine, save_dir: Path | None = None):
    static = resources.files("tamil_mlx_demo") / "static"

    class Handler(BaseHTTPRequestHandler):
        server_version = "tamil-mlx-demo"

        def log_message(self, *args) -> None:  # keep the terminal quiet
            pass

        # Only pages served from this machine may talk to the server (blocks other sites in
        # the browser from reaching it through DNS tricks or cross-origin requests).
        def _allowed(self) -> bool:
            port = self.server.server_address[1]
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            if self.headers.get("Host") not in hosts:
                return False
            origin = self.headers.get("Origin")
            return origin is None or origin in {f"http://{h}" for h in hosts}

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; media-src 'self' blob:; img-src 'self' data:")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json")

        def _body(self) -> bytes | None:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY * 2:  # base64 for saving is larger than raw samples
                self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                           {"error": f"audio longer than {models.MAX_SECONDS // 60} minutes"})
                return None
            return self.rfile.read(n)

        def do_GET(self) -> None:
            if not self._allowed():
                return self._json(HTTPStatus.FORBIDDEN, {"error": "forbidden"})
            path = urlparse(self.path).path
            if path == "/api/models":
                return self._json(HTTPStatus.OK, model_list(engine))
            name = "index.html" if path == "/" else path.removeprefix("/static/")
            if "/" in name or name.startswith(".") or not path.startswith(("/static/", "/")):
                return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            f = static / name
            ctype = STATIC_TYPES.get(Path(name).suffix)
            if ctype is None or not f.is_file():
                return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            self._send(HTTPStatus.OK, f.read_bytes(), ctype)

        def do_POST(self) -> None:
            if not self._allowed():
                return self._json(HTTPStatus.FORBIDDEN, {"error": "forbidden"})
            url = urlparse(self.path)
            body = self._body()
            if body is None:
                return None
            try:
                if url.path == "/api/download":
                    key = json.loads(body or b"{}").get("key")
                    if key not in models.BY_KEY:
                        return self._json(HTTPStatus.BAD_REQUEST, {"error": "unknown model"})
                    return self._json(HTTPStatus.OK, engine.download(key))
                if url.path == "/api/transcribe":
                    key = parse_qs(url.query).get("model", [""])[0]
                    if key not in models.BY_KEY:
                        return self._json(HTTPStatus.BAD_REQUEST, {"error": "unknown model"})
                    if len(body) % 4 or not body:
                        return self._json(HTTPStatus.BAD_REQUEST, {"error": "no audio"})
                    audio = np.frombuffer(body, dtype="<f4").astype(np.float32)
                    return self._json(HTTPStatus.OK, engine.transcribe(key, audio))
                if url.path == "/api/save":
                    data = json.loads(body)
                    audio = np.frombuffer(base64.b64decode(data["audio"]), dtype="<f4")
                    return self._json(HTTPStatus.OK, save(audio, data.get("transcripts", []),
                                                          save_dir or SAVE_DIR))
            except LookupError as e:
                return self._json(HTTPStatus.CONFLICT, {"error": str(e)})
            except (ValueError, KeyError) as e:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": f"bad request: {e}"})
            return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    return Handler


def supported() -> str | None:
    """Why this machine can't run the demo, or None."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return ("This demo needs a Mac with Apple Silicon (M1 or later): MLX runs only there. "
                "On other machines, use the original models on Hugging Face: "
                "vasista22/whisper-tamil-small and vasista22/whisper-tamil-medium.")
    return None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="tamil-mlx-demo", description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8765, help="port on 127.0.0.1 (default 8765; "
                    "another free one if taken)")
    ap.add_argument("--no-browser", action="store_true", help="don't open the browser")
    args = ap.parse_args(argv)
    if (why := supported()) is not None:
        sys.exit(why)
    engine = Engine()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine))
    except OSError:
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Tamil speech-to-text demo running at {url}  (Ctrl+C to stop)")
    print("Audio stays on this Mac. Models download from Hugging Face the first time you pick "
          "them.")
    if not args.no_browser:
        import webbrowser

        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
