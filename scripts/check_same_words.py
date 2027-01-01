"""Check that the demo, through its HTTP server and real models, writes exactly what the
benchmark recorded for the same clips. Reads IndicVoices Tamil (gated, local) through the
benchmark tool; prints only counts and clip ids, never references.

    TAMIL_MLX_DEMO_LOCAL=... uv run python scripts/check_same_words.py [clips per model]
"""

import http.client
import json
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

from indic_whisper_mlx import data, languages

from tamil_mlx_demo import models, server

TOOL = Path(__file__).resolve().parents[1].parent / "whisper-tamil-small-mlx"
n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
lang = languages.get("tamil")
data.LOCAL_ROOT = None
ids = [line.strip() for line in open(TOOL / "results/tamil/sample500.txt")][:: 500 // n][:n]
clips = {c["id"]: c["audio"] for c in data.iter_clips(lang, ids)}

engine = server.Engine()
httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(engine))
threading.Thread(target=httpd.serve_forever, daemon=True).start()
port = httpd.server_address[1]

failed = 0
for m in models.MODELS:
    bench = {}
    variant = "fp16" if m.bits == 16 else "8bit"
    with open(TOOL / f"results/tamil/clips/{m.size}-{variant}-stable.jsonl") as f:
        for line in f:
            r = json.loads(line)
            bench[r["id"]] = r["text_raw"]
    st = engine.refresh(m.key)
    print(f"{m.key}: {st['state']} from {engine.paths.get(m.key)}")
    same = 0
    for i in ids:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        c.request("POST", f"/api/transcribe?model={m.key}", clips[i].astype("<f4").tobytes(),
                  {"Host": f"127.0.0.1:{port}"})
        r = json.loads(c.getresponse().read())
        ok = r["text"] == bench[i].strip()
        same += ok
        if not ok:
            print(f"  DIFFERENT: {i}")
    print(f"  {same} of {len(ids)} identical to the benchmark")
    failed += same != len(ids)
httpd.shutdown()
sys.exit(1 if failed else 0)
