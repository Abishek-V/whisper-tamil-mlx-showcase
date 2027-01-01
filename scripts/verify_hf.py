"""After the uploads: check that each model's weights on Hugging Face are byte-identical to
the files that produced the page's outputs (SHA-256 in results/session.json).

    uv run python scripts/verify_hf.py
"""

import json
import sys
from pathlib import Path

from huggingface_hub import HfApi

session = json.loads((Path(__file__).resolve().parents[1] / "results/session.json").read_text())
api = HfApi()
failed = 0
for key, m in session["models"].items():
    try:
        info = api.model_info(m["repo"], revision=m["revision"], files_metadata=True)
        remote = next(s.lfs.sha256 for s in info.siblings if s.rfilename == "weights.safetensors")
        ok = remote == m["weights_sha256"]
        state = "private" if info.private else "public"
    except Exception as e:  # not uploaded yet, or no access
        ok, state = False, f"not reachable ({type(e).__name__})"
    failed += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {key:12s} {m['repo']} ({state})")
sys.exit(1 if failed else 0)
