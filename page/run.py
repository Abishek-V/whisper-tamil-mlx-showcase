"""Run the five models on the page's clips, one after another in one session.

The four Tamil models go through the demo's own engine (the same code the local demo runs);
turbo runs through the same timed function with the same settings. Each model is loaded and
warmed up before its timed clips. Outputs go to results/runs/<key>.jsonl (model text only).

Before the Tamil small models are on Hugging Face, set TAMIL_MLX_DEMO_LOCAL to folders holding
the byte-identical release copies; each model's weights SHA-256 is recorded in session.json.
"""

import csv
import hashlib
import json
import platform
import subprocess
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import soundfile as sf
from indic_whisper_mlx import languages
from indic_whisper_mlx.decoding import clean_transcript

from page import fleurs
from tamil_mlx_demo import models, server

TAMIL = languages.get("tamil").script
RESULTS = Path(__file__).resolve().parents[1] / "results"
TURBO = ("turbo", "mlx-community/whisper-large-v3-turbo",
         "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def clips() -> list[tuple[str, object]]:
    with open(RESULTS / "selection.tsv", encoding="utf-8") as f:
        names = [r["file_name"] for r in csv.DictReader(f, delimiter="\t")]
    out = []
    for name in names:
        audio, sr = sf.read(fleurs.audio_path(name), dtype="float32")
        assert sr == server.SAMPLE_RATE and audio.ndim == 1, name
        out.append((name, audio))
    return out


def main() -> None:
    from huggingface_hub import snapshot_download

    if (RESULTS / "session.json").exists():
        raise SystemExit("results/session.json exists: a session is run once; delete the "
                         "runs folder and session.json to redo it")
    data = clips()
    engine = server.Engine()
    runs = RESULTS / "runs"
    runs.mkdir(exist_ok=True)
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                          text=True).stdout.strip()
    session = {"started": datetime.now().isoformat(timespec="seconds"), "machine": chip,
               "memory_gb": round(int(subprocess.run(["sysctl", "-n", "hw.memsize"],
                                                     capture_output=True, text=True).stdout)
                                  / 2**30),
               "macos": platform.mac_ver()[0], "mlx": version("mlx"),
               "mlx_whisper": version("mlx-whisper"), "clips": len(data),
               "fleurs_revision": (fleurs.ROOT.parents[1] / "REVISION").read_text().strip(),
               "models": {}}
    order = [(m.key, m.repo, None) for m in models.MODELS] + [TURBO]
    for key, repo, revision in order:
        if key == "turbo":
            path = Path(snapshot_download(repo, revision=revision))
        else:
            if engine.refresh(key)["state"] != "ready":
                raise SystemExit(f"{key} ({repo}) isn't available: download it or set "
                                 f"{server.LOCAL_ENV}")
            path = engine.paths[key]
        print(f"== {key} from {path}")
        total, audio_total = 0.0, 0.0
        with open(runs / f"{key}.jsonl", "w", encoding="utf-8") as f:
            for i, (name, audio) in enumerate(data):
                if key == "turbo":
                    r = server.timed_transcribe(path, audio, warm=i == 0)
                else:
                    r = engine.transcribe(key, audio)
                total += r["seconds"]
                audio_total += r["audio_seconds"]
                f.write(json.dumps({"file_name": name, "duration": r["audio_seconds"],
                                    "seconds": r["seconds"], "text_raw": r["text"],
                                    "text": clean_transcript(r["text"], TAMIL)},
                                   ensure_ascii=False) + "\n")
        session["models"][key] = {"repo": repo, "revision": revision,
                                  "weights_sha256": sha256(path / "weights.safetensors"),
                                  "transcribe_seconds": round(total, 2),
                                  "rtf": round(total / audio_total, 4)}
        print(f"   {total:.1f} s for {audio_total:.0f} s of audio")
    session["finished"] = datetime.now().isoformat(timespec="seconds")
    (RESULTS / "session.json").write_text(json.dumps(session, indent=2))
    print("wrote results/session.json")


if __name__ == "__main__":
    main()
