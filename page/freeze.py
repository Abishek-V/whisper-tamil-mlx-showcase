"""Keep what the page publishes inside the repo, so it can be rebuilt after the FLEURS download
is deleted: the 40 selected clips as MP3 (page/audio/) and their reference sentences
(results/references.tsv), plus facts about the split (results/fleurs.json). All from FLEURS
(Google, CC BY 4.0). Run once after select.py, with the download present.
"""

import csv
import json
import subprocess
from pathlib import Path

from page import fleurs

ROOT = Path(__file__).resolve().parents[1]
AUDIO = ROOT / "page" / "audio"
REFS = ROOT / "results" / "references.tsv"
FACTS = ROOT / "results" / "fleurs.json"


def main() -> None:
    rows = {r["file_name"]: r for r in fleurs.rows()}
    with open(ROOT / "results" / "selection.tsv", encoding="utf-8") as f:
        sel = list(csv.DictReader(f, delimiter="\t"))
    AUDIO.mkdir(parents=True, exist_ok=True)
    with open(REFS, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["file_name", "sentence_id", "raw_transcription"])
        for s in sel:
            r = rows[s["file_name"]]
            w.writerow([r["file_name"], r["sentence_id"], r["raw_transcription"]])
            mp3 = AUDIO / r["file_name"].replace(".wav", ".mp3")
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i",
                            str(fleurs.audio_path(r["file_name"])), "-ac", "1", "-b:a", "64k",
                            "-map_metadata", "-1", str(mp3)], check=True)
    FACTS.write_text(json.dumps({
        "dataset": "google/fleurs", "config": "ta_in", "split": "test",
        "revision": (fleurs.ROOT.parents[1] / "REVISION").read_text().strip(),
        "recordings": len(rows), "licence": "CC BY 4.0"}, indent=2))
    print(f"wrote {len(sel)} MP3s to {AUDIO}, {REFS.name}, {FACTS.name}")


if __name__ == "__main__":
    main()
