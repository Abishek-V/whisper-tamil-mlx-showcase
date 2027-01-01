"""FLEURS Tamil test split (google/fleurs, CC BY 4.0), downloaded to data/fleurs."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data" / "fleurs" / "data" / "ta_in"
SAMPLE_RATE = 16_000
COLUMNS = ["sentence_id", "file_name", "raw_transcription", "transcription", "phonemes",
           "num_samples", "gender"]


def rows() -> list[dict]:
    with open(ROOT / "test.tsv", encoding="utf-8") as f:
        out = [dict(zip(COLUMNS, r, strict=True))
               for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)]
    for r in out:
        r["duration"] = int(r["num_samples"]) / SAMPLE_RATE
    return out


def audio_path(file_name: str) -> Path:
    return ROOT / "audio" / "test" / file_name
