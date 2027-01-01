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
        for k in ("raw_transcription", "transcription"):
            r[k] = unquote(r[k])
    return out


def unquote(text: str) -> str:
    """FLEURS writes a transcript that contains quote marks CSV-style: wrapped in quotes, with
    each inner quote doubled. (Its files can't be read with a CSV reader as a whole: some rows
    would merge.) Undo that for the transcript fields only."""
    if len(text) >= 2 and text[0] == text[-1] == '"':
        return text[1:-1].replace('""', '"')
    return text


def audio_path(file_name: str) -> Path:
    return ROOT / "audio" / "test" / file_name
