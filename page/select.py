"""Pick the page's clips from the FLEURS Tamil test split. Run once, before any model runs;
the result (results/selection.tsv) is committed first, so no clip is chosen after seeing
outputs.

Rule: leave out recordings longer than 30 s (the models were tested up to 30 s); keep one
recording per sentence (FLEURS has several readers per sentence), picked at random; split the
rest into thirds by length; draw 14, 13 and 13 clips from the short, middle and long thirds.
Seed 0.
"""

import csv
import random
from pathlib import Path

from page import fleurs

N = 40
SEED = 0
MAX_CLIP_SECONDS = 30


def counts(n: int = N) -> list[int]:
    return [n - 2 * (n // 3), n // 3, n // 3]
OUT = Path(__file__).resolve().parents[1] / "results" / "selection.tsv"


def select(rows: list[dict], n: int = N, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    by_sentence: dict[str, list[dict]] = {}
    for r in sorted(rows, key=lambda r: r["file_name"]):
        if r["duration"] <= MAX_CLIP_SECONDS:
            by_sentence.setdefault(r["sentence_id"], []).append(r)
    pool = sorted((rng.choice(v) for _, v in sorted(by_sentence.items())),
                  key=lambda r: (r["duration"], r["file_name"]))
    thirds = [pool[: len(pool) // 3], pool[len(pool) // 3: 2 * len(pool) // 3],
              pool[2 * len(pool) // 3:]]
    picked = [r for third, k in zip(thirds, counts(n), strict=True) for r in rng.sample(third, k)]
    return sorted(picked, key=lambda r: r["duration"])


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: the selection is fixed once made")
    picked = select(fleurs.rows())
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["file_name", "sentence_id", "duration"])
        for r in picked:
            w.writerow([r["file_name"], r["sentence_id"], f"{r['duration']:.2f}"])
    print(f"wrote {len(picked)} clips to {OUT}")


if __name__ == "__main__":
    main()
