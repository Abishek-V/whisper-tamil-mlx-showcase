"""Build the comparison page (a static Hugging Face Space) into space/.

Every number on the page comes from results files: the benchmark table and speeds from the
benchmark tool's results/tamil/summary.json at the pinned commit, and the clip outputs from
results/runs/ here. The page's HTML holds no numbers; app.js fills them from data.js.

Needs no download: the clips (MP3) and references are kept in the repo by freeze.py.
"""

import csv
import json
import shutil
import subprocess
from pathlib import Path

import jiwer
from indic_whisper_mlx.score import normalize

from page import select
from tamil_mlx_demo import models

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
SPACE = ROOT / "space"
TOOL = ROOT.parent / "whisper-tamil-small-mlx"
TOOL_REPO = "https://github.com/Abishek-V/whisper-tamil-small-mlx"
TOOL_COMMIT = "5194ee8b9f154aba15d388526e49278546afe389"  # = tool.uv.sources rev (tested)
SPACE_ID = "abysss2/whisper-tamil-mlx-showcase"
GITHUB = "https://github.com/Abishek-V/whisper-tamil-mlx-showcase"
DEMO_STATIC = ROOT / "src" / "tamil_mlx_demo" / "static"

# Page models, in display order: (key in results/runs, benchmark run name, label, repo)
MODELS = [
    ("small-8bit", "small-8bit-stable", "Tamil small, 8-bit",
     "abysss2/whisper-tamil-small-mlx-8bit"),
    ("small-fp16", "small-fp16-stable", "Tamil small, float16", "abysss2/whisper-tamil-small-mlx"),
    ("medium-8bit", "medium-8bit-stable", "Tamil medium, 8-bit",
     "abysss2/whisper-tamil-medium-mlx-8bit"),
    ("medium-fp16", "medium-fp16-stable", "Tamil medium, float16",
     "abysss2/whisper-tamil-medium-mlx"),
    ("turbo", "turbo-stable", "whisper-large-v3-turbo", "mlx-community/whisper-large-v3-turbo"),
]
NOT_RELEASED = [("small-4bit-stable", "Tamil small, 4-bit"),
                ("medium-4bit-stable", "Tamil medium, 4-bit")]


def summary(commit: str = TOOL_COMMIT) -> dict:
    out = subprocess.run(["git", "-C", str(TOOL), "show", f"{commit}:results/tamil/summary.json"],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def align(ref: str, hyp: str) -> list[dict]:
    """The output's words, marked against the reference (both normalised as in the benchmark):
    ok, sub (with the reference word), ins (extra word), del (reference word left out)."""
    ref_w, hyp_w = ref.split(), hyp.split()
    if not ref_w:
        return [{"w": w, "op": "ins"} for w in hyp_w]
    if not hyp_w:
        return [{"w": w, "op": "del"} for w in ref_w]
    out: list[dict] = []
    for c in jiwer.process_words(ref, hyp).alignments[0]:
        r, h = ref_w[c.ref_start_idx:c.ref_end_idx], hyp_w[c.hyp_start_idx:c.hyp_end_idx]
        if c.type == "equal":
            out += [{"w": w, "op": "ok"} for w in h]
        elif c.type == "substitute":
            out += [{"w": w, "op": "sub", "ref": rw} for w, rw in zip(h, r, strict=True)]
        elif c.type == "insert":
            out += [{"w": w, "op": "ins"} for w in h]
        else:
            out += [{"w": w, "op": "del"} for w in r]
    return out


def benchmark_table(s: dict) -> list[dict]:
    speed = s["speed"]["small"]["runs"]
    rows = []
    for _, run, label, repo in MODELS:
        r = s["runs"][run]
        rows.append({"label": label, "repo": repo, "wer": r["wer"], "cer": r["cer"],
                     "loops": r["loops"], "weights_gb": r["weights_gb"],
                     "rtf": speed.get(run, {}).get("rtf"), "released": True,
                     "median_s": speed.get(run, {}).get("seconds_median"),
                     "gate": (s["gate"].get(run) or {}).get("diff_points")})
    for run, label in NOT_RELEASED:
        r = s["runs"][run]
        rows.append({"label": label, "repo": None, "wer": r["wer"], "cer": r["cer"],
                     "loops": r["loops"], "weights_gb": r["weights_gb"],
                     "rtf": speed.get(run, {}).get("rtf"), "released": False,
                     "median_s": speed.get(run, {}).get("seconds_median"),
                     "gate": s["gate"][run]["diff_points"]})
    return rows


def page_data() -> dict:
    s = summary()
    session = json.loads((RESULTS / "session.json").read_text())
    facts = json.loads((RESULTS / "fleurs.json").read_text())
    with open(RESULTS / "references.tsv", encoding="utf-8") as f:
        fl = {r["file_name"]: r for r in csv.DictReader(f, delimiter="\t")}
    with open(RESULTS / "selection.tsv", encoding="utf-8") as f:
        names = [r["file_name"] for r in csv.DictReader(f, delimiter="\t")]
    runs = {}
    for key, *_ in MODELS:
        with open(RESULTS / "runs" / f"{key}.jsonl", encoding="utf-8") as f:
            runs[key] = {(r := json.loads(line))["file_name"]: r for line in f}
    clips, totals = [], {k: {"R": [], "H": []} for k, *_ in MODELS}
    for name in names:
        raw_ref = fl[name]["raw_transcription"]
        ref = normalize(raw_ref, strip_tags=True)
        outs = {}
        for key, *_ in MODELS:
            r = runs[key][name]
            hyp = normalize(r["text"])
            totals[key]["R"].append(ref)
            totals[key]["H"].append(hyp)
            words = align(ref, hyp)
            outs[key] = {"text": r["text_raw"], "words": words,
                         "errors": sum(w["op"] != "ok" for w in words)}
        clips.append({"file": name.replace(".wav", ".mp3"), "duration": runs["small-8bit"][name]
                      ["duration"], "reference": raw_ref, "ref_words": len(ref.split()),
                      "has_digits": any(ch.isdigit() for ch in raw_ref),
                      "has_latin": any("a" <= ch.lower() <= "z" for ch in raw_ref),
                      "outputs": outs})
    on_clips = {k: {"wer": round(100 * jiwer.wer(v["R"], v["H"]), 2),
                    "cer": round(100 * jiwer.cer(v["R"], v["H"]), 2)} for k, v in totals.items()}
    sp = s["speed"]["small"]
    return {
        "models": [{"key": k, "label": label, "repo": repo} for k, _, label, repo in MODELS],
        "benchmark": benchmark_table(s),
        "benchmark_clips": s["runs"]["small-fp16-stable"]["clips"],
        "benchmark_hours": s["dataset"]["audio_hours"],
        "gate_points": s["gate_points"],
        "speed_clips": sp["clips"], "speed_date": sp["manifest"]["date"],
        "on_clips": on_clips, "clips": clips,
        "clips_with_digits": sum(c["has_digits"] for c in clips),
        "clips_with_latin": sum(c["has_latin"] for c in clips),
        "fleurs_total": facts["recordings"], "fleurs_revision": facts["revision"],
        "session": {k: session[k] for k in ("machine", "memory_gb", "macos", "mlx",
                                            "mlx_whisper", "started")},
        "weights_sha256": {k: v["weights_sha256"][:12] for k, v in session["models"].items()},
        "tool": {"repo": TOOL_REPO, "commit": TOOL_COMMIT[:7]},
        "github": GITHUB,
        "rule": {"seed": select.SEED, "counts": select.counts(len(clips)),
                 "max_clip_seconds": select.MAX_CLIP_SECONDS, "tokens_base": models.TOKENS_BASE,
                 "tokens_per_second": models.TOKENS_PER_SECOND,
                 "max_sample_len": models.MAX_SAMPLE_LEN},
    }


def sample_clip(clips: list[dict]) -> dict:
    """The demo's "Try a sample" clip, picked by a rule so it is typical, not the best one:
    among clips of 8-15 s without digits or Latin, the one whose small 8-bit word error rate
    is closest to the median of all the clips (the first such clip on a tie)."""
    def rate(c: dict) -> float:
        return c["outputs"]["small-8bit"]["errors"] / c["ref_words"]

    rates = sorted(rate(c) for c in clips)
    n = len(rates)
    median = rates[n // 2] if n % 2 else (rates[n // 2 - 1] + rates[n // 2]) / 2
    pool = [c for c in clips if 8 <= c["duration"] <= 15
            and not c["has_digits"] and not c["has_latin"]]
    return min(pool, key=lambda c: abs(rate(c) - median))


def demo_facts(data: dict) -> dict:
    """The benchmark numbers and sample clip the local demo shows, from the same results."""
    rows = {r["repo"]: r for r in data["benchmark"] if r["repo"]}
    clip = sample_clip(data["clips"])
    return {
        "benchmark": {"name": "IndicVoices Tamil validation", "clips": data["benchmark_clips"],
                      "hours": data["benchmark_hours"], "speed_clips": data["speed_clips"],
                      "speed_date": data["speed_date"], "machine": data["session"]["machine"]},
        "models": {key: {k: rows[repo][k] for k in ("wer", "cer", "weights_gb", "median_s")}
                   for key, _, _, repo in MODELS},
        "sample": {"file": "sample.mp3", "source": clip["file"], "duration": clip["duration"],
                   "reference": clip["reference"]},
        "space": f"https://huggingface.co/spaces/{SPACE_ID}",
        "github": GITHUB,
    }


def write_demo_facts(data: dict) -> None:
    facts = demo_facts(data)
    (DEMO_STATIC / "facts.json").write_text(json.dumps(facts, ensure_ascii=False, indent=1)
                                            + "\n", encoding="utf-8")
    shutil.copy2(HERE / "audio" / facts["sample"]["source"], DEMO_STATIC / "sample.mp3")


def build() -> None:
    data = page_data()
    write_demo_facts(data)
    if SPACE.exists():
        shutil.rmtree(SPACE)
    (SPACE / "audio").mkdir(parents=True)
    for c in data["clips"]:  # the MP3s kept in the repo by freeze.py
        shutil.copy2(HERE / "audio" / c["file"], SPACE / "audio" / c["file"])
    (SPACE / "data.js").write_text("window.PAGE_DATA = " + json.dumps(data, ensure_ascii=False)
                                   + ";\n", encoding="utf-8")
    for name in ("index.html", "app.js", "style.css"):
        shutil.copy2(HERE / "site" / name, SPACE / name)
    models_yaml = "\n".join(f"- {repo}" for *_, repo in MODELS)
    (SPACE / "README.md").write_text(
        (HERE / "site" / "README.template.md").read_text().replace("{models}", models_yaml))
    size = sum(p.stat().st_size for p in SPACE.rglob("*") if p.is_file())
    print(f"built {SPACE} ({size / 1e6:.1f} MB, {len(data['clips'])} clips)")


if __name__ == "__main__":
    build()
