"""Page building: word marking, and the benchmark table read from the pinned results."""

import pytest

from page import build


def test_align_marks_each_kind_of_error():
    words = build.align("a b c d", "a x c d e")
    assert [(w["w"], w["op"]) for w in words] == [("a", "ok"), ("x", "sub"), ("c", "ok"),
                                                   ("d", "ok"), ("e", "ins")]
    assert words[1]["ref"] == "b"
    assert [w["op"] for w in build.align("a b c", "a c")] == ["ok", "del", "ok"]
    assert build.align("a b", "") == [{"w": "a", "op": "del"}, {"w": "b", "op": "del"}]
    assert build.align("", "z") == [{"w": "z", "op": "ins"}]


def test_align_error_count_matches_jiwer():
    import jiwer

    ref, hyp = "ஒன்று இரண்டு மூன்று நான்கு", "ஒன்று மூன்று நான்கு ஐந்து ஆறு"
    o = jiwer.process_words(ref, hyp)
    errors = sum(w["op"] != "ok" for w in build.align(ref, hyp))
    assert errors == o.substitutions + o.deletions + o.insertions


def test_pinned_commit_matches_the_dependency():
    import tomllib

    pyproject = tomllib.loads((build.ROOT / "pyproject.toml").read_text())
    assert pyproject["tool"]["uv"]["sources"]["indic-whisper-mlx"]["rev"] == build.TOOL_COMMIT


@pytest.mark.skipif(not (build.TOOL / ".git").exists(), reason="benchmark repo not alongside")
def test_benchmark_table_comes_from_the_summary():
    s = build.summary()
    rows = {r["label"]: r for r in build.benchmark_table(s)}
    assert rows["Tamil small, 8-bit"]["wer"] == s["runs"]["small-8bit-stable"]["wer"]
    assert rows["Tamil small, 4-bit"]["released"] is False
    assert all(r["released"] for r in rows.values() if r["repo"])


@pytest.mark.skipif(not (build.TOOL / ".git").exists(), reason="benchmark repo not alongside")
def test_demo_facts_are_current():
    import json

    data = build.page_data()
    facts = build.demo_facts(data)
    assert json.loads((build.DEMO_STATIC / "facts.json").read_text()) == facts
    wer = build.summary()["runs"]["small-8bit-stable"]["wer"]
    assert facts["models"]["small-8bit"]["wer"] == wer
    assert ((build.DEMO_STATIC / "sample.mp3").read_bytes()
            == (build.HERE / "audio" / facts["sample"]["source"]).read_bytes())
