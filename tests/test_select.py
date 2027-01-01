"""The clip selection: deterministic, one recording per sentence, nothing over 30 s."""

from page.select import select


def fake_rows():
    rows = []
    for s in range(120):
        for k in range(3):
            rows.append({"sentence_id": str(s), "file_name": f"{s}-{k}.wav",
                         "duration": 3 + (s % 40) + k * 0.1})
    rows.append({"sentence_id": "long", "file_name": "long.wav", "duration": 45.0})
    return rows


def test_deterministic_and_rules():
    a, b = select(fake_rows()), select(fake_rows())
    assert a == b and len(a) == 40
    assert len({r["sentence_id"] for r in a}) == 40
    assert all(r["duration"] <= 30 for r in a)
    assert select(fake_rows(), seed=1) != a


def test_all_lengths_represented():
    d = sorted(r["duration"] for r in select(fake_rows()))
    assert d[0] < 10 and d[-1] > 25
