"""The demo's settings and model list must match the benchmark tool that produced the results."""

import pytest
from indic_whisper_mlx import config, decoding, languages

from tamil_mlx_demo import models


@pytest.mark.parametrize("seconds", [0.2, 0.5, 1.0, 2.7, 9.99, 17.3, 29.9, 30.0, 45.0, 600.0])
def test_settings_match_the_benchmark(seconds):
    tamil = languages.get("tamil")
    assert models.decode_options(seconds) == decoding.decode_options(
        "stable", seconds, tamil.tokens_per_second)
    assert models.LANGUAGE == tamil.code


def test_repos_match_the_released_names():
    released = set()
    for size in ("small", "medium"):
        released |= {f"{config.HF_USER}/whisper-tamil-{size}-mlx",
                     f"{config.HF_USER}/whisper-tamil-{size}-mlx-8bit"}
    assert {m.repo for m in models.MODELS} == released
    assert models.DEFAULT in models.BY_KEY


def test_snippet_is_valid_python_and_names_the_repo():
    for m in models.MODELS:
        code = models.snippet(m)
        compile(code, "snippet", "exec")
        assert f'"{m.repo}"' in code and 'language="ta"' in code
