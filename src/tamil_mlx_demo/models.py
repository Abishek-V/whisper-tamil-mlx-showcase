"""The four released Tamil models and the settings their cards recommend.

The models are Vasista Sai Lodagala's (Speech Lab, IIT Madras), converted to MLX. The settings
must stay identical to the benchmark's "stable" preset (checked by tests/test_models.py against
the benchmark tool itself).
"""

from dataclasses import dataclass

LANGUAGE = "ta"
HF_USER = "abysss2"

# Token cap per 30 s window: 24 + 25 tokens per second of audio, at most 445. The slope 25 was
# measured on IndicVoices Tamil references (median 15.5 tokens/s, rule: ceil(1.6 x median)).
TOKENS_BASE = 24
TOKENS_PER_SECOND = 25
MAX_SAMPLE_LEN = 445
TESTED_SECONDS = 30  # the models were benchmarked on clips up to 30 s
MAX_SECONDS = 600  # the demo refuses longer audio


@dataclass(frozen=True)
class Model:
    key: str  # e.g. "small-8bit"
    size: str  # "small" or "medium"
    bits: int  # 16 (float16) or 8
    original: str  # the model it is a conversion of

    @property
    def repo(self) -> str:
        suffix = "" if self.bits == 16 else f"-{self.bits}bit"
        return f"{HF_USER}/whisper-tamil-{self.size}-mlx{suffix}"

    @property
    def label(self) -> str:
        return f"Tamil {self.size}, {'float16' if self.bits == 16 else f'{self.bits}-bit'}"


MODELS = [
    Model("small-8bit", "small", 8, "vasista22/whisper-tamil-small"),
    Model("small-fp16", "small", 16, "vasista22/whisper-tamil-small"),
    Model("medium-8bit", "medium", 8, "vasista22/whisper-tamil-medium"),
    Model("medium-fp16", "medium", 16, "vasista22/whisper-tamil-medium"),
]
BY_KEY = {m.key: m for m in MODELS}
DEFAULT = "small-8bit"  # the smallest release that passed the quality bar


def sample_len(seconds: float) -> int:
    return min(MAX_SAMPLE_LEN, int(TOKENS_BASE + TOKENS_PER_SECOND * min(seconds, 30.0)))


def decode_options(seconds: float) -> dict:
    """Keyword arguments for mlx_whisper.transcribe(), as the cards recommend."""
    return {"temperature": 0.0, "condition_on_previous_text": False,
            "sample_len": sample_len(seconds)}


def snippet(model: Model) -> str:
    """The Python code that gives the same result, for the chosen model."""
    return f'''import mlx_whisper
from mlx_whisper.audio import SAMPLE_RATE, load_audio

audio = load_audio("clip.wav")  # needs ffmpeg
seconds = len(audio) / SAMPLE_RATE
text = mlx_whisper.transcribe(
    audio,
    path_or_hf_repo="{model.repo}",
    language="{LANGUAGE}",
    temperature=0.0,
    condition_on_previous_text=False,
    sample_len=min({MAX_SAMPLE_LEN}, int({TOKENS_BASE} + {TOKENS_PER_SECOND} * min(seconds, 30))),
)["text"]
'''
