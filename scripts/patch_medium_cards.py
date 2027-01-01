"""Prepare the Tamil medium cards (already on Hugging Face) with a link to the showcase.
Downloads each live README.md, adds one paragraph after the credit paragraph, and writes the
result to kit/<repo>/README.md for the user to review and upload.

    uv run python scripts/patch_medium_cards.py
"""

from pathlib import Path

from huggingface_hub import hf_hub_download

KIT = Path(__file__).resolve().parents[1] / "kit"
LINK = ("**Hear it first:** [listen to it next to the small model and whisper-large-v3-turbo on "
        "40 Tamil clips](https://huggingface.co/spaces/abysss2/whisper-tamil-mlx-showcase), or "
        "[try it live on your Mac](https://github.com/Abishek-V/whisper-tamil-mlx-showcase"
        "#try-it-on-your-mac).")

for repo in ("abysss2/whisper-tamil-medium-mlx", "abysss2/whisper-tamil-medium-mlx-8bit"):
    text = Path(hf_hub_download(repo, "README.md", force_download=True)).read_text()
    if "whisper-tamil-mlx-showcase" in text:
        raise SystemExit(f"{repo} already links the showcase")
    paragraphs = text.split("\n\n")
    at = next(i for i, p in enumerate(paragraphs) if "vasista22" in p and p.lstrip()
              .startswith("**") and not p.startswith("---"))
    paragraphs.insert(at + 1, LINK)
    out = KIT / repo.split("/")[1] / "README.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(paragraphs))
    print(f"wrote {out} (link after paragraph {at + 1})")
