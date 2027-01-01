# whisper-tamil-mlx-showcase

I converted Vasista Sai Lodagala's Tamil Whisper models to MLX so they run natively on a Mac.
This repo lets you try them on your own Mac, and builds a page that compares them on recorded
clips.

The models and their training are theirs:
[whisper-tamil-small](https://huggingface.co/vasista22/whisper-tamil-small) and
[whisper-tamil-medium](https://huggingface.co/vasista22/whisper-tamil-medium) (Speech Lab, IIT
Madras), Whisper fine-tuned for Tamil. My conversions, in float16 and 8-bit:

| Model | Card |
|---|---|
| Tamil small, 8-bit | [abysss2/whisper-tamil-small-mlx-8bit](https://huggingface.co/abysss2/whisper-tamil-small-mlx-8bit) |
| Tamil small, float16 | [abysss2/whisper-tamil-small-mlx](https://huggingface.co/abysss2/whisper-tamil-small-mlx) |
| Tamil medium, 8-bit | [abysss2/whisper-tamil-medium-mlx-8bit](https://huggingface.co/abysss2/whisper-tamil-medium-mlx-8bit) |
| Tamil medium, float16 | [abysss2/whisper-tamil-medium-mlx](https://huggingface.co/abysss2/whisper-tamil-medium-mlx) |

Each card has the size, accuracy, speed and memory, tested on everyday Tamil speech, and the
weak spots.

## Try it on your Mac

You need a Mac with Apple Silicon (M1 or later) and [uv](https://docs.astral.sh/uv/).

```sh
uvx --from git+https://github.com/Abishek-V/whisper-tamil-mlx-showcase tamil-mlx-demo
```

A page opens in your browser. Record from the microphone or choose an audio file, and it
transcribes with the model you pick. You can run two models on the same audio side by side.

- **Private:** the page and the model run on your Mac, at `127.0.0.1` only. Your audio never
  leaves the machine, and nothing is saved unless you click "Save".
- **First run:** uv installs mlx-whisper and its dependencies (including PyTorch, a few hundred
  MB), and each model downloads from Hugging Face the first time you pick it. The default is
  the smallest, Tamil small 8-bit.
- **Nothing else to install:** the browser reads the audio, so ffmpeg isn't needed.
- **Settings:** the demo uses exactly the settings the cards recommend, and shows the matching
  Python code for your own projects.
- **Known weakness:** on silence or a very short clip, the models can write a sentence nobody
  said, often in the style of a news bulletin. The cards describe how often.
- **Tested** on clips of up to 30 seconds. Longer audio works, but wasn't tested.

## How it's checked

- The demo's settings are tested against the benchmark tool's own, so they can't drift apart.
- Through the demo's own server, the four models gave transcripts identical to the benchmark's
  recorded outputs on the clips checked (`scripts/check_same_words.py`).

## Licence

Code: Apache-2.0. Models: Apache-2.0 (vasista22), based on OpenAI Whisper (MIT). Runtime:
Apple's MLX and mlx-whisper (MIT).
