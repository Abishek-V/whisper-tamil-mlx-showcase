---
title: Tamil Whisper on a Mac, compared
emoji: 🎙️
colorFrom: blue
colorTo: gray
sdk: static
pinned: false
license: apache-2.0
short_description: Listen and compare four MLX Tamil speech-to-text models
models:
{models}
datasets:
- google/fleurs
- ai4bharat/IndicVoices
tags:
- tamil
- speech-recognition
- mlx
- whisper
---

I converted Vasista Sai Lodagala's Tamil Whisper models (vasista22/whisper-tamil-small and
whisper-tamil-medium, Speech Lab, IIT Madras) to MLX, in float16 and 8-bit, so they run
natively on a Mac. The models and their training are theirs. This page shows how the
conversions did on the IndicVoices benchmark, and what each one wrote on 40 clips from the
FLEURS Tamil test split, next to whisper-large-v3-turbo. Nothing runs here: open the page to
listen and compare.

Code and the local Mac demo: https://github.com/Abishek-V/whisper-tamil-mlx-showcase

Licences: page code Apache-2.0. Audio clips and reference texts: FLEURS by Google,
CC BY 4.0 (compressed to MP3). Models: Apache-2.0 (vasista22), OpenAI Whisper (MIT).
