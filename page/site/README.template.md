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

Recorded outputs of four MLX conversions of Vasista Sai Lodagala's Tamil Whisper models
(vasista22/whisper-tamil-small and whisper-tamil-medium, Speech Lab, IIT Madras), plus
whisper-large-v3-turbo, on clips from the FLEURS Tamil test split, with the IndicVoices
benchmark results. Nothing runs here: open the page to listen and compare.

Code and the local Mac demo: https://github.com/Abishek-V/whisper-tamil-mlx-showcase

Licences: page code Apache-2.0. Audio clips and reference texts: FLEURS by Google,
CC BY 4.0 (compressed to MP3). Models: Apache-2.0 (vasista22), OpenAI Whisper (MIT).
