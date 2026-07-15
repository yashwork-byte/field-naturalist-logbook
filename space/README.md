---
title: Field Naturalist's Offline Logbook
emoji: 🐦
colorFrom: green
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
---

# Field Naturalist's Offline Logbook

Point a camera at a bird → a fine-tuned **LFM2.5-VL-1.6B** identifies the species and writes a
structured logbook entry (species, scientific name, taxonomy, observed traits).

- **Model:** [yashwork-byte/LFM2.5-VL-1.6B-field-logbook](https://huggingface.co/yashwork-byte/LFM2.5-VL-1.6B-field-logbook)
- Fine-tuned on CUB-200-2011 (200 bird species). Held-out test: **79.4%** species top-1, **0.92** trait-F1.
- Built from the [Liquid AI cookbook](https://github.com/Liquid4All/cookbook) fine-tuning template.
