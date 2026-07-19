# Field Naturalist's Offline Logbook

> Point a camera at a bird — get a structured logbook entry (species, scientific
> name, taxonomy, observed traits), from a fine-tuned vision-language model small
> enough to run on-device, with no photo or location leaving the machine.

---

## What is this?

Fieldwork happens where there is no connectivity, and location data is
privacy-sensitive. This turns a bird photo into structured, searchable data —
locally, with nothing sent to a cloud model.

Instead of:
- typing an ID and notes into a form after every sighting
- sending field photos and GPS to a third-party service

You can:
> snap a bird → get species + traits logged → the app stamps time and location

The hard part isn't captioning — it's a 200-way fine-grained ID that stays
anchored to a real catalog and emits a clean tool call every time, on a model
small enough to quantize onto a phone. The whole project is built and measured
around that.

---

## What it does

- Identifies the bird from a photo against a closed set of 200 species
- Emits one structured `log_observation` tool call — species (common +
  scientific) and observed traits — per image
- Anchors species to the 200-name catalog via the prompt (no invented names)
- Grounds traits in a fixed ~70-phrase vocabulary derived from CUB attribute
  annotations (gradeable, not free text)
- Lets the app enrich the entry with time, GPS, taxonomy, and photo — data the
  model can never see and so never generates
- Runs the same pipeline on-device as a quantized GGUF (llama.cpp / LEAP)

---

## System Architecture

    Bird photo → resize ≤512px → VLM — one structured call
                 (single tile)   (LFM2.5-VL-1.6B + LoRA,
                                  merged; Q8_0 GGUF on-device)
                                        ↓
                          log_observation(species_common,
                                species_scientific, traits[])
                                        ↓
                     app enrichment: time · GPS · taxonomy · photo
                                        ↓
                          rendered logbook card + raw JSON

    Modal (training + evaluation only — inference runs on-device):

        CUB-200 → train data → LoRA → merge → HF repo ──▶ Gradio Space (bf16)
                                          │        └────▶ GGUF ──▶ llama.cpp / LEAP
              1000-img stratified eval ◀──┘

---

## The dataset

Built on [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) —
11,788 photos across 200 North-American bird species. It is chosen for one
feature: it ships **312 binary visual-attribute annotations** per class, which
let the `traits` field be both *trained* on grounded labels and *scored* with a
real metric.

- **Species** — 200 classes; official `train_test_split.txt` (contamination
  guard); train uses all 5,994 train images, eval a stratified subset of test
- **Traits** — 312 attributes curated to **~70 phrases** from 8 high-signal,
  visually-obvious groups (primary color, size, bill shape, wing/head/breast/
  throat/crown), kept at **>50% annotator agreement**, capped at 5 per class
- **Taxonomy** — a static 200-row `common → scientific + order + family` table,
  resolved via the iNaturalist API (with audited overrides), used for the
  scientific-name target and the app's lookup — never generated

Every eval run reports per-metric, separately — which is what turned scores into
diagnoses: a masking bug showed as 100% format but 1% species; free-generation
showed as invented names; and the fine-grained ceiling showed as family-correct
errors (crow↔raven), not random scatter.

---

## Workflow

    build species table ─▶ prep CUB → tool-call examples ─▶ LoRA (Modal, L40S)
    (iNat + overrides)     (train/test split, masked prompt)          │
            ▲                                                          ▼
            │                          merge LoRA ─▶ HF repo ─▶ GGUF (Q8_0 / Q4)
            │                                                          │
            └───── fix data / prompt / capacity ◀── eval the held-out test set:
                   (never eval-blind)               bf16 AND on-device GGUF,
                                                     sliced format/species/trait

Two invariants:
- Train and serve share one formatter (`formatting.py`), so the prompt/tool-call
  shape is identical — train/serve skew is structurally impossible.
- Eval runs the real path — the quantized GGUF on the held-out split at the same
  ≤512px preprocessing — so quantization cost is inside the number.

---

## Results

Held-out CUB test split, 1000 images (5/species), strict scoring
(non-parseable = 0 on every metric):

| Metric | Un-fine-tuned LFM2.5-VL | Fine-tuned (bf16) | On-device (Q8_0 GGUF) |
|---|---|---|---|
| Format compliance | ~0% | ~100% | **100%** |
| Species top-1 | ~0% | **79.4%** | **77.9%** |
| Trait F1 (mean) | — | **0.924** | **0.913** |

The 1.6B fine-tune ≈/beats BioCLIP zero-shot (~70% on CUB). Q8_0 quantization is
near-lossless (−1.5 pts species); Q4_K_M is not viable for this fine-tune (56.7%
species, format drops to ~82%). ~4 s per photo on an 8 GB M2 Air, fully local.

Artifacts:
[Space](https://huggingface.co/spaces/yashwork-byte/field-naturalist-logbook) ·
[merged model](https://huggingface.co/yashwork-byte/LFM2.5-VL-1.6B-field-logbook) ·
[GGUF](https://huggingface.co/yashwork-byte/LFM2.5-VL-1.6B-field-logbook-GGUF)

---

## Setup

### 1. Clone the repo

    git clone https://github.com/yashwork-byte/field-naturalist-logbook
    cd field-naturalist-logbook

### 2. Install dependencies ([uv](https://docs.astral.sh/uv/))

    uv sync                      # lean local install
    uv sync --group finetune     # + the Modal CLI to launch training/eval runs

Heavy training deps (torch/transformers/trl/peft) live in the Modal image, not
locally — the local install stays lean.

### 3. Environment

Training and eval run on [Modal](https://modal.com); create the secrets once:

    modal secret create huggingface-secret HF_TOKEN=hf_xxxxxxxx
    modal secret create wandb-secret WANDB_API_KEY=xxxxxxxx   # or dummy if use_wandb=false

---

## Run

Everything is a make target, toggled by config (`config=LFM2.5-VL-450M.yaml` or
`-1.6B.yaml`):

    make species-metadata          # build the 200-row taxonomy table
    make prepare-data cub=<dir>    # CUB → tool-call JSONL (also runs inside fine-tune)
    make fine-tune  config=...     # LoRA SFT on Modal (downloads CUB to the volume)
    make evaluate   config=... checkpoint=<run-dir>   # layered metrics on test split
    make export     checkpoint=<run-dir> repo=<user>/<name>   # merge + push to HF
    make test                      # unit tests (formatting / config / metrics)
    make lint / make format        # ruff

The on-device demo is the Gradio app in `space/` (loads the merged HF repo,
ZeroGPU). GGUF conversion uses llama.cpp `convert_hf_to_gguf.py` (main + mmproj).

---

## Key Design Ideas

- Prove the pipeline on 450M (fast, cheap), ship 1.6B for accuracy — the
  size-vs-footprint gap is itself part of the story
- The model only outputs what it can see (species, traits); time/GPS/taxonomy
  are attached by the app, never generated
- Mask the entire prompt during training so loss falls only on the tool-call
  tokens — without it the varying species name gets negligible gradient and the
  model collapses to a few guesses (1% → 16.5% species from this one change)
- Anchor species to the 200-name catalog in the prompt (built at train and eval
  from the same table), eliminating invented names
- Resize inputs to ≤512px (single tile): CUB images are ~500px, so the model
  only ever saw single-tile inputs — larger multi-tile photos are
  out-of-distribution and break the tool call (a training-distribution effect,
  not a runtime bug — the full-precision model fails identically)

---

## Limitations

- It is a 200-class classifier, not a detector: a non-bird (e.g. a cat) is
  forced into the nearest species — there is no abstain / "not a bird" path yet
- CUB-200 has no eagles/hawks/raptors; off-catalog birds yield a
  pretraining-derived name that misses the taxonomy lookup (blank order/family)
- Species anchoring is soft; strongly out-of-distribution inputs can override it
- Q4_K_M is too aggressive for this fine-tune (use Q8_0 on-device)
- ~11 pt train/test gap at 1.6B (90.8 vs 79.4) — generalization-limited

---

## Future Work

- Confidence-based abstain and an off-catalog warning (the two rough edges above)
- Augmentation (crop/flip/jitter) to close the overfit gap before external data
- BioCLIP zero-shot as a published ceiling baseline
- A LEAP on-device app for real mobile latency/UX numbers (Q5_K_M/Q6_K if a
  smaller-than-Q8 footprint is wanted)

---

## Credits & Licenses

Model is a fine-tune of [LiquidAI LFM2.5-VL](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B).
Dataset: [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/)
(Caltech-UCSD Birds). Taxonomy resolved via the
[iNaturalist API](https://api.inaturalist.org/v1/docs/). Scaffold adapted from
the [Liquid AI cookbook](https://github.com/Liquid4All/cookbook) fine-tuning
templates.
