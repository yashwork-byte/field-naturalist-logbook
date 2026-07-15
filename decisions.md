# Decisions Log — Field Naturalist's Offline Logbook

A running journal of design decisions, the options considered, the tradeoffs, and
why we landed where we did. Newest decisions appended at the bottom. Status values:
**accepted**, **proposed** (awaiting confirmation), **superseded**, **open**.

---

## D001 — Target hackathon & guiding constraints
**Status:** accepted

**Context.** We want a fun + useful fine-tuning project that fits an ongoing hackathon
and the small-local-model fine-tuning template derived from the Liquid AI cookbook.

**Options considered.**
- **Liquid AI Hackathon Series** — biweekly, virtual, $10k/round, LFM2 + LEAP, theme is
  private/local-first/on-device.
- **Qwen Cloud Hackathon (EdgeAgent track)** — $70k, but cloud-reasoning-centric; on-device
  is secondary.
- **Qualcomm Edge AI Developer Hackathon** — strongly on-device, but several rounds are
  in-person/region-locked.

**Decision.** Target the **Liquid AI Hackathon Series**. Its winning criteria *is*
"private, local-first, fine-tuned small model" — i.e. the exact thing our template does
well — so building for it doubles as building the template. Virtual + recurring = a round
is usually open.

**Tradeoff accepted.** Lower headline prize than Qwen, but far better fit; we optimize for
fit and for a reusable template over prize size.

---

## D002 — Problem statement
**Status:** accepted

**Context / provenance.** The "offline field naturalist logbook" is **not** an official
hackathon problem statement — it is our synthesis, a reskin of the cookbook's
`car-maker-identification` example (image → label → structured output) with an offline/edge
constraint added to fit the Liquid "local-first" theme.

**Decision.** Build an on-device app where a fine-tuned vision-language model identifies a
species from a photo and records a structured logbook entry (species, count, traits, plus
device-supplied time & location). The offline justification is real: fieldwork happens
where there is no connectivity, and location data is privacy-sensitive.

**Implication.** We own the framing and therefore must define our own eval (see D005).

---

## D003 — Taxon & dataset
**Status:** accepted

**Context.** Birds vs. plants; the project depends on a rich "observed traits" field.

**Options considered.**
- **Birds — CUB-200-2011.** 11,788 images, 200 species. Critically, ships **312 binary
  visual attribute annotations** per image (bill shape, colors, patterns, size, ...).
- **Plants — Pl@ntNet-300K.** 306k images, 1,081 species, but **species labels only** — no
  ground-truth trait annotations.

**Decision.** **Birds via CUB-200-2011.**

**Deciding reason.** The traits field is the heart of the logbook. CUB's attribute
annotations let us (a) *train* traits on grounded labels and (b) *evaluate* them with a real
metric (trait precision/recall). Plants would force us to invent the trait vocabulary with
no ground truth, gutting the most interesting part of the eval. Birds are also the more
charismatic demo, and NABirds is a later upgrade path for sex/age fields.

**Notes / tradeoffs.**
- Use the **class-level** attribute aggregates CUB provides (cleaner than the noisy
  per-image attributes).
- **Scope warning:** a ~200-class fine-grained problem is near the ceiling of what a small
  on-device VL model can learn well. Large label spaces (iNat's 10k species) are explicitly
  out of scope for the MVP — they would not fit a tiny model and would kill the "runs on a
  phone" pitch.

---

## D004 — Output architecture (model vs. app responsibilities)
**Status:** accepted — *amended by D007 (the `count` field was dropped)*

**Context.** A logbook entry has fields the camera can reveal (species, traits) and
fields it cannot (time, GPS location).

**Decision.** The model emits **only** a `log_observation` tool call with what it can see;
the app's handler **enriches** it into the stored entry. This fuses both cookbook templates:
`car-maker` (image → ID) + `home-assistant` (tool calling + schema/handler split).

Model output (all it should generate):
```
log_observation(species_common, species_scientific, traits[])
```
Handler adds: `confidence` (from logits), `timestamp` (device clock), `location` (device
GPS), `taxonomy` (static lookup from species), `photo_ref`, `notes` (user).

**Field provenance.**
- **Model (from image):** species_common, species_scientific, traits, confidence
- **Device/app (never the model):** timestamp, location, photo_ref, notes
- **Static lookup:** taxonomy (order/family) — derived, never generated

**Rationale / tradeoffs.**
- Letting the model emit time/location would be pure hallucination — injecting them is both
  correct and more private.
- Constrain `traits` to a **fixed CUB attribute vocabulary (enum)**, exactly like
  home-assistant's enum-constrained tool schemas — prevents free-text hallucination and
  makes traits gradeable.

---

## D005 — Evaluation methodology
**Status:** accepted (as plan)

**Context.** Self-defined problem ⇒ we must define rigorous eval. Modeled on the
`voice-assistant` example's layered-metrics ADR.

**Decision.** Layered metrics, reported separately (do not collapse into one number):
1. **Format compliance** — valid/parseable tool call.
2. **Species accuracy** — top-1 vs. label. *(Amended by D009: top-5 dropped — the model emits a
   single tool call, so top-5 would need a separate 200-way scoring pass; not worth it for the MVP.)*
3. **Trait F1** — predicted traits vs. class-level attribute set (precision/recall).

**Baselines to beat.**
- **BioCLIP** zero-shot (SOTA open biology model) — for species.
- **Un-fine-tuned LFM2-VL** — to show the lift fine-tuning provides (the headline gap).

**Tradeoff.** More eval surface to build than a single accuracy score, but layered metrics
keep distinct failure modes visible and make the fine-tuning case empirical.

---

## D006 — Model selection
**Status:** accepted

**Context.** LFM2-VL ships in **450M** and **1.6B** variants (the two the cookbook's
`car-maker` example toggles between). Our task (200-way fine-grained birds + a trait list)
is harder than car-maker's ~49 makers, which argues for capacity; but the pitch is
"runs on a phone", which argues for a small footprint.

**Options considered.**
- **450M only** — tiny footprint (~hundreds of MB at Q4), fast/cheap to train, but weakest
  fine-grained capacity; car-maker showed 450M was its weakest variant.
- **1.6B only** — real capacity headroom, still on-device-viable (~1 GB at Q4; voice-assistant
  ships a 1.5B on-device), but slower/pricier to iterate.

**Decision.** **Use both, in sequence:** build and prove the full pipeline on **450M** (fast,
cheap iteration to get the loop green per the "Goal-Driven Execution" rule), then **ship 1.6B**
as the headline accuracy model. Keep **both configs** (house style).

**Tradeoff accepted.** Training two models costs more compute than one — but they share the
entire pipeline, and the **450M-vs-1.6B accuracy-vs-footprint comparison is itself part of the
hackathon story** (the smallest model that still runs on a phone, and what accuracy it costs),
mirroring car-maker's multi-size and voice-assistant's multi-quant published comparisons.

**Amendment (model family).** Using the **LFM2.5-VL** refresh rather than the original LFM2-VL:
`LiquidAI/LFM2.5-VL-450M` and `LiquidAI/LFM2.5-VL-1.6B`. Same edge sizes and 450M-vs-1.6B
comparison, but an updated LFM2.5 backbone with better instruction following, OCR, and real-world
performance. Neither is gated. **Requires `transformers >= 5.1`** (pinned in `modal_infra.py`).

---

## D007 — Data preparation
**Status:** accepted

**Context.** Turn CUB-200-2011 into tool-call training examples for an LFM2-VL SFT.

**Decisions.**
1. **Data source — original CUB-200-2011 archive.** *Verified:* the convenient HF mirror
   (`cassiekang/cub200_dataset`) exposes only `image` + `text`; the 312 attributes are not in
   the parquet. The original archive ships `images/`, `train_test_split.txt`, `classes.txt`,
   and `attributes/class_attribute_labels_continuous.txt`, which we need.
2. **Training format — chat conversation → tool call.** system (field-naturalist VLM) → user
   (image + "Identify and log this observation") → assistant emits `log_observation(...)` with
   JSON args. Mask prompt tokens (labels=-100), per `car-maker`'s collate pattern. Rationale:
   train shape must match serve shape or the fine-tune is overridden at inference
   (`voice-assistant` ADR lesson).
3. **Trait vocabulary — curate 312 → ~70.** Select ~8 high-signal, visually-obvious attribute
   groups (primary color, size, bill shape, wing color, head pattern, breast pattern, throat
   color, crown color); derive per-class traits from `class_attribute_labels_continuous.txt` by
   thresholding at **>50%** annotator agreement, **cap 5 traits/example**; phrase as short NL
   strings ("small", "dagger bill", "blue wings"). *Tradeoff:* lose granularity (312→~70) for
   learnability + a clean trait-F1 metric; the cap keeps outputs short enough for the 450M model.
4. **Species metadata table.** Static 200-row map: common name → scientific name + order +
   family. Feeds the model's `species_scientific` target and the handler's taxonomy lookup
   (D004). One-time curation; prevents hallucinated Latin names/taxonomy.
5. **`count` field — DROPPED entirely.** *(Changed from the proposal, which kept it scoped to 1.)*
   Rationale: count is not essential information for a logbook, and CUB is single-bird-per-image
   so it could never be exercised. Dropping it removes a dead field (Simplicity First) rather
   than shipping one that always emits 1. Amends D004 and D005 (count-accuracy metric removed).
6. **Split discipline.** Use CUB's official `train_test_split.txt`; train code loads train-only,
   eval loads test-only (D005 contamination guard). Carve a stratified eval subset (~N/species)
   for cheap eval runs; run baselines on the same subset.
7. **Image preprocessing — full images, no bbox crop.** In the field there is no bounding box at
   inference; cropping to CUB's bbox would create a train/serve mismatch. Accept background
   clutter to match deployment.

**Optional (house style):** push the processed dataset to HF as `train`/`test` splits to enforce
split disjointness via the HF split API. Recommended, skippable for a local-only MVP.

**Build note — `species_metadata.csv` (D007.4 implementation).** Built via
`scripts/build_species_metadata.py`: read CUB `classes.txt` (200 common names), resolve each to
scientific name + order + family through the **iNaturalist taxa API** (search → taxon-detail
ancestry). A reverse audit (compare each recorded species' canonical iNat common name back to the
CUB name) surfaced that fuzzy search returns **silent wrong answers**, not just blanks — e.g.
"Yellow Warbler" → *Setophaga coronata* (Yellow-rumped) and "Whip-poor-will" → *Trillium cernuum*
(a **plant**). Result: 197/200 auto-resolved; **10 corrected** via explicit accepted scientific
names baked into the script's `OVERRIDES` (reproducible). Six were clear errors
(Sooty Albatross, Whip-poor-will, Yellow Warbler) or CUB-typo blanks (Arctic Tern, Forster's Tern,
Myrtle Warbler). **Four are taxonomic-split judgment calls** — picked the CUB-intended North
American species, open to revision: Tree Sparrow → *Spizelloides arborea*, Winter Wren →
*Troglodytes hiemalis*, Green Violetear → *Colibri thalassinus*, Sayornis → *Sayornis nigricans*.
Final: 200 rows, 0 blanks, 200 distinct species. **Residual risk:** the ~190 non-overridden rows
were spot-audited, not exhaustively verified; a clean-match row could still be subtly wrong.

---

## D008 — Project scaffold + fine-tune setup
**Status:** accepted — scaffold built & unit-tested (formatting/config); first Modal run pending account setup

**Context.** Move from the lean MVP layout to the cookbook's `car-maker`-style installable
scaffold, with training on Modal and a LoRA SFT of LFM2-VL.

**Decisions.**
1. **Layout (house style).** Add to `src/field_logbook/`:
   - `config.py` — Pydantic-settings `FineTuningConfig` with `from_yaml()` + auto experiment name.
   - `modal_infra.py` — factories: image, app, volume, secrets, retries.
   - `formatting.py` — example → chat messages (the train/serve-shared formatter).
   - `loaders.py` — load base LFM2-VL model + processor; load processed JSONL + images.
   - `fine_tune.py` — Modal entrypoint: ensure CUB on volume → run prep → TRL SFT.
   Plus `configs/LFM2.5-VL-450M.yaml` (+ `-1.6B.yaml`), a `Makefile`, updated `.env.example`.
2. **Training on Modal.** GPU **L40S** (ample for 450M/1.6B VL, cheap); a Modal **Volume** holds
   the HF model cache (`HF_HOME`), the extracted CUB images, and checkpoints. Mirrors car-maker.
3. **Data on the volume.** Download + extract the ~1.1 GB CUB archive **inside a Modal job** to the
   volume and run `data_preparation` there — avoids uploading 1.1 GB from local. Closes the D007
   deferred end-to-end run.
4. **Assistant target = LFM2 tool-call text.** Train the assistant turn to emit
   `<|tool_call_start|>[{"name":"log_observation","arguments":{...}}]<|tool_call_end|>` (the JSON
   form the cookbook's `home-assistant` `_extract_lfm2_tool_calls` parser already handles). We do
   **not** depend on native tool-template support in LFM2-VL — SFT learns the target string — so
   train shape and the reused inference parser match exactly (D007.2).
5. **W&B optional.** `use_wandb` flag; metrics via a Modal `wandb-secret`. Disable to run without it.

**Tradeoffs.** Heavier deps (transformers/trl/peft/torch) — kept in a `finetune` dependency group
and the Modal image, out of the lean local install. Modal adds an account/secret setup step but
gives reproducible GPU runs matching the reference templates.

**First-run fixes (450M).** End-to-end run on Modal needed: `padding=True` in the collate (variable
LFM2.5-VL image-token counts couldn't stack), `max_inputs` → `single_use_containers`, `torch_dtype`
→ `dtype`, and `transformers>=5.1` (LFM2.5-VL requirement). Added a `MAX_STEPS` env override to
smoke-test the save tail cheaply. First full 450M run trained + saved an adapter successfully.

---

## D009 — Evaluation harness
**Status:** accepted — built & unit-tested (parser/metrics); first Modal eval run pending

**Context.** Prove the fine-tune worked via the D005 layered metrics on the held-out test split.

**Decisions.**
1. **Metrics:** format compliance, species **top-1**, trait-F1 (top-5 dropped — see D005 amendment).
2. **Strict scoring:** a non-parseable output counts as a failed identification (0 on every metric);
   all rates are over the full sample count. Un-gameable.
3. **Subset:** stratified **5 images/species (~1,000)** for fast, cheap eval (`--n-per-species`,
   overridable). Mirrors voice-assistant's per-bucket stratification.
4. **Inference:** greedy generation (`do_sample=False`) for determinism; decode with
   `skip_special_tokens=False` so the `<|tool_call_*|>` markers survive for the parser.
5. **Parser reuse:** `formatting.parse_tool_call` reimplements the cookbook home-assistant
   `_extract_lfm2_tool_calls` JSON path — same format we train, so it round-trips.
6. **Baselines:** **un-fine-tuned LFM2.5-VL now** (same harness, no adapter → the headline lift).
   **BioCLIP deferred** to a follow-up (needs open_clip + a different pipeline).

**Files.** `src/field_logbook/evaluate.py` (Modal entrypoint), `eval_metrics.py`,
`formatting.parse_tool_call` + `prompt_messages`, `make evaluate` target, tests.

**Finding — first 450M eval (mode collapse) + fix (D009a).** First fine-tuned 450M eval: format
**100%**, species **1.0% (chance)**, trait-F1 0.197. A debug dump of predictions showed **mode
collapse** — the model emits a handful of species ("Prairie/Pine Warbler", "Barn Swallow") for
almost every image. Root cause: the collate masked only padding, so loss was spread over ~300
image/prompt/boilerplate tokens and the *varying* species name got negligible gradient (format is
repetitive → learned to 100%; species varies → not learned). **Fix:** mask the entire prompt
(per-sample prompt-only token length) so loss falls only on the assistant tool-call tokens
(~30× signal concentration); set `tokenizer.padding_side="right"` so the prompt prefix sits at
`[0:prompt_len]`. Changing this **one variable** and re-training 450M before touching capacity
(LoRA rank / 1.6B), to keep the experiment clean.

**Result (D009a).** Masking worked: species **1.0% → 16.5%**, trait-F1 **0.197 → 0.663**, format
~100% (n=200 smoke). Predictions are now image-conditioned and frequently **family-correct**
(warbler→warbler, wren→wren, tern→tern, kingfisher→kingfisher). **New error mode:** the model
free-generates species names and is **not anchored to the closed 200-class set** — it sometimes
invents plausible names ("Wood Chipper", "Barn Sparrow", "Orange winged Black Vireo"). Next lever =
anchor to the label set (candidate list in the prompt à la car-maker, and/or constrained decoding),
and/or step up to LFM2.5-VL-1.6B (D006 capacity path).

---

## D009b — Species anchoring (closed-set prompt)
**Status:** implemented; retrain + re-eval pending

**Context.** D009a left the model free-generating species names (hallucinations like "Wood Chipper",
"Black Crow"), capping species top-1 at **17.5%** despite frequent family-correct predictions.
Headline locked first: baseline (un-fine-tuned) **0%** format/species → fine-tuned (masked)
**99.8% format / 17.5% species / 0.644 trait-F1** (n=1000).

**Decision.** Inject the **200 candidate species names into the system prompt** (car-maker's approach),
built programmatically from `species_metadata.csv` via `data_preparation.species_names` so **train and
eval use the identical prompt** (`formatting.build_system_prompt`). Only species is anchored, not traits
(trait-F1 already 0.64 — keep one variable). The list lives in the prompt, which is masked during
training, so it conditions generation without diluting the loss (composes with D009a).

**Tradeoff.** ~800 extra prompt tokens/example → slower steps; acceptable, and matches car-maker.

**Result.** Hallucinations eliminated (all preds now valid species); species **17.5% → 20.7%**,
trait-F1 ~0.65 (n=1000). Errors are now overwhelmingly **family/genus-correct** (Crow↔Raven,
Baltimore↔Orchard Oriole, which-Tern) — the fine-grained-*capacity* signature, not a label bug. No
data *bug* found: gold `species_common` == the prompt-list strings, CUB labels are clean, and a bug
would scatter predictions randomly rather than cluster by family. BioCLIP ~70% on CUB ⇒ big headroom.

---

## D011 — Raising species accuracy (open; under investigation)
**Diagnostic added:** `evaluate --split train` to separate **underfit** (train acc also low ⇒
capacity/optimization) from **overfit** (train high, test low ⇒ data/generalization). ~30 imgs/species
makes overfit plausible.

**Diagnostic result.** Species train **29.7%** vs test **20.7%** (n=1000). Train acc is itself low ⇒
**underfitting-dominant** (the model can't fully fit even the training birds), with only a ~9-pt
overfit gap. **Verdict: capacity-bound** → proceed to **LFM2.5-VL-1.6B** with the same hyperparams
(clean 450M↔1.6B comparison); LoRA r=32 / more epochs are follow-ups if it still underfits. Cropping
(lever a) stays a secondary fix for the overfit gap.

**1.6B result (capacity confirmed).** Species **79.4%** (test, n=1000), trait-F1 **0.924**, format 100%
— vs 450M's 20.7% / 0.65. Capacity was the dominant bottleneck. Demo-quality (≈/> BioCLIP zero-shot
~70% on CUB). Remaining errors are near-identical congeners (American↔Fish Crow, Acadian↔Yellow-bellied
Flycatcher). **Dataset note:** training uses **all 5,994** CUB train images; eval is a 1,000-image
stratified subset of the 5,794 test. CUB (~30 imgs/species) is the entire available labeled set — "more
data" means augmentation or external images (iNaturalist/NABirds), not more of CUB. Next: 1.6B
`--split train` to check the overfit gap before investing in more data.

**1.6B train/test gap.** train **90.8%** vs test **79.4%** species (trait-F1 0.969 vs 0.924) — a
~11pt **overfit gap**. Capacity is solved (fits train); now **generalization-limited** ⇒ more
data/augmentation is the justified lever (user's intuition confirmed). Cheapest first step =
**augmentation** (crop/flip/jitter) before external images (iNaturalist). But 79.4% test is already
demo-quality, so gap-closing is *refinement* — D010 (on-device demo) is the higher-priority deliverable.

**Levers to weigh (post-diagnostic):**
- **(a) Image framing (revisits D007.7).** We train on full, uncropped CUB images — the bird is often
  small against clutter at ≤512px, likely capping fine detail. Training on bbox-cropped birds could
  sharpen signal and *may better match a "point at the bird" demo* (so not necessarily a realism loss).
- **(b) Capacity — LFM2.5-VL-1.6B** (D006 path); possibly LoRA r=32 / more epochs.
- **(c) BioCLIP ceiling** baseline for context.

---

## D010 — Export (merge + push to HF)
**Status:** built (`src/field_logbook/export.py`, `make export`); run pending HF **write** token

**Decision.** Merge the LoRA adapter into the base 1.6B (`merge_and_unload`) and `push_to_hub` the
merged model + processor to a HF repo, so the Gradio Space (and later GGUF/on-device) loads one
self-contained repo. The Modal job pushes directly (it has base+adapter+GPU+network). Requires the
`huggingface-secret` to hold a **write** token (read was enough for training; push needs write).

**Swap-safety (answers "is the demo coupled to this fine-tune?").** No — the demo references the
model by **repo id only**; a later augmented checkpoint re-exports to the same repo and the Space just
restarts. Zero app-logic change. So we build the demo now and refine the model independently.

---

## D012 — Demo Space (Gradio)
**Status:** **deployed & verified live** on HF Spaces (`yashwork-byte/field-naturalist-logbook`, ZeroGPU).

**Decision.** Standalone Gradio app loading the merged HF model `yashwork-byte/LFM2.5-VL-1.6B-field-logbook`;
image → anchored prompt → generate → `parse_tool_call` → rendered logbook card + raw JSON. Self-contained
(inlines prompt/parse logic, bundles `species_metadata.csv`) so it needs no `field_logbook` package.
Hardware **ZeroGPU** (1.6B VL is too slow on free CPU). Swap-safe: only `MODEL_ID` changes on re-export.

**Deployment notes / gotchas.**
- **`requirements.txt` must list `torchvision`.** LFM2.5-VL's image processor is the *fast* variant
  (`Lfm2VlImageProcessor`), which silently fails to register without `torchvision` → `AutoProcessor`
  raises a misleading "Unrecognized image processor" at load. Modal runs masked this because `trl`
  pulls `torchvision` transitively; the Space's lean requirements did not. Also added `spaces` (for the
  `@spaces.GPU` decorator) and `torch`. `gradio` is auto-installed by the `gradio` SDK.
- **The merged repo is fine as-is** — config/`processor_config.json` (with inline `image_processor_type`)
  match the base; the failure above was purely the missing runtime dep, not a bad export.
- **Parser parity verified.** The Space's inlined `parse_tool_call` round-trips a real prediction end to
  end (Black-footed Albatross → correct species/scientific/taxonomy + 3 traits), closing the
  train/serve-parser-divergence risk noted when the demo was built.
- **Deploy path:** `hf upload yashwork-byte/field-naturalist-logbook ./space . --repo-type=space` after
  `hf auth login` with a **write** token (`huggingface-cli` is deprecated → use `hf`).

---

## D014 — Precision/quantization sequencing (full-precision Space first, quantize for on-device)
**Status:** accepted

**Context.** Question raised after the Space went live: would it have been better to quantize the model
*before* pushing to the Space, or does quantization only matter for local/on-device?

**Decision.** Keep the order we used: **ship the full-precision (bf16) merged model on the GPU Space first,
then quantize as a separate on-device track.** Quantizing first would not have helped the Space and would
have slightly hurt it.

**Reasoning.**
- **The Space runs on a server-class GPU (ZeroGPU / A10G, ~24 GB).** The 1.6B model in bf16 is ~3.2 GB —
  it fits with large headroom and runs fast. Quantization (GGUF/Q4) exists to fit models into *constrained*
  CPU/edge environments; on a GPU it buys ~nothing and costs a little accuracy.
- **Different artifact, different runtime.** GGUF runs under llama.cpp/LEAP, not the
  transformers + ZeroGPU + Gradio path the Space uses. Quantization is therefore **not a precondition** for
  the Space; it's a parallel deliverable.
- **What each artifact proves.** The Space demonstrates the model's **accuracy + UX** — but being bf16 on a
  server GPU, it does **not** itself prove the "runs offline on-device" thesis. The **quantized GGUF build
  on a real device** is what substantiates the "local-first" headline. So quantization isn't a skipped
  optimization — it's the artifact that backs the pitch's core claim.

**Artifact plan.** Keep the full-precision merged repo for the Space; publish quantized weights as a
**separate `-GGUF` repo** for on-device. Do **not** swap the Space to GGUF (no GPU latency benefit, and the
Space's stack doesn't serve GGUF).

**Tradeoff.** Two repos/artifacts to maintain, but they target two runtimes and two halves of the story
(demo accuracy vs. local-first proof). Quantization work itself is tracked in D013.

---

## D013 — GGUF quantization + on-device proof (the local-first deliverable per D014)
**Status:** done — GGUF built, evaluated on the held-out CUB test split, and published. LEAP on-device app
is the open follow-up.

**Context.** Convert the merged 1.6B to GGUF and prove it runs offline producing the structured
`log_observation` tool call — the artifact that backs the "local-first" pitch (D014). Run locally on the Mac
(the authentic on-device venue) via llama.cpp; Liquid ships first-class LFM2-VL GGUF support.

**What was built.** From `yashwork-byte/LFM2.5-VL-1.6B-field-logbook`, via llama.cpp `convert_hf_to_gguf.py`:
language model GGUF (f16 → quantized) **+** a separate **mmproj** (SigLIP2 vision encoder) GGUF. Quantized to
**Q8_0** (1.2 GB) and **Q4_K_M** (697 MB); mmproj kept at **Q8_0** (556 MB). Brew binaries run inference
(`llama-mtmd-cli` / `llama-server`); a current-master build was needed (brew 9730 was stale vs the converter).

**Finding 1 — single-tile preprocessing is required (NOT a llama.cpp bug).** Full-resolution photos
(>~512 px) get split into multiple tiles, which is **out-of-distribution** for this fine-tune (trained on
~500 px single-tile CUB images) and **breaks the structured output** (garbage / empty tool call), while plain
captioning still works. Proven to be a *model/training* effect, not a runtime issue: the **bf16 Space fails
identically** on a 960 px image and both bf16 and GGUF work once resized. **Fix:** downscale so the longest
side ≤512 px (one tile). This also fixed a **latent bug in the live Space** (D012), which previously returned
"could not identify" on large photos — patched with `image.thumbnail((512, 512))` (commit `2799eec`).

**Finding 2 — accuracy floor (answers D014's "measure before deciding on augmentation").** Layered metrics on
the **same 1000-image (5/species) CUB test subset** as the bf16 run, single-tile ≤512 px, strict scoring:

| Model | format | species top-1 | trait-F1 |
|---|---|---|---|
| bf16 (reference, full-res) | ~100% | 79.4% | 0.924 |
| **Q8_0** (on-device) | **100%** | **77.9%** | **0.913** |
| Q4_K_M (on-device) | 81.8% | 56.7% | 0.648 |

**Decision: ship Q8_0** — effectively lossless (−1.5 pts species), still ≈/above BioCLIP zero-shot (~70%).
**Q4_K_M is not viable** for this fine-tune: it collapses format compliance to ~82% (intermittently fails to
emit a valid tool call) and loses ~21 pts species. Published as a documented "not recommended" option only.

**Finding 3 — latency.** Single photo ≈ **~4 s on MacBook Air (Metal)**: ~2.9 s prefill (vision encode +
256 image tokens) + ~1.4 s generating ~62 tool-call tokens. Levers (mostly already applied): single-tile
images (~6× fewer vision tokens), cached constant 200-species system prompt (one-time KV cost), mobile
NPU/GPU via LEAP, LFM2's edge-optimized architecture. Q8-vs-Q4 barely affects *latency* here (short output;
vision encode dominates and uses the same Q8 mmproj) — so Q8 wins on both accuracy and latency. Real mobile
numbers still need a LEAP on-device run (open).

**Published.** `yashwork-byte/LFM2.5-VL-1.6B-field-logbook-GGUF`: `*-Q8_0.gguf` (recommended),
`*-Q4_K_M.gguf` (not recommended), `mmproj-*-Q8_0.gguf` (required, shared) + model card documenting the
≤512 px requirement and the accuracy table.

---

## D015 — Demo surface: the HF Space is the demo; no dedicated on-device app (for now)
**Status:** decided

**Context.** Weighed building a real on-device app (Android via LEAP, or in-browser via WebGPU) for a live
mobile latency/UX proof, against using the existing Gradio Space.

**Decision.** **Use the live Space as the demo. Do not build a dedicated mobile or browser app for now.**

**Reasoning.**
- The Space already delivers the interactive **accuracy + UX** demo.
- The **local-first/on-device thesis is already substantiated by D013**: the Q8_0 GGUF runs fully offline via
  llama.cpp at **77.9% species / 0.913 trait-F1**, ~4 s/photo on the laptop. That measured on-device evidence
  backs the pitch without a polished app — Space shows it works, GGUF repo + numbers show it's local-capable.
- Both app routes cost real effort for marginal pitch value right now:
  - **Android (LEAP):** no local Android toolchain (no Android Studio/JDK/SDK), needs a physical device + a
    full build — heavy setup.
  - **Browser (WebGPU):** uses **ONNX Runtime + transformers.js, not our GGUF** — would need a *separate ONNX
    export* of the fine-tune (the cookbook `vl-webgpu-demo` loads ONNX, e.g. `LiquidAI/LFM2.5-VL-1.6B-WebGPU`).
    The GGUF work does not transfer.

**Tradeoff.** No live "tap on a phone/browser" demo; the on-device story is told via the GGUF repo + measured
numbers instead. If a live on-device demo later becomes worth it, the **browser/WebGPU (ONNX) path is the
lowest-friction on a laptop**; mobile LEAP is the most on-brand.

---

## D016 — Known limitations: open-world inputs (out of MVP scope)
**Status:** open (documented; deliberately not fixing now — no retrain)

**Context.** Surfaced testing the live Space with inputs outside the CUB-200 catalog.

**Limitations.**
1. **No abstain / non-bird rejection.** The fine-tune *always* emits `log_observation`; a non-bird (e.g. a cat
   photo) is forced into the nearest of the 200 classes. The model is a 200-class CUB classifier (D003 scope),
   not a bird *detector*.
2. **Off-catalog birds.** CUB-200 contains **no eagles/hawks/raptors**; a bald eagle yields a pretraining-derived
   name ("American Eagle" / *Haliaeetus leucocephalus*) that is not a catalog key, so the Space's exact-name
   taxonomy lookup returns **blank order/family**. The blank taxonomy is effectively an off-catalog signal.
3. **Soft anchoring.** The 200-species prompt is a *soft* constraint (D009b); for strongly out-of-distribution
   inputs the model can override it and emit a non-catalog name.

**Future work (none done; no retrain now).**
- **App-side off-catalog warning** — if predicted species ∉ `species_metadata.csv`, flag "not in catalog"
  instead of blank taxonomy. Catches off-catalog *birds* (eagle); will *not* catch non-birds (cats map to an
  in-catalog name).
- **Confidence-based abstain** — the logits-confidence from D004 was never implemented.
- **Negative training examples** (non-birds → no log) to learn rejection — requires retraining.

---

## D017 — Generalize the template: offline, private medical triage VLM (proposed)
**Status:** proposed (idea — high value, high stakes; hard safety/regulatory prerequisites before any build)

**Context.** The field-naturalist pipeline is a **reusable template** (D001's original intent): image →
fine-tuned small VLM → structured tool call → app enrichment → layered eval → on-device GGUF. The highest-value
application of that template: **offline, privacy-preserving first-aid/triage guidance from a photo of an injury
or visible illness** — for when there is no connectivity (disaster, remote, field) or the user will not send
medical images to a cloud LLM. The offline + privacy rationale is *stronger* here than for birds.

**Why it fits the template (1:1 methodology mapping).**
| Field-naturalist | Medical-triage analogue |
|---|---|
| Taxon + dataset (CUB-200, 312 attributes) | Curated medical-image dataset with **clinician-validated** labels + visible signs |
| `log_observation(species, scientific, traits[])` | `assess(condition_candidates[], observed_signs[], **urgency**, **recommended_action**)` |
| Closed-set species anchoring (D009b) | Closed-set of in-scope conditions; **explicit "unknown / not in scope"** option |
| Layered eval: format / species / trait-F1 | Layered eval — but **sensitivity on emergencies is the primary metric**, not accuracy |
| On-device GGUF (D013), ≤512px single-tile | Same on-device path; same preprocessing discipline |

**What makes this MUCH harder and riskier than birds — hard prerequisites, not afterthoughts.**
1. **Triage, not diagnosis.** Frame strictly as first-aid/triage decision-support, **never a substitute for
   professional care**. Default action bias toward "seek professional help."
2. **Confident-wrong is dangerous here.** D016's *no-abstain* limitation becomes a **hard blocker**: an
   uncertainty/abstain path is mandatory. Recall this exact model confidently logged a *cat as a bird* and gave
   an off-catalog eagle a plausible-but-wrong answer — that failure mode is unacceptable in medicine.
3. **Sensitivity over accuracy.** False negatives (missing a serious condition) are catastrophic; optimize to
   never miss an emergency, accept more false positives ("get this checked").
4. **Regulatory + liability.** Diagnostic/treatment advice likely makes it a **regulated medical device**
   (FDA/CE) with real legal exposure; needs clinical validation and appropriate disclaimers.
5. **Data + bias.** Ground-truth medical image data is scarce, expensive, and **biased** (e.g. dermatology
   skin-tone bias); far harder to source/grade than CUB's clean attributes.
6. **Accuracy bar.** A 1.6B VLM at ~79% on 200 birds is fine for a demo; it is **nowhere near** a medical
   safety bar. Capacity/scope must be matched to a very narrow, well-defined problem.

**Direction (if pursued).** Treat the bird project as the *safe* proof that the template works, then start the
medical version **extremely narrow and abstain-first** (a few well-defined, visually-obvious first-aid
situations), with sensitivity-first eval, prominent "consult a professional" framing, and clinical/regulatory
input before anything resembling a public release. The on-device + privacy story is the genuine win; the safety
scaffolding is the price of admission.

---

## Open / upcoming decisions
- **Refinement (open):** augmentation turn (close the ~11 pt overfit gap); BioCLIP ceiling baseline;
  **Q5_K_M/Q6_K** as an accuracy-preserving smaller-than-Q8 GGUF if a smaller on-device footprint is wanted.
