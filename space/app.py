"""Field Naturalist's Offline Logbook — Gradio Space.

A fine-tuned LFM2.5-VL-1.6B identifies the bird in a photo and emits a
log_observation tool call, which we render as a structured logbook entry.
Self-contained (no field_logbook package) so it runs standalone on HF Spaces.
"""

import csv
import json
import re
from datetime import datetime, timezone

import gradio as gr
import spaces
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "yashwork-byte/LFM2.5-VL-1.6B-field-logbook"
USER_INSTRUCTION = "Identify and log this observation."
BASE_SYSTEM_PROMPT = (
    "You are a field naturalist assistant. Identify the bird in the photo and log the "
    "observation by calling the log_observation tool. Choose traits only from observable "
    "plumage and structure."
)


def _load_species(path: str = "species_metadata.csv") -> dict:
    with open(path, newline="") as f:
        return {row["common_name"]: row for row in csv.DictReader(f)}


SPECIES = _load_species()
SYSTEM_PROMPT = (
    f"{BASE_SYSTEM_PROMPT}\n\n"
    f"Set species_common to exactly one of these {len(SPECIES)} species:\n"
    + "\n".join(f"- {s}" for s in sorted(SPECIES))
)

processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, trust_remote_code=True, dtype=torch.bfloat16)

_TOOL_CALL_RE = re.compile(r"<\|tool_call_start\|>(.*?)<\|tool_call_end\|>", re.DOTALL)


def parse_tool_call(text: str):
    m = _TOOL_CALL_RE.search(text or "")
    if not m:
        return None
    try:
        parsed = json.loads(m.group(1).strip())
    except json.JSONDecodeError:
        return None
    calls = parsed if isinstance(parsed, list) else [parsed]
    return calls[0] if calls and isinstance(calls[0], dict) else None


@spaces.GPU
def identify(image):
    if image is None:
        return "Upload a bird photo to log an observation.", {}
    # The model was fine-tuned on single-tile (~500px) CUB images. Larger photos get
    # split into multiple tiles, which is out-of-distribution and breaks the tool call.
    # Downscale so the longest side is <=512px (one tile) to match the training regime.
    image.thumbnail((512, 512))
    model.to("cuda")
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": USER_INSTRUCTION}]},
    ]
    inputs = processor.apply_chat_template(
        [messages], tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True
    ).to("cuda")
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    gen = out[0][inputs["input_ids"].shape[1] :]
    call = parse_tool_call(processor.decode(gen, skip_special_tokens=False))
    if call is None:
        return "Could not identify a bird in this image.", {}

    args = call.get("arguments", {})
    common = args.get("species_common", "Unknown")
    meta = SPECIES.get(common, {})
    entry = {
        "species_common": common,
        "species_scientific": args.get("species_scientific", "") or meta.get("scientific_name", ""),
        "taxonomy": {"order": meta.get("order", ""), "family": meta.get("family", "")},
        "traits": args.get("traits", []),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    card = (
        f"## {entry['species_common']}\n"
        f"*{entry['species_scientific']}* — {entry['taxonomy']['family']} ({entry['taxonomy']['order']})\n\n"
        f"**Observed traits:** {', '.join(entry['traits']) or '—'}\n\n"
        f"<sub>logged {entry['timestamp']}</sub>"
    )
    return card, entry


demo = gr.Interface(
    fn=identify,
    inputs=gr.Image(type="pil", label="Bird photo"),
    outputs=[gr.Markdown(label="Logbook entry"), gr.JSON(label="log_observation")],
    title="🐦 Field Naturalist's Offline Logbook",
    description=(
        "A fine-tuned **LFM2.5-VL-1.6B** identifies the bird and logs a structured observation — "
        "species, taxonomy, and observed traits — small enough to run on-device."
    ),
)

if __name__ == "__main__":
    demo.launch()
