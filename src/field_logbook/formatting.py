"""Shared train/serve formatting (D008.4).

The assistant target is LFM2 tool-call text so the cookbook's home-assistant
`_extract_lfm2_tool_calls` parser handles inference output unchanged. SFT learns
the target string; we do not depend on native tool-template support in LFM2-VL.
"""

import json
import re

TOOL_NAME = "log_observation"


def tool_call_text(species_common: str, species_scientific: str, traits: list[str]) -> str:
    call = {
        "name": TOOL_NAME,
        "arguments": {
            "species_common": species_common,
            "species_scientific": species_scientific,
            "traits": traits,
        },
    }
    return f"<|tool_call_start|>[{json.dumps(call)}]<|tool_call_end|>"


def conversation(
    system_prompt: str,
    user_instruction: str,
    image,
    species_common: str,
    species_scientific: str,
    traits: list[str],
) -> list[dict]:
    """Chat messages for processor.apply_chat_template: image in, tool call out."""
    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": user_instruction},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": tool_call_text(species_common, species_scientific, traits)},
            ],
        },
    ]


def prompt_messages(system_prompt: str, user_instruction: str, image) -> list[dict]:
    """Inference-time messages (no assistant turn) for generation."""
    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": user_instruction},
            ],
        },
    ]


_TOOL_CALL_RE = re.compile(r"<\|tool_call_start\|>(.*?)<\|tool_call_end\|>", re.DOTALL)


def parse_tool_call(text: str) -> dict | None:
    """Parse the model's LFM2 tool-call output back to {name, arguments}; None if absent/malformed."""
    match = _TOOL_CALL_RE.search(text or "")
    if not match:
        return None
    try:
        parsed = json.loads(match.group(1).strip())
    except json.JSONDecodeError:
        return None
    calls = parsed if isinstance(parsed, list) else [parsed]
    if not calls or not isinstance(calls[0], dict):
        return None
    call = calls[0]
    args = call.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}
    return {"name": call.get("name"), "arguments": args}


def build_system_prompt(base_prompt: str, species: list[str]) -> str:
    """Anchor generation to the closed label set by listing candidates in the prompt."""
    listing = "\n".join(f"- {s}" for s in species)
    return (
        f"{base_prompt}\n\n"
        f"Set species_common to exactly one of these {len(species)} species:\n{listing}"
    )
