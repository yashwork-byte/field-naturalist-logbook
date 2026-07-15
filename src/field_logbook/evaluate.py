"""Modal entrypoint: evaluate a fine-tuned (or baseline) LFM2.5-VL on the held-out
CUB test split with layered metrics (D009).

    # fine-tuned adapter:
    uv run modal run -m field_logbook.evaluate --checkpoint LFM2.5-VL-450M-<timestamp>
    # un-fine-tuned baseline (no adapter, shows the lift):
    uv run modal run -m field_logbook.evaluate

Strict scoring: a non-parseable output counts as a failed identification (0 on
every metric), with all rates over the full sample count.
"""

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from .config import FineTuningConfig
from .modal_infra import get_app, get_image, get_secrets, get_volume

VOL = "/vol"

app = get_app("field-logbook-eval")
image = (
    get_image()
    .add_local_python_source("field_logbook")
    .add_local_file("data/species_metadata.csv", "/root/species_metadata.csv")
)
volume = get_volume("field-logbook")


def _stratified(rows: list[dict], n_per_species: int) -> list[dict]:
    by = defaultdict(list)
    for r in rows:
        by[r["species_common"]].append(r)
    out = []
    for sp in sorted(by):
        out.extend(sorted(by[sp], key=lambda r: r["image"])[:n_per_species])
    return out


@app.function(image=image, gpu="L40S", volumes={VOL: volume}, secrets=get_secrets(), timeout=60 * 60)
def evaluate(config: FineTuningConfig, checkpoint: str, n_per_species: int, split: str):
    import torch
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from . import data_preparation as dp
    from .eval_metrics import species_correct, trait_prf
    from .formatting import build_system_prompt, parse_tool_call, prompt_messages

    # Base model comes from the checkpoint (adapter_config) so eval can't be run
    # against the wrong size; falls back to the config for the baseline (no adapter).
    tag = "baseline"
    model_name = config.model_name
    if checkpoint:
        ckpt_dir = Path(f"{VOL}/checkpoints/{checkpoint}")
        adapter_cfg = json.loads((ckpt_dir / "adapter_config.json").read_text())
        model_name = adapter_cfg.get("base_model_name_or_path", model_name)
        tag = checkpoint

    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_name, trust_remote_code=True, dtype=torch.bfloat16
    )
    if checkpoint:
        model = PeftModel.from_pretrained(model, str(ckpt_dir))
    model = model.to("cuda").eval()

    rows = [
        json.loads(line)
        for line in (Path(VOL) / "processed" / f"{split}.jsonl").read_text().splitlines()
        if line.strip()
    ]
    rows = _stratified(rows, n_per_species)
    images_root = Path(VOL) / "CUB_200_2011" / "images"

    # Same anchored prompt as training (D009b).
    system_prompt = build_system_prompt(
        config.system_prompt, dp.species_names(Path("/root/species_metadata.csv"))
    )

    n = len(rows)
    fmt_ok = sp_ok = 0
    f1_sum = 0.0
    for i, r in enumerate(rows, 1):
        img = Image.open(images_root / r["image"]).convert("RGB")
        inputs = processor.apply_chat_template(
            [prompt_messages(system_prompt, config.user_instruction, img)],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        ).to("cuda")
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
        gen = out[0][inputs["input_ids"].shape[1] :]
        call = parse_tool_call(processor.decode(gen, skip_special_tokens=False))
        if call is None:
            continue  # format failure → 0 on every metric
        fmt_ok += 1
        args = call.get("arguments", {})
        if species_correct(
            args.get("species_common", ""), args.get("species_scientific", ""),
            r["species_common"], r["species_scientific"],
        ):
            sp_ok += 1
        f1_sum += trait_prf(args.get("traits", []), r["traits"])[2]
        if i <= 15:
            print(f"  gold={r['species_common']!r} | pred={args.get('species_common', '')!r} | traits={args.get('traits', [])}")
        if i % 50 == 0:
            print(f"[{i}/{n}] format={fmt_ok/i:.1%} species={sp_ok/i:.1%} traitF1={f1_sum/i:.3f}")

    report = (
        f"# Eval: {tag}\n\n"
        f"- model: {model_name}\n"
        f"- split: {split}\n"
        f"- samples: {n} ({n_per_species}/species)\n\n"
        f"| metric | score |\n|---|---|\n"
        f"| format compliance | {fmt_ok / n:.1%} |\n"
        f"| species accuracy (top-1) | {sp_ok / n:.1%} |\n"
        f"| trait F1 (mean) | {f1_sum / n:.3f} |\n"
    )
    print("\n" + report)
    out_dir = Path(VOL) / "eval_results"
    out_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out_dir / f"{ts}_{tag}_{split}.md").write_text(report)
    volume.commit()
    print(f"saved results to {VOL}/eval_results/{ts}_{tag}.md")


@app.local_entrypoint()
def main(config_file_name: str = "LFM2.5-VL-450M.yaml", checkpoint: str = "", n_per_species: int = 5, split: str = "test"):
    evaluate.remote(FineTuningConfig.from_yaml(config_file_name), checkpoint, n_per_species, split)
