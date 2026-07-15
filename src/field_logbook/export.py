"""Modal entrypoint: merge a LoRA checkpoint into the base LFM2.5-VL and push the
merged model to the Hugging Face Hub, so a Space (and later GGUF/on-device) loads
one self-contained repo (D010).

    uv run modal run -m field_logbook.export \
        --checkpoint LFM2.5-VL-1.6B-<timestamp> --repo-id <username>/LFM2.5-VL-1.6B-field-logbook

Requires the `huggingface-secret` Modal secret to hold a HF token with WRITE access.
"""

import json
from pathlib import Path

from .modal_infra import get_app, get_image, get_secrets, get_volume

VOL = "/vol"

app = get_app("field-logbook-export")
image = get_image().add_local_python_source("field_logbook")
volume = get_volume("field-logbook")


@app.function(image=image, gpu="L40S", volumes={VOL: volume}, secrets=get_secrets(), timeout=60 * 60)
def export(checkpoint: str, repo_id: str):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    ckpt = Path(f"{VOL}/checkpoints/{checkpoint}")
    base = json.loads((ckpt / "adapter_config.json").read_text())["base_model_name_or_path"]
    print(f"base={base}  adapter={checkpoint}  ->  {repo_id}")

    processor = AutoProcessor.from_pretrained(base, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(base, trust_remote_code=True, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, str(ckpt)).merge_and_unload()

    model.push_to_hub(repo_id, private=False)
    processor.push_to_hub(repo_id, private=False)
    print(f"pushed merged model + processor to https://huggingface.co/{repo_id}")


@app.local_entrypoint()
def main(checkpoint: str, repo_id: str):
    export.remote(checkpoint, repo_id)
