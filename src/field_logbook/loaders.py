"""Load the base LFM2-VL model + processor (optionally LoRA-wrapped) and the
processed training dataset. Imported only inside the Modal container.
"""

import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor

from .config import FineTuningConfig


def load_model_and_processor(config: FineTuningConfig):
    processor = AutoProcessor.from_pretrained(config.model_name, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        config.model_name, trust_remote_code=True, dtype=torch.bfloat16
    )
    if config.use_peft:
        model = get_peft_model(
            model,
            LoraConfig(
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                target_modules=config.lora_target_modules,
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
        model.print_trainable_parameters()
    return model, processor


def load_train_dataset(jsonl_path) -> Dataset:
    """Dataset of raw prep records; images are loaded lazily in the collate fn."""
    rows = [json.loads(line) for line in Path(jsonl_path).read_text().splitlines() if line.strip()]
    return Dataset.from_list(rows)
