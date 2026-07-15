"""Fine-tuning configuration (Pydantic-settings), loaded from a YAML in configs/.

One config file per experiment/model (house style). Validation, defaults, and
env-var override come for free; the experiment name is auto-derived if unset.
"""

from datetime import datetime
from pathlib import Path
from typing import Self

import yaml
from pydantic import model_validator
from pydantic_settings import BaseSettings

from .paths import project_root


class FineTuningConfig(BaseSettings):
    seed: int = 23

    # Model
    model_name: str = "LiquidAI/LFM2-VL-450M"

    # Data — CUB archive is downloaded to the Modal volume at run time
    cub_archive_url: str

    # Prompts (the train/serve-shared shape)
    system_prompt: str
    user_instruction: str

    # LoRA
    use_peft: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    ]

    # Training
    learning_rate: float = 2e-4
    num_train_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    logging_steps: int = 10
    max_steps: int | None = None  # smoke-test override (env: MAX_STEPS); None = full epochs

    # Tracking
    use_wandb: bool = True
    wandb_project: str = "field-logbook"
    wandb_experiment_name: str | None = None

    # Output (on the Modal volume)
    output_dir: str = "/vol/checkpoints"

    @classmethod
    def from_yaml(cls, file_name: str) -> Self:
        path = project_root() / "configs" / file_name
        with open(path) as f:
            return cls(**yaml.safe_load(f))

    @model_validator(mode="after")
    def _set_experiment_name(self) -> Self:
        if self.wandb_experiment_name is None:
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.wandb_experiment_name = f"{self.model_name.split('/')[-1]}-{ts}"
        return self
