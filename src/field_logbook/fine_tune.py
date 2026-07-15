"""Modal entrypoint: ensure CUB on the volume -> run data prep -> LoRA SFT of LFM2-VL.

    uv run modal run -m field_logbook.fine_tune --config-file-name LFM2.5-VL-450M.yaml
"""

import os
import tarfile
import urllib.request
from pathlib import Path

from .config import FineTuningConfig
from .modal_infra import get_app, get_image, get_retries, get_secrets, get_volume

VOL = "/vol"

app = get_app("field-logbook")
image = (
    get_image()
    .add_local_python_source("field_logbook")
    .add_local_file("data/species_metadata.csv", "/root/species_metadata.csv")
)
volume = get_volume("field-logbook")


def _ensure_cub(url: str) -> Path:
    """Download + extract the CUB archive to the volume once; return its root."""
    root = Path(VOL) / "CUB_200_2011"
    if (root / "images.txt").exists():
        return root
    archive = Path(VOL) / "CUB_200_2011.tgz"
    if not archive.exists():
        print(f"downloading CUB from {url} ...")
        urllib.request.urlretrieve(url, archive)
    print("extracting CUB ...")
    with tarfile.open(archive) as t:
        t.extractall(VOL)
    return root


@app.function(
    image=image,
    gpu="L40S",
    volumes={VOL: volume},
    secrets=get_secrets(),
    timeout=2 * 60 * 60,
    retries=get_retries(1),
    single_use_containers=True,  # fresh container on retry
)
def fine_tune(config: FineTuningConfig):
    from PIL import Image
    from trl import SFTConfig, SFTTrainer

    from . import data_preparation as dp
    from .formatting import build_system_prompt, conversation, prompt_messages
    from .loaders import load_model_and_processor, load_train_dataset

    cub = _ensure_cub(config.cub_archive_url)
    images_root = cub / "images"
    processed = Path(VOL) / "processed"
    dp.write_jsonl(dp.build_examples(cub, Path("/root/species_metadata.csv")), processed)

    if config.use_wandb:
        import wandb

        wandb.init(project=config.wandb_project, name=config.wandb_experiment_name, config=config.model_dump())
    else:
        os.environ["WANDB_DISABLED"] = "true"

    model, processor = load_model_and_processor(config)
    processor.tokenizer.padding_side = "right"  # so the prompt prefix is at [0:prompt_len]
    dataset = load_train_dataset(processed / "train.jsonl")

    # Anchor generation to the closed 200-species set (D009b); same prompt at eval.
    system_prompt = build_system_prompt(
        config.system_prompt, dp.species_names(Path("/root/species_metadata.csv"))
    )

    def collate(samples):
        images = [Image.open(images_root / s["image"]).convert("RGB") for s in samples]
        messages = [
            conversation(
                system_prompt,
                config.user_instruction,
                img,
                s["species_common"],
                s["species_scientific"],
                s["traits"],
            )
            for s, img in zip(samples, images)
        ]
        batch = processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=False,
            padding=True,  # pad variable-length sequences so the batch stacks
        )
        labels = batch["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        # Mask the prompt (system + image + user + assistant header) so loss falls
        # ONLY on the assistant tool-call tokens. Without this the species signal is
        # drowned by ~300 boilerplate tokens and the model collapses to a few guesses.
        for i, img in enumerate(images):
            prompt_len = processor.apply_chat_template(
                [prompt_messages(system_prompt, config.user_instruction, img)],
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
            )["input_ids"].shape[1]
            labels[i, :prompt_len] = -100
        batch["labels"] = labels
        return batch

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        data_collator=collate,
        args=SFTConfig(
            output_dir=config.output_dir,
            num_train_epochs=config.num_train_epochs,
            max_steps=config.max_steps or -1,  # -1 = use epochs; >0 = smoke test
            per_device_train_batch_size=config.batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            learning_rate=config.learning_rate,
            warmup_ratio=config.warmup_ratio,
            weight_decay=config.weight_decay,
            logging_steps=config.logging_steps,
            seed=config.seed,
            bf16=True,
            report_to="wandb" if config.use_wandb else "none",
            remove_unused_columns=False,
            dataset_kwargs={"skip_prepare_dataset": True},
        ),
    )
    trainer.train()

    save_dir = Path(config.output_dir) / config.wandb_experiment_name
    trainer.save_model(str(save_dir))
    processor.save_pretrained(str(save_dir))
    volume.commit()
    print(f"saved adapter + processor to {save_dir}")


@app.local_entrypoint()
def main(config_file_name: str = "LFM2.5-VL-450M.yaml"):
    fine_tune.remote(FineTuningConfig.from_yaml(config_file_name))
