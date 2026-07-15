"""Modal infrastructure factories (house style).

Heavy training deps are installed here in the image, not in the local project.
HF_HOME points at the volume so model downloads cache across runs.
"""

import modal


def get_app(name: str) -> modal.App:
    return modal.App(name)


def get_image() -> modal.Image:
    return (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install(
            "torch",
            "torchvision",
            "transformers>=5.1",  # LFM2.5-VL requires transformers >= 5.1
            "trl>=0.12",
            "peft>=0.13",
            "datasets>=2.0",
            "accelerate>=0.34",
            "pillow",
            "wandb",
            "huggingface_hub",
            "bitsandbytes",
            "pyyaml",
            "pydantic-settings",
        )
        .env({"HF_HOME": "/vol/hf_cache"})
    )


def get_volume(name: str) -> modal.Volume:
    return modal.Volume.from_name(name, create_if_missing=True)


def get_secrets() -> list[modal.Secret]:
    # Both must exist; wandb-secret can hold a dummy key if use_wandb=false.
    return [
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("wandb-secret"),
    ]


def get_retries(max_retries: int) -> modal.Retries:
    return modal.Retries(initial_delay=0.0, max_retries=max_retries)
