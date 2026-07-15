"""Single place for project path construction (house style)."""

import os
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    return project_root() / "data"


def cub_dir() -> Path:
    """Extracted CUB_200_2011 directory. Override with the CUB_DIR env var."""
    env = os.environ.get("CUB_DIR")
    return Path(env) if env else data_dir() / "CUB_200_2011"


def species_metadata_path() -> Path:
    return data_dir() / "species_metadata.csv"


def processed_dir() -> Path:
    return data_dir() / "processed"
