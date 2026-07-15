"""Turn CUB-200-2011 into log_observation tool-call training examples (D007).

Each output record (one per image) carries only what the model is trained to
produce, plus the image path and split:
    {"image", "split", "species_common", "species_scientific", "traits"}

Chat-template / tool-call formatting happens at the training stage, not here, so
the same records feed both fine-tuning and evaluation.
"""

import argparse
import csv
import json
from pathlib import Path

from .paths import cub_dir, processed_dir, species_metadata_path
from .traits import build_class_traits


def _read_id_map(path: Path) -> dict[int, str]:
    """Files of the form '<id> <value>' -> {id: value}."""
    out: dict[int, str] = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        key, value = line.split(maxsplit=1)
        out[int(key)] = value
    return out


def _read_int_map(path: Path) -> dict[int, int]:
    return {k: int(v) for k, v in _read_id_map(path).items()}


def _resolve_attributes_txt(cub: Path) -> Path:
    """attributes.txt ships in different places across CUB redistributions."""
    for cand in (cub / "attributes.txt", cub / "attributes" / "attributes.txt", cub.parent / "attributes.txt"):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"attributes.txt not found near {cub}")


def load_species_metadata(csv_path: Path) -> dict[str, dict[str, str]]:
    """species_metadata.csv keyed by CUB class folder name.

    Columns: class_name, common_name, scientific_name, order, family.
    """
    with open(csv_path, newline="") as f:
        return {row["class_name"]: row for row in csv.DictReader(f)}


def species_names(csv_path: Path) -> list[str]:
    """Sorted unique common names — the closed candidate set for prompt anchoring."""
    return sorted({row["common_name"] for row in load_species_metadata(csv_path).values()})


def build_examples(cub: Path, species_csv: Path) -> list[dict]:
    classes = _read_id_map(cub / "classes.txt")              # {class_id: "001.Foo"}
    images = _read_id_map(cub / "images.txt")                # {image_id: "001.Foo/x.jpg"}
    image_class = _read_int_map(cub / "image_class_labels.txt")
    split = _read_int_map(cub / "train_test_split.txt")      # 1=train, 0=test
    class_traits = build_class_traits(
        _resolve_attributes_txt(cub),
        cub / "attributes" / "class_attribute_labels_continuous.txt",
    )
    species = load_species_metadata(species_csv)

    examples = []
    for image_id, rel_path in images.items():
        class_name = classes[image_class[image_id]]
        meta = species[class_name]
        examples.append(
            {
                "image": rel_path,
                "split": "train" if split[image_id] == 1 else "test",
                "species_common": meta["common_name"],
                "species_scientific": meta["scientific_name"],
                "traits": class_traits[image_class[image_id]],
            }
        )
    return examples


def write_jsonl(examples: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        rows = [e for e in examples if e["split"] == split]
        out_path = out_dir / f"{split}.jsonl"
        with open(out_path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {len(rows)} {split} examples to {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare CUB-200-2011 tool-call examples.")
    p.add_argument("--cub-dir", type=Path, default=cub_dir())
    p.add_argument("--species-csv", type=Path, default=species_metadata_path())
    p.add_argument("--out-dir", type=Path, default=processed_dir())
    args = p.parse_args()

    examples = build_examples(args.cub_dir, args.species_csv)
    write_jsonl(examples, args.out_dir)


if __name__ == "__main__":
    main()
