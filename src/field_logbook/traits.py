"""Curated trait vocabulary and per-class trait sets from CUB-200-2011 attributes.

Decision D007.3: reduce CUB's 312 binary attributes to ~70 human-readable trait
phrases drawn from 8 high-signal attribute groups, derived from class-level
percentages (>50% annotator agreement), capped at 5 per class.
"""

import re
from pathlib import Path

# 8 high-signal, visually-obvious attribute groups (D007.3).
SELECTED_GROUPS = (
    "primary_color",
    "size",
    "bill_shape",
    "wing_color",
    "head_pattern",
    "breast_pattern",
    "throat_color",
    "crown_color",
)

# How each group's value is phrased as a natural-language trait.
_PHRASE_TEMPLATES = {
    "primary_color": "{v} overall",
    "size": "{v}",
    "bill_shape": "{v} bill",
    "wing_color": "{v} wings",
    "head_pattern": "{v} head",
    "breast_pattern": "{v} breast",
    "throat_color": "{v} throat",
    "crown_color": "{v} crown",
}

PRESENCE_THRESHOLD = 50.0  # % annotator agreement
MAX_TRAITS_PER_CLASS = 5


def _clean_value(value: str) -> str:
    value = re.sub(r"\(.*?\)", "", value)  # drop parentheticals e.g. (5_-_9_in)
    value = value.replace("_", " ")
    return re.sub(r"\s+", " ", value).strip()


def phrase_trait(group: str, value: str) -> str:
    return _PHRASE_TEMPLATES[group].format(v=_clean_value(value))


def parse_attributes(attributes_txt: Path) -> dict[int, tuple[str, str]]:
    """attributes.txt -> {attr_id: (group, value)} for SELECTED_GROUPS only.

    Line format: '<id> has_<group>::<value>'.
    """
    selected: dict[int, tuple[str, str]] = {}
    for line in Path(attributes_txt).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        attr_id_str, name = line.split(maxsplit=1)
        group_part, value = name.split("::", 1)
        group = group_part.removeprefix("has_")
        if group in SELECTED_GROUPS:
            selected[int(attr_id_str)] = (group, value)
    return selected


def build_class_traits(
    attributes_txt: Path,
    class_attr_continuous_txt: Path,
    threshold: float = PRESENCE_THRESHOLD,
    cap: int = MAX_TRAITS_PER_CLASS,
) -> dict[int, list[str]]:
    """{class_id: [trait phrases]} using class-level attribute percentages.

    class_attribute_labels_continuous.txt: one line per class (1-indexed), each
    line is 312 space-separated floats in [0, 100]. Traits are kept when the
    percentage exceeds `threshold`, ranked by percentage, and capped at `cap`.
    """
    selected = parse_attributes(attributes_txt)
    class_traits: dict[int, list[str]] = {}
    lines = Path(class_attr_continuous_txt).read_text().splitlines()
    for idx, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        values = [float(x) for x in line.split()]
        present = [
            (values[attr_id - 1], phrase_trait(group, value))
            for attr_id, (group, value) in selected.items()
            if values[attr_id - 1] > threshold
        ]
        present.sort(key=lambda p: p[0], reverse=True)
        class_traits[idx + 1] = [phrase for _, phrase in present[:cap]]
    return class_traits


def build_trait_vocab(class_traits: dict[int, list[str]]) -> list[str]:
    """Sorted unique set of all trait phrases used across classes (the enum)."""
    return sorted({t for traits in class_traits.values() for t in traits})
