"""Build data/species_metadata.csv by resolving CUB-200 common names to
scientific name + order + family via the iNaturalist taxa API (decision D007.4).

Reproducible reference-table builder: reads the CUB classes.txt, queries iNat
once per species (search -> taxon detail for the named ancestry), and writes a
200-row CSV keyed by CUB class folder name. Unresolved names are written with
blank fields and reported at the end for manual correction.

    uv run python scripts/build_species_metadata.py
    uv run python scripts/build_species_metadata.py --classes-file data/CUB_200_2011/classes.txt
"""

import argparse
import csv
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from field_logbook.paths import cub_dir, species_metadata_path  # noqa: E402

API = "https://api.inaturalist.org/v1/taxa"

# CUB common names that iNat's fuzzy search resolves wrongly (typos, dropped
# possessives that fail entirely, plant collisions, or taxonomic splits). For
# these we resolve by an explicit accepted scientific name instead. The four
# split cases (Tree Sparrow, Winter Wren, Green Violetear, Sayornis) are
# judgment calls for the CUB-intended North American species — see decisions.md.
OVERRIDES = {
    "003.Sooty_Albatross": "Phoebetria fusca",
    "070.Green_Violetear": "Colibri thalassinus",
    "103.Sayornis": "Sayornis nigricans",
    "105.Whip_poor_Will": "Antrostomus vociferus",
    "130.Tree_Sparrow": "Spizelloides arborea",
    "141.Artic_Tern": "Sterna paradisaea",
    "146.Forsters_Tern": "Sterna forsteri",
    "171.Myrtle_Warbler": "Setophaga coronata",
    "182.Yellow_Warbler": "Setophaga petechia",
    "199.Winter_Wren": "Troglodytes hiemalis",
}


def _get(url: str, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "field-logbook/0.1"})
            with urllib.request.urlopen(req, timeout=20) as r:
                import json

                return json.loads(r.read())
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    return {}


def common_name(class_name: str) -> str:
    """'001.Black_footed_Albatross' -> 'Black footed Albatross'."""
    return class_name.split(".", 1)[1].replace("_", " ")


def _taxonomy(taxon: dict) -> dict[str, str]:
    detail = _get(f"{API}/{taxon['id']}").get("results") or [taxon]
    ancestors = {a["rank"]: a["name"] for a in detail[0].get("ancestors", [])}
    return {
        "scientific_name": taxon["name"],
        "order": ancestors.get("order", ""),
        "family": ancestors.get("family", ""),
    }


def resolve(name: str) -> dict[str, str]:
    """Resolve a bird common name via fuzzy search; blanks if unmatched."""
    q = urllib.parse.quote(name)
    results = _get(f"{API}?q={q}&rank=species&iconic_taxa=Aves&per_page=1").get("results") or []
    return _taxonomy(results[0]) if results else {"scientific_name": "", "order": "", "family": ""}


def resolve_by_scientific(sci: str) -> dict[str, str]:
    """Resolve by explicit accepted scientific name (exact match preferred)."""
    q = urllib.parse.quote(sci)
    results = _get(f"{API}?q={q}&rank=species&per_page=10").get("results") or []
    exact = [r for r in results if r["name"].lower() == sci.lower()]
    pick = (exact or results or [None])[0]
    return _taxonomy(pick) if pick else {"scientific_name": "", "order": "", "family": ""}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--classes-file", type=Path, default=cub_dir() / "classes.txt")
    p.add_argument("--out", type=Path, default=species_metadata_path())
    p.add_argument("--delay", type=float, default=0.5, help="seconds between species")
    args = p.parse_args()

    classes = [
        line.split(maxsplit=1)[1]
        for line in args.classes_file.read_text().splitlines()
        if line.strip()
    ]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    missing: list[str] = []
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["class_name", "common_name", "scientific_name", "order", "family"])
        w.writeheader()
        for i, class_name in enumerate(classes, 1):
            name = common_name(class_name)
            meta = resolve_by_scientific(OVERRIDES[class_name]) if class_name in OVERRIDES else resolve(name)
            if not (meta["scientific_name"] and meta["order"] and meta["family"]):
                missing.append(class_name)
            w.writerow({"class_name": class_name, "common_name": name, **meta})
            print(f"[{i:3d}/{len(classes)}] {name:32s} -> {meta['scientific_name'] or '??'} "
                  f"({meta['family'] or '??'})")
            time.sleep(args.delay)

    print(f"\nWrote {len(classes)} rows to {args.out}")
    if missing:
        print(f"UNRESOLVED ({len(missing)}) — fix manually: {missing}")
    else:
        print("All 200 species fully resolved.")


if __name__ == "__main__":
    main()
