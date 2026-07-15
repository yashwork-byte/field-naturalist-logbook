from pathlib import Path

from field_logbook import data_preparation as D
from field_logbook import traits as T

FIX = Path(__file__).parent / "fixtures" / "cub"
META = Path(__file__).parent / "fixtures" / "species_metadata.csv"
CONT = FIX / "attributes" / "class_attribute_labels_continuous.txt"


def test_class_traits_threshold_sort_cap():
    ct = T.build_class_traits(FIX / "attributes.txt", CONT)
    # kept when >50%, ranked by percentage
    assert ct[1] == ["small", "blue overall"]          # 90, 80
    assert ct[2] == ["black overall", "dagger bill"]   # 85, 70


def test_trait_vocab_sorted_unique():
    ct = T.build_class_traits(FIX / "attributes.txt", CONT)
    assert T.build_trait_vocab(ct) == sorted(
        {"small", "blue overall", "black overall", "dagger bill"}
    )


def test_phrase_trait_cleans_parentheticals():
    assert T.phrase_trait("size", "small_(5_-_9_in)") == "small"
    assert T.phrase_trait("bill_shape", "dagger") == "dagger bill"


def test_build_examples_joins_species_and_split():
    examples = D.build_examples(FIX, META)
    by_image = {e["image"]: e for e in examples}
    assert len(examples) == 3

    e1 = by_image["001.Blue_Bird/img1.jpg"]
    assert e1["split"] == "train"
    assert e1["species_common"] == "Blue Bird"
    assert e1["species_scientific"] == "Sialia blue"
    assert e1["traits"] == ["small", "blue overall"]

    assert by_image["001.Blue_Bird/img2.jpg"]["split"] == "test"
    assert by_image["002.Black_Bird/img3.jpg"]["species_common"] == "Black Bird"
