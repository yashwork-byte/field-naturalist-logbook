from field_logbook.eval_metrics import species_correct, trait_prf
from field_logbook.formatting import parse_tool_call, tool_call_text


def test_parse_roundtrip():
    c = parse_tool_call(tool_call_text("Northern Cardinal", "Cardinalis cardinalis", ["red overall"]))
    assert c["name"] == "log_observation"
    assert c["arguments"]["species_common"] == "Northern Cardinal"
    assert c["arguments"]["traits"] == ["red overall"]


def test_parse_invalid():
    assert parse_tool_call("no tool call here") is None
    assert parse_tool_call("<|tool_call_start|>not json<|tool_call_end|>") is None


def test_species_correct_common_or_scientific():
    assert species_correct("Black-footed Albatross", "", "Black footed Albatross", "Phoebastria nigripes")
    assert species_correct("", "Phoebastria nigripes", "Black footed Albatross", "Phoebastria nigripes")
    assert not species_correct("Laysan Albatross", "", "Black footed Albatross", "Phoebastria nigripes")


def test_trait_prf():
    assert trait_prf(["a", "b"], ["a", "b"]) == (1.0, 1.0, 1.0)
    p, r, f = trait_prf(["a", "x"], ["a", "b"])
    assert p == 0.5 and r == 0.5 and abs(f - 0.5) < 1e-9
    assert trait_prf([], ["a"]) == (0.0, 0.0, 0.0)
