import json

from field_logbook.formatting import TOOL_NAME, build_system_prompt, conversation, tool_call_text


def test_build_system_prompt_lists_species():
    p = build_system_prompt("BASE", ["Acadian Flycatcher", "American Crow"])
    assert "BASE" in p
    assert "- Acadian Flycatcher" in p and "- American Crow" in p
    assert "2 species" in p


def test_tool_call_text_is_parseable_lfm2_format():
    s = tool_call_text("Northern Cardinal", "Cardinalis cardinalis", ["red overall", "cone bill"])
    assert s.startswith("<|tool_call_start|>") and s.endswith("<|tool_call_end|>")
    inner = s[len("<|tool_call_start|>") : -len("<|tool_call_end|>")]
    calls = json.loads(inner)
    assert calls[0]["name"] == TOOL_NAME
    assert calls[0]["arguments"]["species_scientific"] == "Cardinalis cardinalis"
    assert calls[0]["arguments"]["traits"] == ["red overall", "cone bill"]


def test_conversation_structure():
    msgs = conversation("SYS", "INSTR", "<img>", "Common", "Sci", ["t1"])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    types = [c["type"] for c in msgs[1]["content"]]
    assert "image" in types and "text" in types
    assert msgs[2]["content"][0]["text"].startswith("<|tool_call_start|>")
