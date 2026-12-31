from meeting_intel.extraction.chunked import split_dialogue


def test_parts_keep_every_line_in_order() -> None:
    dialogue = "\n".join(f"Speaker 0: line {i}" for i in range(50))

    parts = split_dialogue(dialogue, size=200)

    assert len(parts) > 1
    assert "\n".join(parts) == dialogue
    assert all(len(part) <= 220 for part in parts)


def test_a_short_meeting_stays_whole() -> None:
    assert split_dialogue("Speaker 0: hello") == ["Speaker 0: hello"]
