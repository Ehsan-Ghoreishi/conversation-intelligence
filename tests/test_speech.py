from pathlib import Path
from unittest.mock import MagicMock

from meeting_intel.extraction.schemas import ActionItem, MeetingRecord
from meeting_intel.speech.tts import MAX_CHARACTERS, spoken_script, synthesize


def test_script_names_owner_and_deadline_only_when_known() -> None:
    record = MeetingRecord(
        summary="We planned the release.",
        decisions=[],
        action_items=[
            ActionItem(task="Send the plan.", owner="Ana", deadline=None, evidence="e")
        ],
    )

    script = spoken_script(record)

    assert "Send the plan. Owner: Ana." in script
    assert "Due" not in script and "Decisions" not in script


def test_long_scripts_stay_within_the_request_limit() -> None:
    record = MeetingRecord(summary="word " * 2000, decisions=[], action_items=[])

    assert len(spoken_script(record)) <= MAX_CHARACTERS


def test_audio_is_written_as_it_arrives(tmp_path: Path) -> None:
    client = MagicMock()
    create = client.audio.speech.with_streaming_response.create
    create.return_value.__enter__.return_value.iter_bytes.return_value = [b"ab", b"cd"]

    speech = synthesize("hi", tmp_path / "a.mp3", client)

    assert speech.path.read_bytes() == b"abcd"
    assert 0 <= speech.first_audio_seconds <= speech.total_seconds
