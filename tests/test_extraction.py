from typing import Any
from unittest.mock import MagicMock

import pytest

from meeting_intel.extraction.extractor import extract
from meeting_intel.extraction.grounding import is_grounded
from meeting_intel.extraction.schemas import ActionItem, Decision, MeetingRecord

DIALOGUE = "Speaker 0: okay the selling price will be\nSpeaker 1: twenty five euros"


def client_returning(parsed: MeetingRecord | None) -> Any:
    client = MagicMock()
    response = client.responses.parse.return_value
    response.output_parsed = parsed
    response.model = "test-model"
    response.usage.input_tokens = 10
    response.usage.output_tokens = 5
    return client


def test_transcript_is_sent_as_input_not_as_instructions() -> None:
    client = client_returning(MeetingRecord(summary="s", decisions=[], action_items=[]))

    result = extract(DIALOGUE, client, "test-model")

    call = client.responses.parse.call_args.kwargs
    assert call["input"] == DIALOGUE
    assert DIALOGUE not in call["instructions"]
    assert result.input_tokens == 10


def test_missing_structured_output_is_an_error() -> None:
    with pytest.raises(RuntimeError):
        extract(DIALOGUE, client_returning(None), "test-model")


def test_quote_may_cross_a_speaker_change() -> None:
    assert is_grounded("selling price will be twenty five euros", DIALOGUE)


@pytest.mark.parametrize("quote", ["we will launch in march", "price", ""])
def test_invented_or_trivial_quotes_are_rejected(quote: str) -> None:
    assert not is_grounded(quote, DIALOGUE)


def test_placeholder_words_become_null() -> None:
    item = ActionItem(task="t", owner="null", deadline=" None ", evidence="e")
    decision = Decision(decision="d", decided_by="group", evidence="e")

    assert (item.owner, item.deadline, decision.decided_by) == (None, None, None)
