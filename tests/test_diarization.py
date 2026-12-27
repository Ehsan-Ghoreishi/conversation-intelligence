import pytest

from meeting_intel.diarization.align import as_dialogue, assign_speakers
from meeting_intel.evaluation.der import count_der, reference_turns, speaker_attribution
from meeting_intel.schemas import Turn, Word


def word(text: str, start: float, end: float, speaker: str | None = None) -> Word:
    return Word(text=text, start=start, end=end, speaker=speaker)


def test_words_get_the_most_overlapping_or_nearest_speaker() -> None:
    turns = [Turn(start=0, end=2, speaker="0"), Turn(start=1.8, end=4, speaker="1")]
    words = [word("we", 0.2, 0.5), word("agree", 1.9, 2.6), word("bye", 4.5, 5.0)]

    labelled = assign_speakers(words, turns)

    assert [w.speaker for w in labelled] == ["0", "1", "1"]
    assert as_dialogue(labelled) == "Speaker 0: we\nSpeaker 1: agree bye"


def test_reference_turns_bridge_short_pauses_per_speaker() -> None:
    words = [word("a", 0, 1, "A"), word("b", 0.5, 0.8, "B"), word("c", 1.3, 2, "A")]

    turns = reference_turns(words)

    assert [(t.speaker, t.start, t.end) for t in turns] == [
        ("A", 0, 2),
        ("B", 0.5, 0.8),
    ]


def test_der_counts_confusion_independently_of_label_names() -> None:
    reference = [Turn(start=0, end=6, speaker="A"), Turn(start=6, end=10, speaker="B")]
    hypothesis = [Turn(start=0, end=8, speaker="x"), Turn(start=8, end=10, speaker="y")]

    counts = count_der(reference, hypothesis, audio_seconds=10)

    assert counts.confusion == pytest.approx(2)
    assert counts.der == pytest.approx(0.2)


def test_attribution_only_judges_recognised_words() -> None:
    reference = [
        word("ship", 0, 1, "A"),
        word("on", 1, 2, "B"),
        word("friday", 2, 3, "B"),
    ]
    hypothesis = [
        word("ship", 0, 1, "0"),
        word("on", 1, 2, "0"),
        word("monday", 2, 3, "1"),
    ]

    assert speaker_attribution(reference, hypothesis) == (1, 2)
