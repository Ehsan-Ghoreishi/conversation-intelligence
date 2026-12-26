from meeting_intel.evaluation.overlap import miss_counts
from meeting_intel.schemas import Word


def test_misses_are_split_by_overlap() -> None:
    reference = [
        Word(text="we", start=0.0, end=0.4, speaker="A"),
        Word(text="ship", start=1.0, end=1.5, speaker="A"),
        Word(text="okay", start=1.2, end=1.4, speaker="B"),
    ]

    assert miss_counts(reference, "we ship") == {False: (0, 1), True: (1, 2)}
