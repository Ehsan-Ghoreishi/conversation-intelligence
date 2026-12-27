"""Combine a transcript with speaker turns: who said which word."""

from meeting_intel.schemas import Turn, Word


def overlap_seconds(word: Word, turn: Turn) -> float:
    return max(0.0, min(word.end, turn.end) - max(word.start, turn.start))


def gap_seconds(word: Word, turn: Turn) -> float:
    return max(0.0, turn.start - word.end, word.start - turn.end)


def assign_speakers(words: list[Word], turns: list[Turn]) -> list[Word]:
    """Give each word the speaker whose turn covers most of it.

    A word outside every turn goes to the nearest one. When two speakers overlap,
    a single-channel transcript has one word there, so only one of them gets it.
    """
    if not turns:
        return words
    labelled = []
    for word in words:
        best = max(
            turns, key=lambda t: (overlap_seconds(word, t), -gap_seconds(word, t))
        )
        labelled.append(word.model_copy(update={"speaker": best.speaker}))
    return labelled


def as_dialogue(words: list[Word]) -> str:
    """Format labelled words as one line per uninterrupted speaker."""
    lines: list[tuple[str, list[str]]] = []
    for word in words:
        speaker = word.speaker or "?"
        if not lines or lines[-1][0] != speaker:
            lines.append((speaker, []))
        lines[-1][1].append(word.text)
    return "\n".join(f"Speaker {speaker}: {' '.join(text)}" for speaker, text in lines)
