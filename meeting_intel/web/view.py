"""Shape one analysed meeting for the web page."""

from typing import Any

from rapidfuzz import fuzz

from meeting_intel.diarization.align import assign_speakers
from meeting_intel.evaluation.wer import normalize
from meeting_intel.extraction.grounding import MIN_SCORE, MIN_WORDS
from meeting_intel.extraction.schemas import MeetingRecord
from meeting_intel.schemas import Turn, Word

PAUSE_SECONDS = 1.5


def locate(evidence: str, words: list[Word]) -> tuple[float, float] | None:
    """Find when the quoted words were said, or None if they cannot be found."""
    quote = normalize(evidence)
    if len(quote.split()) < MIN_WORDS:
        return None
    text = " "
    spans: list[tuple[int, int, Word]] = []
    for word in words:
        piece = normalize(word.text)
        if piece:
            spans.append((len(text), len(text) + len(piece), word))
            text += piece + " "
    padded = f" {quote} "
    if len(padded) > len(text):
        return None
    match = fuzz.partial_ratio_alignment(padded, text, score_cutoff=MIN_SCORE)
    if match is None:
        return None
    hit = [
        word
        for start, end, word in spans
        if end > match.dest_start + 1 and start < match.dest_end - 1
    ]
    return (hit[0].start, hit[-1].end) if hit else None


def utterances(words: list[Word]) -> list[dict[str, Any]]:
    """Group consecutive words of one speaker, breaking at long pauses."""
    groups: list[list[Word]] = []
    for word in words:
        last = groups[-1][-1] if groups else None
        if (
            last is None
            or last.speaker != word.speaker
            or word.start - last.end > PAUSE_SECONDS
        ):
            groups.append([])
        groups[-1].append(word)
    return [
        {
            "speaker": group[0].speaker,
            "start": round(group[0].start, 2),
            "end": round(group[-1].end, 2),
            "text": " ".join(word.text for word in group),
        }
        for group in groups
    ]


def meeting_view(
    words: list[Word], turns: list[Turn], record: MeetingRecord, duration: float
) -> dict[str, Any]:
    labelled = assign_speakers(words, turns)

    def timed(item: dict[str, Any]) -> dict[str, Any]:
        found = locate(item["evidence"], labelled)
        item["start"], item["end"] = found if found else (None, None)
        return item

    return {
        "duration": round(duration, 2),
        "speakers": sorted({turn.speaker for turn in turns}),
        "turns": [
            {"speaker": t.speaker, "start": round(t.start, 2), "end": round(t.end, 2)}
            for t in turns
        ],
        "utterances": utterances(labelled),
        "summary": record.summary,
        "decisions": [timed(d.model_dump()) for d in record.decisions],
        "actions": [timed(a.model_dump()) for a in record.action_items],
    }
