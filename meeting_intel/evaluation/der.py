"""Diarization error rate and speaker attribution of words."""

from dataclasses import dataclass

import jiwer
from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate
from scipy.optimize import linear_sum_assignment

from meeting_intel.evaluation.wer import normalize
from meeting_intel.schemas import Turn, Word


def reference_turns(words: list[Word], max_pause: float = 0.5) -> list[Turn]:
    """Build speaker turns from annotated words, bridging pauses up to `max_pause`."""
    turns: list[Turn] = []
    last: dict[str, Turn] = {}
    for word in sorted(words, key=lambda w: w.start):
        speaker = word.speaker or "?"
        current = last.get(speaker)
        if current and word.start - current.end <= max_pause:
            current.end = max(current.end, word.end)
        else:
            last[speaker] = Turn(start=word.start, end=word.end, speaker=speaker)
            turns.append(last[speaker])
    return turns


def _annotation(turns: list[Turn]) -> Annotation:
    annotation = Annotation()
    for index, turn in enumerate(turns):
        if turn.end > turn.start:
            annotation[Segment(turn.start, turn.end), index] = turn.speaker
    return annotation


@dataclass(frozen=True)
class DerCounts:
    """Durations in seconds; `total` is the reference speaker time."""

    missed: float = 0.0
    false_alarm: float = 0.0
    confusion: float = 0.0
    total: float = 0.0

    def __add__(self, other: "DerCounts") -> "DerCounts":
        return DerCounts(
            self.missed + other.missed,
            self.false_alarm + other.false_alarm,
            self.confusion + other.confusion,
            self.total + other.total,
        )

    @property
    def der(self) -> float:
        return (self.missed + self.false_alarm + self.confusion) / self.total


def count_der(
    reference: list[Turn],
    hypothesis: list[Turn],
    audio_seconds: float,
    collar: float = 0.0,
    skip_overlap: bool = False,
) -> DerCounts:
    """Score overlapped speech too, unless `skip_overlap` is set.

    `collar` seconds around every reference boundary are ignored in total, so
    the common "0.25 s collar" (on each side) is `collar=0.5`.
    """
    metric = DiarizationErrorRate(collar=collar, skip_overlap=skip_overlap)
    parts = metric(
        _annotation(reference),
        _annotation(hypothesis),
        uem=Timeline([Segment(0, audio_seconds)]),
        detailed=True,
    )
    return DerCounts(
        missed=parts["missed detection"],
        false_alarm=parts["false alarm"],
        confusion=parts["confusion"],
        total=parts["total"],
    )


def speaker_attribution(
    reference: list[Word], hypothesis: list[Word]
) -> tuple[int, int]:
    """Return (correctly attributed, correctly recognised) word counts.

    Only words the transcript got right are considered, which separates
    diarization mistakes from recognition mistakes. Predicted labels are mapped
    one-to-one onto reference speakers so that the number of matches is highest.
    """

    def tokens(words: list[Word]) -> tuple[list[str], list[str]]:
        pairs = [
            (t, w.speaker or "?") for w in words for t in normalize(w.text).split()
        ]
        return [t for t, _ in pairs], [s for _, s in pairs]

    ref_tokens, ref_speakers = tokens(reference)
    hyp_tokens, hyp_speakers = tokens(hypothesis)
    result = jiwer.process_words(" ".join(ref_tokens), " ".join(hyp_tokens))

    refs, hyps = sorted(set(ref_speakers)), sorted(set(hyp_speakers))
    matrix = [[0] * len(hyps) for _ in refs]
    for chunk in result.alignments[0]:
        if chunk.type == "equal":
            for offset in range(chunk.ref_end_idx - chunk.ref_start_idx):
                row = refs.index(ref_speakers[chunk.ref_start_idx + offset])
                column = hyps.index(hyp_speakers[chunk.hyp_start_idx + offset])
                matrix[row][column] += 1
    rows, columns = linear_sum_assignment(matrix, maximize=True)
    return sum(matrix[r][c] for r, c in zip(rows, columns, strict=True)), result.hits
