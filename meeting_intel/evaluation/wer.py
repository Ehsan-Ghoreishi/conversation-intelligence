"""Word error rate under two text normalisations.

`basic` only removes formatting differences. `standard` additionally applies the
normaliser published with Whisper, which drops fillers ("uh", "um"), unifies
number formats and expands contractions. Reporting both shows how much of a
model's error is transcription style rather than misrecognition.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

import jiwer
from whisper_normalizer.english import EnglishTextNormalizer


def normalize(text: str) -> str:
    """Basic normalisation. AMI writes spelled-out letters as `L_C_D_`."""
    text = text.lower().replace("_", "").replace("’", "'")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return " ".join(text.split())


_english = EnglishTextNormalizer()


def normalize_standard(text: str) -> str:
    # Join spelled letters first, or the normaliser splits them apart.
    return str(_english(text.replace("_", "")))


NORMALIZERS: dict[str, Callable[[str], str]] = {
    "basic": normalize,
    "standard": normalize_standard,
}


@dataclass(frozen=True)
class ErrorCounts:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    reference_words: int = 0

    def __add__(self, other: "ErrorCounts") -> "ErrorCounts":
        return ErrorCounts(
            self.substitutions + other.substitutions,
            self.deletions + other.deletions,
            self.insertions + other.insertions,
            self.reference_words + other.reference_words,
        )

    @property
    def wer(self) -> float:
        errors = self.substitutions + self.deletions + self.insertions
        return errors / self.reference_words


def count_errors(
    reference: str, hypothesis: str, normalizer: str = "basic"
) -> ErrorCounts:
    apply = NORMALIZERS[normalizer]
    reference = apply(reference)
    if not reference:
        raise ValueError("Reference is empty after normalisation")
    result = jiwer.process_words(reference, apply(hypothesis))
    return ErrorCounts(
        substitutions=result.substitutions,
        deletions=result.deletions,
        insertions=result.insertions,
        reference_words=result.hits + result.substitutions + result.deletions,
    )


def word_error_rate(
    reference: str, hypothesis: str, normalizer: str = "basic"
) -> float:
    return count_errors(reference, hypothesis, normalizer).wer
