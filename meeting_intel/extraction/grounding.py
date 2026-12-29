"""Check that the quoted evidence really is in the transcript.

This catches invented quotes without another model call. It does not show that
the quote supports the claim; that is the judge's task.
"""

import re

from rapidfuzz import fuzz

from meeting_intel.evaluation.wer import normalize

SPEAKER_LABEL = re.compile(r"^Speaker \S+: ", flags=re.MULTILINE)
MIN_SCORE = 90.0
MIN_WORDS = 3


def is_grounded(evidence: str, dialogue: str) -> bool:
    quote = normalize(evidence)
    if len(quote.split()) < MIN_WORDS:
        return False
    transcript = normalize(SPEAKER_LABEL.sub("", dialogue))
    if len(quote) > len(transcript):
        return False
    # Padding with spaces stops a match that starts or ends inside a word.
    return fuzz.partial_ratio(f" {quote} ", f" {transcript} ") >= MIN_SCORE
