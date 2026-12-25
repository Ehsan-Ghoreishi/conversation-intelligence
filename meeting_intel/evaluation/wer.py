"""Word error rate with explicit text normalisation."""

import re

import jiwer


def normalize(text: str) -> str:
    """Remove differences that are about formatting, not recognition.

    AMI writes spelled-out letters as `L_C_D_`, while models write `LCD`.
    Number formats ("ten" vs "10") are deliberately not unified yet.
    """
    text = text.lower().replace("_", "")
    text = text.replace("’", "'")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return " ".join(text.split())


def word_error_rate(reference: str, hypothesis: str) -> float:
    reference = normalize(reference)
    if not reference:
        raise ValueError("Reference is empty after normalisation")
    return float(jiwer.wer(reference, normalize(hypothesis)))
