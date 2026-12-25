import pytest

from meeting_intel.evaluation.wer import normalize, word_error_rate


def test_normalize_ignores_case_punctuation_and_spelled_letters() -> None:
    assert normalize("Okay, the L_C_D_  screen.") == "okay the lcd screen"


def test_identical_text_after_normalisation_has_no_errors() -> None:
    assert word_error_rate("right uh we start", "Right, uh, we start.") == 0.0


def test_one_substitution_in_four_words() -> None:
    assert word_error_rate("we ship on friday", "we ship on monday") == 0.25


def test_empty_reference_is_rejected() -> None:
    with pytest.raises(ValueError):
        word_error_rate("...", "hello")
