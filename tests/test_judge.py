from unittest.mock import MagicMock

import pytest

from meeting_intel.judge.agreement import cohen_kappa, compare
from meeting_intel.judge.judge import CoverageVerdict, judge_coverage


def test_kappa_removes_chance_agreement() -> None:
    assert cohen_kappa([True, True, False, False], [True, False, False, False]) == 0.5


def test_kappa_is_undefined_when_both_always_say_yes() -> None:
    assert cohen_kappa([True, True], [True, True]) is None


def test_kappa_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        cohen_kappa([True], [])


def test_skipped_questions_are_left_out() -> None:
    questions = [{"id": "q1", "split": "dev"}, {"id": "q2", "split": "dev"}]
    judge = {"q1": {"covered": True}, "q2": {"covered": False}}

    report = compare(
        questions, judge, {"q1": {"covered": True}, "q2": {"covered": None}}
    )

    assert report["dev"]["covered"]["n"] == 1


def test_judge_is_told_when_nothing_was_extracted() -> None:
    client = MagicMock()
    client.responses.parse.return_value.output_parsed = CoverageVerdict(
        reason="r", covered=False
    )

    judge_coverage("Ship on Friday.", "decision", [], client, "test-model")

    assert "(nothing was extracted)" in client.responses.parse.call_args.kwargs["input"]
