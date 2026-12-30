"""The written criteria, shared by the LLM judge and the human rater.

Change the version whenever the wording changes, so that verdicts produced under
different rules are never compared by accident.
"""

VERSION = "v2"

SUPPORTED = """supported: the transcript says what the item claims. Recognition errors
and paraphrasing are fine. Invented content, names, numbers, owners or deadlines
make it false. Judge only whether this content was said. Whether it was
settled or assigned belongs to correct_type, not here."""

CORRECT_TYPE = """correct_type:
- For a decision: the meeting settled a choice. A suggestion, an opinion, a
  question or small talk is not a decision.
- For an action item: someone is expected to do real work after this meeting.
  Something done during the meeting, or a remark about the meeting room, is not. A request that is raised and then dropped, with nobody taking it on, is
  not."""

COVERED = """covered: at least one extracted item states the same decision or task as the
reference item. Different wording is fine. A vaguer item that loses the main
point does not count; leaving out a secondary detail is fine."""
