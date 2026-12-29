"""The structured record of a meeting.

Field descriptions are sent to the model as part of the JSON schema, so they are
instructions as much as documentation.
"""

from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field

# Models sometimes write a word where the schema expects null.
PLACEHOLDERS = {"", "null", "none", "n/a", "unknown"}


def _empty_to_none(value: str | None) -> str | None:
    return None if value is None or value.strip().lower() in PLACEHOLDERS else value


def _collective_to_none(value: str | None) -> str | None:
    """A decision by "the group" has no individual decider."""
    value = _empty_to_none(value)
    return (
        None
        if value and value.strip().lower() in {"group", "the group", "all"}
        else value
    )


OptionalText = Annotated[str | None, AfterValidator(_empty_to_none)]
Decider = Annotated[str | None, AfterValidator(_collective_to_none)]


class Decision(BaseModel):
    decision: str = Field(
        description="What was decided, as one self-contained sentence."
    )
    decided_by: Decider = Field(
        description="Speaker label or role of whoever settled it; null if it was a group decision."
    )
    evidence: str = Field(
        description="Exact words copied from the transcript that show this."
    )


class ActionItem(BaseModel):
    task: str = Field(
        description="What has to be done, as one self-contained sentence."
    )
    owner: OptionalText = Field(
        description="Who has to do it: a name, role or speaker label. Null if nobody was assigned."
    )
    deadline: OptionalText = Field(
        description="When it is due, in the words used in the meeting. Null if none was stated."
    )
    evidence: str = Field(
        description="Exact words copied from the transcript that show this."
    )


class MeetingRecord(BaseModel):
    summary: str = Field(
        description="Three to five sentences on what the meeting covered."
    )
    decisions: list[Decision]
    action_items: list[ActionItem]
