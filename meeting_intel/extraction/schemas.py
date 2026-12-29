"""The structured record of a meeting.

Field descriptions are sent to the model as part of the JSON schema, so they are
instructions as much as documentation.
"""

from pydantic import BaseModel, Field


class Decision(BaseModel):
    decision: str = Field(
        description="What was decided, as one self-contained sentence."
    )
    decided_by: str | None = Field(
        description="Speaker label or role of whoever settled it; null if it was a group decision."
    )
    evidence: str = Field(
        description="Exact words copied from the transcript that show this."
    )


class ActionItem(BaseModel):
    task: str = Field(
        description="What has to be done, as one self-contained sentence."
    )
    owner: str | None = Field(
        description="Who has to do it: a name, role or speaker label. Null if nobody was assigned."
    )
    deadline: str | None = Field(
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
