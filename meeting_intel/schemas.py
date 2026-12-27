"""Data models shared by every stage of the pipeline."""

from pydantic import BaseModel


class Word(BaseModel):
    text: str
    start: float
    end: float
    speaker: str | None = None


class Turn(BaseModel):
    """A stretch of time in which one speaker talks. Turns may overlap."""

    start: float
    end: float
    speaker: str


class Diarization(BaseModel):
    meeting_id: str
    model: str
    turns: list[Turn]
    audio_seconds: float
    processing_seconds: float


class Transcript(BaseModel):
    meeting_id: str
    model: str
    words: list[Word]
    audio_seconds: float
    processing_seconds: float

    @property
    def text(self) -> str:
        return " ".join(word.text for word in self.words)

    @property
    def real_time_factor(self) -> float:
        """Processing time divided by audio length; below 1 is faster than real time."""
        return self.processing_seconds / self.audio_seconds
