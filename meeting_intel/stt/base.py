"""Interface that every speech-to-text backend implements."""

from pathlib import Path
from typing import Protocol

from meeting_intel.schemas import Transcript


class Transcriber(Protocol):
    def transcribe(self, audio_path: Path, meeting_id: str) -> Transcript: ...
