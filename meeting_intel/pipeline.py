"""Transcribe with an on-disk cache, so scoring can be repeated without inference."""

from collections.abc import Callable
from pathlib import Path

from meeting_intel.schemas import Transcript
from meeting_intel.stt.base import Transcriber


def cached_transcript(
    output: Path,
    make_transcriber: Callable[[], Transcriber],
    audio_path: Path,
    meeting_id: str,
) -> Transcript:
    if output.exists():
        return Transcript.model_validate_json(output.read_text(encoding="utf-8"))
    transcript = make_transcriber().transcribe(audio_path, meeting_id)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
    return transcript
