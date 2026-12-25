"""Local Whisper inference through CTranslate2."""

import time
from pathlib import Path

from faster_whisper import WhisperModel

from meeting_intel.schemas import Transcript, Word


class FasterWhisperTranscriber:
    def __init__(self, model_size: str = "base.en", device: str = "cpu") -> None:
        self.name = f"faster-whisper/{model_size}"
        compute_type = "int8" if device == "cpu" else "float16"
        self._model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe(self, audio_path: Path, meeting_id: str) -> Transcript:
        started = time.perf_counter()
        segments, info = self._model.transcribe(
            str(audio_path),
            language="en",
            word_timestamps=True,
            vad_filter=True,
        )
        # `segments` is lazy: decoding happens while it is consumed, so the
        # timer must stop after this loop.
        words = [
            Word(text=word.word.strip(), start=word.start, end=word.end)
            for segment in segments
            for word in segment.words or []
        ]
        return Transcript(
            meeting_id=meeting_id,
            model=self.name,
            words=words,
            audio_seconds=info.duration,
            processing_seconds=time.perf_counter() - started,
        )
