"""NVIDIA Parakeet TDT inference through ONNX Runtime."""

import time
import wave
from pathlib import Path

import onnx_asr

from meeting_intel.schemas import Transcript, Word


def words_from_tokens(
    tokens: list[str], timestamps: list[float], offset: float, segment_end: float
) -> list[Word]:
    """Join subword tokens into words; a leading space marks the start of a word."""
    words: list[Word] = []
    for token, timestamp in zip(tokens, timestamps, strict=True):
        start = offset + timestamp
        if not words or token.startswith((" ", "▁")):
            if words:
                words[-1].end = start
            words.append(Word(text=token.lstrip(" ▁"), start=start, end=segment_end))
        else:
            words[-1].text += token
    return [word for word in words if word.text]


class ParakeetTranscriber:
    def __init__(self, model: str = "nemo-parakeet-tdt-0.6b-v2") -> None:
        self.name = "parakeet-tdt-0.6b-v2"
        vad = onnx_asr.load_vad("silero")
        self._model = (
            onnx_asr.load_model(model, quantization="int8")
            .with_vad(vad)
            .with_timestamps()
        )

    def transcribe(self, audio_path: Path, meeting_id: str) -> Transcript:
        with wave.open(str(audio_path)) as audio:
            audio_seconds = audio.getnframes() / audio.getframerate()
        started = time.perf_counter()
        words: list[Word] = []
        for segment in self._model.recognize(str(audio_path)):
            if segment.tokens and segment.timestamps:
                words += words_from_tokens(
                    segment.tokens, segment.timestamps, segment.start, segment.end
                )
        return Transcript(
            meeting_id=meeting_id,
            model=self.name,
            words=words,
            audio_seconds=audio_seconds,
            processing_seconds=time.perf_counter() - started,
        )
