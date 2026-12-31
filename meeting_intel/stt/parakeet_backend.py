"""NVIDIA Parakeet TDT inference through ONNX Runtime."""

import time
import wave
from pathlib import Path
from typing import Final

import numpy as np
import onnx_asr
from numpy.typing import NDArray

from meeting_intel.schemas import Transcript, Word

SAMPLE_RATE: Final = 16000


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


class ParakeetChunkTranscriber:
    """Parakeet on one short chunk at a time, without voice activity detection."""

    def __init__(self, model: str = "nemo-parakeet-tdt-0.6b-v2") -> None:
        self._model = onnx_asr.load_model(model, quantization="int8").with_timestamps()

    def __call__(self, samples: NDArray[np.float32], offset: float) -> list[Word]:
        result = self._model.recognize(samples, sample_rate=SAMPLE_RATE)
        if not result.tokens or not result.timestamps:
            return []
        end = offset + len(samples) / SAMPLE_RATE
        return words_from_tokens(result.tokens, result.timestamps, offset, end)
