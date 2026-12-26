"""The models that can be selected by name."""

from meeting_intel.stt.base import Transcriber
from meeting_intel.stt.faster_whisper_backend import FasterWhisperTranscriber
from meeting_intel.stt.parakeet_backend import ParakeetTranscriber

WHISPER_MODELS = ("tiny.en", "base.en", "small.en", "distil-large-v3", "large-v3-turbo")
PARAKEET = "parakeet-v2"
MODELS = (*WHISPER_MODELS, PARAKEET)


def build_transcriber(model: str) -> Transcriber:
    if model == PARAKEET:
        return ParakeetTranscriber()
    if model in WHISPER_MODELS:
        return FasterWhisperTranscriber(model)
    raise ValueError(f"Unknown model {model!r}; choose one of {', '.join(MODELS)}")
