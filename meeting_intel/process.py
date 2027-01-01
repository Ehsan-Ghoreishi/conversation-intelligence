"""The whole pipeline for one recording: transcript, speakers, record."""

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from faster_whisper.audio import decode_audio
from openai import OpenAI

from meeting_intel.diarization.align import as_dialogue, assign_speakers
from meeting_intel.diarization.sherpa_backend import SherpaDiarizer
from meeting_intel.extraction.extractor import Extraction, extract
from meeting_intel.schemas import Turn, Word
from meeting_intel.stt.base import Transcriber

SAMPLE_RATE = 16000


def to_wav(source: Path, destination: Path) -> Path:
    """Convert any audio file to the mono 16 kHz WAV the models expect."""
    samples = decode_audio(str(source), sampling_rate=SAMPLE_RATE)
    with wave.open(str(destination), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(SAMPLE_RATE)
        audio.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())
    return destination


@dataclass(frozen=True)
class MeetingResult:
    dialogue: str
    extraction: Extraction
    words: list[Word]
    turns: list[Turn]
    duration: float


def process(
    wav_path: Path,
    transcriber: Transcriber,
    diarizer: SherpaDiarizer,
    client: OpenAI,
) -> MeetingResult:
    transcript = transcriber.transcribe(wav_path, wav_path.stem)
    turns = diarizer.diarize(wav_path, wav_path.stem).turns
    dialogue = as_dialogue(assign_speakers(transcript.words, turns))
    if not dialogue:
        raise ValueError("No speech was found in the recording")
    return MeetingResult(
        dialogue,
        extract(dialogue, client),
        transcript.words,
        turns,
        transcript.audio_seconds,
    )
