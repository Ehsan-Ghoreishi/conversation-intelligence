"""Read the meeting record aloud."""

import os
import time
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI

from meeting_intel.extraction.schemas import MeetingRecord

DEFAULT_MODEL = os.environ.get("TTS_MODEL", "gpt-4o-mini-tts")
MAX_CHARACTERS = 4096  # limit of one speech request


def spoken_script(record: MeetingRecord) -> str:
    """Turn the record into sentences that make sense when heard, not read."""
    lines = ["Meeting summary.", record.summary]
    if record.decisions:
        lines.append(f"Decisions: {len(record.decisions)}.")
        lines += [decision.decision for decision in record.decisions]
    if record.action_items:
        lines.append(f"Action items: {len(record.action_items)}.")
        for item in record.action_items:
            line = item.task
            if item.owner:
                line += f" Owner: {item.owner}."
            if item.deadline:
                line += f" Due: {item.deadline}."
            lines.append(line)

    script = ""
    for line in lines:
        if len(script) + len(line) + 1 > MAX_CHARACTERS:
            break  # whole sentences only
        script += line + "\n"
    return script.strip()


@dataclass(frozen=True)
class Speech:
    path: Path
    first_audio_seconds: float
    total_seconds: float


def synthesize(
    text: str,
    output: Path,
    client: OpenAI,
    model: str = DEFAULT_MODEL,
    voice: str = "alloy",
) -> Speech:
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    first = None
    with (
        client.audio.speech.with_streaming_response.create(
            model=model, voice=voice, input=text, response_format="mp3"
        ) as response,
        output.open("wb") as file,
    ):
        for chunk in response.iter_bytes(chunk_size=4096):
            if first is None:
                first = time.perf_counter() - started
            file.write(chunk)
    if first is None:
        raise RuntimeError("The speech service returned no audio")
    return Speech(output, first, time.perf_counter() - started)
