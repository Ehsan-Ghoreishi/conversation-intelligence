"""Latency of the two online steps: extraction (LLM) and speech (TTS).

Times include the network path of the machine that runs this.
"""

import json
import statistics
import time
from pathlib import Path

from openai import OpenAI

from meeting_intel.evaluation.benchmark import DEFAULT_MEETINGS
from meeting_intel.extraction.extractor import DEFAULT_MODEL, INSTRUCTIONS
from meeting_intel.extraction.schemas import MeetingRecord
from meeting_intel.speech import tts

RUNS = 3


def time_extraction(dialogue: str, client: OpenAI) -> tuple[float, float]:
    """Return (time to first token, total) in seconds."""
    started = time.perf_counter()
    first = None
    with client.responses.stream(
        model=DEFAULT_MODEL,
        instructions=INSTRUCTIONS,
        input=dialogue,
        text_format=MeetingRecord,
    ) as stream:
        for event in stream:
            if first is None and event.type == "response.output_text.delta":
                first = time.perf_counter() - started
    if first is None:
        raise RuntimeError("The model returned no text")
    return first, time.perf_counter() - started


def main() -> None:
    client = OpenAI()
    llm: list[tuple[float, float]] = []
    speech: list[tuple[float, float]] = []
    for meeting in DEFAULT_MEETINGS:
        name = f"{meeting}.large-v3-turbo"
        dialogue = Path("outputs") / f"{name}.dialogue.txt"
        saved = Path("results/extraction/gpt-5.5") / f"{name}.json"
        record = MeetingRecord.model_validate(
            json.loads(saved.read_text(encoding="utf-8"))["record"]
        )
        for run in range(RUNS):
            llm.append(time_extraction(dialogue.read_text(encoding="utf-8"), client))
            audio = Path("outputs/speech") / f"{meeting}.{run}.mp3"
            result = tts.synthesize(tts.spoken_script(record), audio, client)
            speech.append((result.first_audio_seconds, result.total_seconds))

    def median(values: list[tuple[float, float]], index: int) -> float:
        return round(statistics.median(v[index] for v in values), 2)

    report = {
        "calls_each": len(llm),
        "extraction_model": DEFAULT_MODEL,
        "time_to_first_token_p50": median(llm, 0),
        "extraction_total_p50": median(llm, 1),
        "tts_model": tts.DEFAULT_MODEL,
        "time_to_first_audio_p50": median(speech, 0),
        "tts_total_p50": median(speech, 1),
    }
    print(json.dumps(report, indent=2))
    output = Path("results/latency.json")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
