"""Compare streaming settings with offline transcription on the test meetings."""

import json
import wave
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from meeting_intel.ami import load_reference
from meeting_intel.evaluation.benchmark import DEFAULT_MEETINGS
from meeting_intel.evaluation.wer import NORMALIZERS, ErrorCounts, count_errors
from meeting_intel.streaming.chunker import chunk_bounds
from meeting_intel.streaming.engine import run_stream
from meeting_intel.stt.parakeet_backend import SAMPLE_RATE, ParakeetChunkTranscriber

CHUNK_SECONDS = (2.0, 5.0, 10.0, 20.0)


def read_wav(path: Path) -> NDArray[np.float32]:
    with wave.open(str(path)) as audio:
        if (audio.getframerate(), audio.getnchannels()) != (SAMPLE_RATE, 1):
            raise ValueError(f"{path} must be mono {SAMPLE_RATE} Hz")
        frames = audio.readframes(audio.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / np.float32(32768)


def main() -> None:
    transcribe = ParakeetChunkTranscriber()
    output = Path("results/streaming.json")
    # Finished settings are kept, so an interrupted or extended run continues.
    rows: list[dict[str, Any]] = (
        json.loads(output.read_text(encoding="utf-8")) if output.exists() else []
    )
    done = {(row["chunk_seconds"], row["cut"]) for row in rows}
    for seconds in CHUNK_SECONDS:
        for at_pauses in (False, True):
            if (seconds, "pause" if at_pauses else "fixed") in done:
                continue
            totals = {name: ErrorCounts() for name in NORMALIZERS}
            latencies: list[float] = []
            first_words: list[float] = []
            words = 0
            processing = audio_seconds = 0.0
            for meeting in DEFAULT_MEETINGS:
                samples = read_wav(Path("data/audio") / f"{meeting}.Mix-Headset.wav")
                bounds = chunk_bounds(samples, SAMPLE_RATE, seconds, at_pauses)
                result = run_stream(samples, SAMPLE_RATE, bounds, transcribe)
                reference = " ".join(
                    w.text for w in load_reference(meeting, Path("data"))
                )
                hypothesis = " ".join(w.text for w in result.words)
                for name in NORMALIZERS:
                    totals[name] += count_errors(reference, hypothesis, name)
                latencies += result.latencies
                if result.first_word_at is not None:
                    first_words.append(result.first_word_at)
                words += len(result.words)
                processing += result.processing_seconds
                audio_seconds += len(samples) / SAMPLE_RATE
            row = {
                "chunk_seconds": seconds,
                "cut": "pause" if at_pauses else "fixed",
                "wer": {name: round(c.wer, 4) for name, c in totals.items()},
                "latency_p50": round(float(np.percentile(latencies, 50)), 2),
                "latency_p95": round(float(np.percentile(latencies, 95)), 2),
                "first_word_seconds": [round(t, 2) for t in first_words],
                "words_per_processing_second": round(words / processing, 1),
                "real_time_factor": round(processing / audio_seconds, 3),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
            output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
