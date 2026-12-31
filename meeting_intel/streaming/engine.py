"""Replay a recording as a live stream on a simulated clock.

Audio arrives in real time. A chunk can be processed once it has fully arrived
and the previous one is done. Processing time is measured, so the clock reflects
this machine; capture and network delays are not included.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from meeting_intel.schemas import Word

# (chunk samples, chunk start in seconds) -> words with absolute times
ChunkTranscriber = Callable[[NDArray[np.float32], float], list[Word]]


@dataclass(frozen=True)
class StreamResult:
    words: list[Word]
    latencies: list[float]  # per word: when it was shown minus when it was said
    first_word_at: float | None  # seconds after the stream started
    processing_seconds: float


def run_stream(
    samples: NDArray[np.float32],
    rate: int,
    bounds: list[tuple[int, int]],
    transcribe: ChunkTranscriber,
    clock: Callable[[], float] = time.perf_counter,
) -> StreamResult:
    words: list[Word] = []
    latencies: list[float] = []
    first_word_at = None
    finished = processing = 0.0
    for start, end in bounds:
        began = clock()
        chunk_words = transcribe(samples[start:end], start / rate)
        elapsed = clock() - began
        processing += elapsed
        finished = max(finished, end / rate) + elapsed
        if chunk_words and first_word_at is None:
            first_word_at = finished
        words += chunk_words
        latencies += [finished - word.end for word in chunk_words]
    return StreamResult(words, latencies, first_word_at, processing)
