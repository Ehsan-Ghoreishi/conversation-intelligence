import itertools

import numpy as np
import pytest

from meeting_intel.schemas import Word
from meeting_intel.streaming.chunker import chunk_bounds
from meeting_intel.streaming.engine import run_stream

RATE = 1000


def test_chunks_cover_the_audio_without_gaps() -> None:
    bounds = chunk_bounds(np.ones(2500, dtype=np.float32), RATE, 1.0, at_pauses=False)

    assert bounds == [(0, 1000), (1000, 2000), (2000, 2500)]


def test_pause_cut_moves_to_the_silence() -> None:
    samples = np.ones(2000, dtype=np.float32)
    samples[700:800] = 0

    bounds = chunk_bounds(samples, RATE, 1.0, at_pauses=True)

    assert bounds[0] == (0, 750)
    assert bounds[-1][1] == 2000
    assert all(a[1] == b[0] for a, b in itertools.pairwise(bounds))


def test_latency_includes_waiting_behind_a_slow_chunk() -> None:
    ticks = iter([0.0, 1.5, 10.0, 10.2])  # first chunk takes 1.5 s, second 0.2 s

    def transcribe(samples: np.ndarray, offset: float) -> list[Word]:
        return [Word(text="w", start=offset, end=offset + 0.5)]

    result = run_stream(
        np.zeros(2000, dtype=np.float32),
        RATE,
        [(0, 1000), (1000, 2000)],
        transcribe,
        clock=lambda: next(ticks),
    )

    # Chunk 1 is done at 1.0 + 1.5; chunk 2 waits for it and is done at 2.7.
    assert result.latencies == pytest.approx([2.0, 1.2])
    assert result.first_word_at == 2.5
