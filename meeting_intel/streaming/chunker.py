"""Cut a recording into the pieces a live system would receive."""

import numpy as np
from numpy.typing import NDArray

FRAME_SECONDS = 0.1
SEARCH_FRACTION = 0.4


def quietest_cut(samples: NDArray[np.float32], start: int, end: int, rate: int) -> int:
    """Return the middle of the quietest frame near the end of samples[start:end].

    Cutting in a pause avoids splitting a word between two chunks.
    """
    frame = int(FRAME_SECONDS * rate)
    first = end - int((end - start) * SEARCH_FRACTION)
    positions = range(first, end - frame + 1, frame)
    if not positions:
        return end
    energy = [float(np.mean(samples[p : p + frame] ** 2)) for p in positions]
    return positions[int(np.argmin(energy))] + frame // 2


def chunk_bounds(
    samples: NDArray[np.float32], rate: int, seconds: float, at_pauses: bool
) -> list[tuple[int, int]]:
    """Split into chunks of at most `seconds`, covering every sample once."""
    size = int(seconds * rate)
    bounds = []
    start = 0
    while start < len(samples):
        end = min(start + size, len(samples))
        if at_pauses and end < len(samples):
            end = quietest_cut(samples, start, end, rate)
        bounds.append((start, end))
        start = end
    return bounds
