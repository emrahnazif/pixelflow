from collections import deque
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union
import warnings

import numpy as np


class Buffer:
    """Rolling window of frames and results yielding each frame once with past and future context.

    `update` returns the frame `delay` (`frames // 2`) frames back once its future is buffered,
    and `(None, None)` during warm-up; call `flush()` at end-of-stream for the remaining `delay` frames.
    """

    def __init__(self, frames: int = 5) -> None:
        if frames < 1:
            raise ValueError("Buffer size must be at least 1")
        if frames > 1000:
            raise ValueError("Buffer size must not exceed 1000 frames")

        if frames % 2 == 0:
            warnings.warn(f"Buffer size {frames} is even. Consider using odd number for clean middle frame.")

        self.buffer_size = frames
        self.frame_buffer: deque = deque(maxlen=frames)
        self.results_buffer: deque = deque(maxlen=frames)
        self._frame_count = 0
        self._current: Optional[int] = None

    @property
    def is_full(self) -> bool:
        return len(self.frame_buffer) == self.buffer_size

    def update(self, results: Any, frame: np.ndarray) -> Tuple[Any, Optional[np.ndarray]]:
        """Append `(results, frame.copy())` and return `(results, frame)` from `delay` frames back, or `(None, None)`."""
        self.frame_buffer.append(frame.copy())
        self.results_buffer.append(results)
        self._frame_count += 1

        index = len(self.frame_buffer) - 1 - self.delay
        if index < 0:
            self._current = None
            return None, None

        self._current = index
        return self.results_buffer[index], self.frame_buffer[index]

    def flush(self) -> Iterator[Tuple[Any, np.ndarray]]:
        """Yield the remaining buffered `(results, frame)` pairs oldest-first, then reset the buffer."""
        start = 0 if self._current is None else self._current + 1
        for index in range(start, len(self.frame_buffer)):
            self._current = index
            yield self.results_buffer[index], self.frame_buffer[index]
        # Every frame is out; empty the buffer so the next update starts a new video
        # instead of mixing its frames with this one's.
        self.reset()

    def get_buffer_contents(self) -> Tuple[List[Any], List[np.ndarray]]:
        """Return shallow list copies `(results, frames)` of the current buffer."""
        return list(self.results_buffer), list(self.frame_buffer)

    def get_temporal_context(self) -> Optional[Dict[str, Union[List[Any], List[np.ndarray], Any, np.ndarray]]]:
        """Return `past_*`, `current_*`, and `future_*` frames/results around the last returned frame, or `None`."""
        if self._current is None:
            return None

        index = self._current
        frames = list(self.frame_buffer)
        results = list(self.results_buffer)

        return {
            'past_frames': frames[:index],
            'past_results': results[:index],
            'current_frame': frames[index],
            'current_results': results[index],
            'future_frames': frames[index + 1:],
            'future_results': results[index + 1:],
        }

    def reset(self) -> None:
        """Clear all buffered frames, results, and counters."""
        self.frame_buffer.clear()
        self.results_buffer.clear()
        self._frame_count = 0
        self._current = None

    @property
    def frames_processed(self) -> int:
        return self._frame_count

    @property
    def current_size(self) -> int:
        return len(self.frame_buffer)

    @property
    def delay(self) -> int:
        return self.buffer_size // 2 if self.buffer_size > 1 else 0
