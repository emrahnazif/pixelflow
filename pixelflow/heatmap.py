from typing import TYPE_CHECKING, List, Literal, Optional, Tuple, Union

if TYPE_CHECKING:
    from .detections import Detections

import numpy as np

from .strategies import POINT_STRATEGIES

_ANCHOR_FRACTIONS = {
    "center": (0.5, 0.5),
    "bottom_center": (0.5, 1.0),
    "top_center": (0.5, 0.0),
    "top_left": (0.0, 0.0),
    "top_right": (1.0, 0.0),
    "bottom_left": (0.0, 1.0),
    "bottom_right": (1.0, 1.0),
    "left_center": (0.0, 0.5),
    "right_center": (1.0, 0.5),
}


def _auto_grid_scale(height: int, width: int) -> float:
    min_dim = min(height, width)
    if min_dim >= 256:
        return 0.25
    if min_dim >= 64:
        return 0.5
    return 1.0


class Heatmap:
    """Fixed-memory spatial impulse accumulator for long-running or cumulative heatmaps.

    Pass `half_life` (seconds) with `fps` for multi-minute/hour rolling windows, or leave
    `decay=1.0` for all-time accumulation. Pass to `pf.annotate.heatmap(frame, dets, accumulator=heat)`
    for one-line live video, or call `heat.update(dets, frame)` headless and render once.
    """

    def __init__(
        self,
        size: Optional[Tuple[int, int]] = None,
        position: Literal[
            "bottom_center",
            "center",
            "top_center",
            "top_left",
            "top_right",
            "bottom_left",
            "bottom_right",
            "left_center",
            "right_center",
        ] = "bottom_center",
        decay: float = 1.0,
        half_life: Optional[float] = None,
        fps: float = 30.0,
        scale: Optional[float] = None,
    ) -> None:
        if position not in POINT_STRATEGIES:
            raise ValueError(
                f"Invalid position {position!r}. Expected one of {sorted(POINT_STRATEGIES)}"
            )
        if not (0.0 <= decay <= 1.0):
            raise ValueError(f"decay must be in [0.0, 1.0], got {decay}")
        if half_life is not None:
            if decay != 1.0:
                raise ValueError("Pass either half_life or decay, not both.")
            if half_life <= 0.0:
                raise ValueError(f"half_life must be positive, got {half_life}")
            if fps <= 0.0:
                raise ValueError(f"fps must be positive, got {fps}")
            decay = float(0.5 ** (1.0 / (half_life * fps)))
        if scale is not None and not (0.0 < scale <= 1.0):
            raise ValueError(f"scale must be in (0.0, 1.0], got {scale}")

        self.position = position
        self.decay = float(decay)
        self.half_life = half_life
        self.fps = float(fps)
        self._requested_scale = scale
        self._scale: Optional[float] = scale
        self._frame_size: Optional[Tuple[int, int]] = None
        self._grid: Optional[np.ndarray] = None
        self._frames: int = 0

        if size is not None:
            w, h = int(size[0]), int(size[1])
            if w <= 0 or h <= 0:
                raise ValueError(f"size must have positive (width, height), got {size}")
            self._init_grid(h, w)

    def _init_grid(self, height: int, width: int) -> None:
        self._frame_size = (width, height)
        scale = self._requested_scale if self._requested_scale is not None else _auto_grid_scale(height, width)
        self._scale = float(scale)
        sh = max(1, int(round(height * scale)))
        sw = max(1, int(round(width * scale)))
        self._grid = np.zeros((sh, sw), dtype=np.float32)

    @property
    def grid(self) -> Optional[np.ndarray]:
        return self._grid

    @property
    def frame_size(self) -> Optional[Tuple[int, int]]:
        return self._frame_size

    @property
    def scale(self) -> Optional[float]:
        return self._scale

    @property
    def frames(self) -> int:
        return self._frames

    def update(
        self,
        detections: "Detections",
        frame: Optional[Union[np.ndarray, Tuple[int, int]]] = None,
        weight: float = 1.0,
    ) -> "Heatmap":
        """Decay existing heat and scatter `detections` anchors onto the internal grid in place."""
        if self._grid is None:
            if frame is None:
                raise ValueError(
                    "Heatmap size is not initialized yet: pass size=(width, height) at init "
                    "or pass frame / (height, width) to update()."
                )
            if isinstance(frame, np.ndarray):
                h, w = frame.shape[:2]
            else:
                h, w = int(frame[0]), int(frame[1])
            if h <= 0 or w <= 0:
                raise ValueError(f"Invalid frame dimensions {(h, w)}")
            self._init_grid(h, w)

        assert self._grid is not None and self._frame_size is not None

        if self.decay < 1.0 and self._frames > 0:
            self._grid *= self.decay

        self._frames += 1
        if len(detections) == 0 or weight == 0.0:
            return self

        sh, sw = self._grid.shape
        fw, fh = self._frame_size
        sx = sw / float(fw)
        sy = sh / float(fh)
        ax, ay = _ANCHOR_FRACTIONS[self.position]

        xs: List[int] = []
        ys: List[int] = []
        for det in detections:
            bbox = det.bbox
            if bbox is None:
                continue
            x1, y1, x2, y2 = bbox
            gx = int((x1 + (x2 - x1) * ax) * sx)
            gy = int((y1 + (y2 - y1) * ay) * sy)
            if 0 <= gx < sw and 0 <= gy < sh:
                xs.append(gx)
                ys.append(gy)

        if xs:
            np.add.at(self._grid, (ys, xs), float(weight))

        return self

    def reset(self) -> "Heatmap":
        """Zero the accumulated heat grid and frame counter in place."""
        if self._grid is not None:
            self._grid.fill(0.0)
        self._frames = 0
        return self
