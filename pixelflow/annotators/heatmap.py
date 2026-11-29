from functools import lru_cache
from typing import TYPE_CHECKING, List, Literal, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    from ..buffer import Buffer
    from ..detections import Detections
    from ..heatmap import Heatmap

import cv2
import numpy as np

from ..heatmap import Heatmap as _HeatmapClass
from ..strategies import POINT_STRATEGIES
from ._effects import _choose_bloom_scale

# Anchor fractions (ax, ay) matching strategies.get_anchor_position without per-box call overhead.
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

_CV2_COLORMAPS = {
    "turbo": cv2.COLORMAP_TURBO,
    "inferno": cv2.COLORMAP_INFERNO,
    "magma": cv2.COLORMAP_MAGMA,
    "plasma": cv2.COLORMAP_PLASMA,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "hot": cv2.COLORMAP_HOT,
    "jet": cv2.COLORMAP_JET,
}

AVAILABLE_COLORMAPS: Tuple[str, ...] = tuple(_CV2_COLORMAPS.keys())


@lru_cache(maxsize=16)
def _named_lut(name: str) -> np.ndarray:
    key = name.lower()
    if key not in _CV2_COLORMAPS:
        raise ValueError(
            f"Unknown colormap {name!r}. Expected one of {AVAILABLE_COLORMAPS} or a list of RGB stops."
        )
    ramp = np.arange(256, dtype=np.uint8).reshape(256, 1)
    # OpenCV applyColorMap returns BGR; convert once to RGB for PixelFlow.
    lut = cv2.applyColorMap(ramp, _CV2_COLORMAPS[key])[:, 0, ::-1].copy()
    lut.setflags(write=False)
    return lut


def _resolve_lut(colormap: Union[str, Sequence[Tuple[int, int, int]]]) -> np.ndarray:
    if isinstance(colormap, str):
        return _named_lut(colormap)
    stops = np.asarray(colormap, dtype=np.float32)
    if stops.ndim != 2 or stops.shape[1] != 3 or len(stops) < 2:
        raise ValueError("Custom colormap must be a sequence of at least two (R, G, B) tuples.")
    xs = np.linspace(0.0, 255.0, len(stops), dtype=np.float32)
    grid = np.arange(256, dtype=np.float32)
    lut = np.stack([np.interp(grid, xs, stops[:, c]) for c in range(3)], axis=-1)
    return np.clip(np.round(lut), 0, 255).astype(np.uint8)


def _extract_frames(
    detections: Union["Detections", "Buffer", Sequence["Detections"]],
    max_length: Optional[int],
) -> List["Detections"]:
    # Single Detections container
    if hasattr(detections, "detections") and not hasattr(detections, "results_buffer"):
        return [detections]

    # pf.Buffer: align heatmap window with Buffer's delayed current frame
    if hasattr(detections, "get_temporal_context") and hasattr(detections, "results_buffer"):
        ctx = detections.get_temporal_context()
        if ctx is not None:
            frames = list(ctx["past_results"]) + [ctx["current_results"]]
        else:
            frames = list(detections.results_buffer)
    else:
        frames = list(detections)

    frames = [f for f in frames if f is not None]
    if max_length is not None and max_length > 0:
        frames = frames[-max_length:]
    return frames


def _render_grid(
    image: np.ndarray,
    grid: np.ndarray,
    radius: int,
    lut: np.ndarray,
    opacity: float,
    threshold: float,
    gamma: float,
    vmax: Optional[float],
) -> np.ndarray:
    h, w = image.shape[:2]
    sh, sw = grid.shape[:2]
    scale_x = w / float(sw)
    scale_y = h / float(sh)
    eff_scale = 0.5 * (scale_x + scale_y)

    # Blur a fresh working copy so long-running accumulators never smear/drift across frames.
    sigma = max(1.0, radius / (eff_scale * 2.0))
    k = max(3, int(round(sigma * 6.0)) | 1)
    blurred = cv2.GaussianBlur(grid, (k, k), sigmaX=sigma)

    peak = float(vmax) if (vmax is not None and vmax > 0.0) else float(blurred.max())
    if peak <= 1e-9:
        return image

    norm = np.clip(blurred * (1.0 / peak), 0.0, 1.0)
    if gamma != 1.0:
        np.power(norm, gamma, out=norm)

    # Smooth zero-at-cold alpha ramp so empty background keeps its original pixels untinted.
    if threshold > 0.0:
        ramp = np.clip((norm - threshold) * (1.4 / (1.0 - threshold)), 0.0, 1.0)
    else:
        ramp = np.clip(norm * 1.4, 0.0, 1.0)
    alpha_small = np.round(ramp * (opacity * 255.0)).astype(np.uint8)

    bx, by, bw, bh = cv2.boundingRect(alpha_small)
    if bw == 0 or bh == 0:
        return image

    sy0 = max(0, by - 1)
    sy1 = min(sh, by + bh + 1)
    sx0 = max(0, bx - 1)
    sx1 = min(sw, bx + bw + 1)

    fy0 = int(np.floor(sy0 * scale_y))
    fy1 = min(h, int(np.ceil(sy1 * scale_y)))
    fx0 = int(np.floor(sx0 * scale_x))
    fx1 = min(w, int(np.ceil(sx1 * scale_x)))
    if fx0 >= fx1 or fy0 >= fy1:
        return image

    idx_roi = np.round(norm[sy0:sy1, sx0:sx1] * 255.0).astype(np.uint8)
    colored_roi = lut[idx_roi]
    alpha_roi = alpha_small[sy0:sy1, sx0:sx1]

    fw, fh = fx1 - fx0, fy1 - fy0
    if (fw, fh) != (sx1 - sx0, sy1 - sy0):
        colored_up = cv2.resize(colored_roi, (fw, fh), interpolation=cv2.INTER_LINEAR)
        alpha_up = cv2.resize(alpha_roi, (fw, fh), interpolation=cv2.INTER_LINEAR)
    else:
        colored_up = colored_roi
        alpha_up = alpha_roi

    a3 = cv2.cvtColor(alpha_up, cv2.COLOR_GRAY2RGB)
    inv3 = cv2.bitwise_not(a3)
    roi = image[fy0:fy1, fx0:fx1]
    fg_p = cv2.multiply(colored_up, a3, scale=1.0 / 255.0)
    bg_p = cv2.multiply(roi, inv3, scale=1.0 / 255.0)
    cv2.add(fg_p, bg_p, dst=roi)
    return image


def heatmap(
    image: np.ndarray,
    detections: Union["Detections", "Buffer", Sequence["Detections"], "Heatmap"],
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
    radius: int = 32,
    decay: float = 0.98,
    colormap: Union[str, Sequence[Tuple[int, int, int]]] = "turbo",
    opacity: float = 0.65,
    threshold: float = 0.05,
    gamma: float = 0.7,
    vmax: Optional[float] = None,
    max_length: Optional[int] = None,
    accumulator: Optional["Heatmap"] = None,
) -> np.ndarray:
    """Draw a spatial density heatmap onto `image` in-place and return it.

    `detections` accepts a single `Detections`, a `pf.Buffer` / sequence of `Detections`,
    or a `pf.Heatmap` accumulator. For long-running (30-min / multi-hour) video, pass a
    `pf.Heatmap` via `accumulator=` to update and draw in one line at constant memory.
    """
    assert isinstance(image, np.ndarray), "Input image must be a NumPy array."

    if position not in POINT_STRATEGIES:
        raise ValueError(
            f"Invalid position {position!r}. Expected one of {sorted(POINT_STRATEGIES)}"
        )

    lut = _resolve_lut(colormap)
    opacity = max(0.0, min(1.0, float(opacity)))
    threshold = max(0.0, min(0.99, float(threshold)))
    decay = max(0.0, min(1.0, float(decay)))
    radius = max(2, int(radius))
    gamma = max(0.05, float(gamma))

    # Case 1: Caller passed a pf.Heatmap directly (e.g. headless accumulation -> summary render).
    if isinstance(detections, _HeatmapClass):
        if accumulator is not None:
            raise ValueError("Pass a pf.Heatmap as detections or as accumulator=, not both.")
        if opacity <= 0.0 or detections.grid is None or not detections.grid.any():
            return image
        return _render_grid(image, detections.grid, radius, lut, opacity, threshold, gamma, vmax)

    # Case 2: One-line long-running video mode via accumulator=pf.Heatmap(...).
    if accumulator is not None:
        if not isinstance(accumulator, _HeatmapClass):
            raise TypeError(f"accumulator must be a pf.Heatmap, got {type(accumulator).__name__}")
        frames = _extract_frames(detections, max_length)
        for frame_dets in frames:
            accumulator.update(frame_dets, frame=image)
        if opacity <= 0.0 or accumulator.grid is None or not accumulator.grid.any():
            return image
        return _render_grid(image, accumulator.grid, radius, lut, opacity, threshold, gamma, vmax)

    if opacity <= 0.0:
        return image

    frames = _extract_frames(detections, max_length)
    if not frames:
        return image

    h, w = image.shape[:2]
    scale = _choose_bloom_scale(h, w)
    sh = max(1, (h + scale - 1) // scale)
    sw = max(1, (w + scale - 1) // scale)
    inv_scale = 1.0 / scale
    ax, ay = _ANCHOR_FRACTIONS[position]

    grid = np.zeros((sh, sw), dtype=np.float32)
    n_frames = len(frames)
    has_points = False

    for i, frame_dets in enumerate(frames):
        if len(frame_dets) == 0:
            continue
        weight = 1.0 if (decay >= 1.0 or i == n_frames - 1) else (decay ** (n_frames - 1 - i))
        if weight <= 1e-4:
            continue
        xs: List[int] = []
        ys: List[int] = []
        for det in frame_dets:
            bbox = det.bbox
            if bbox is None:
                continue
            x1, y1, x2, y2 = bbox
            gx = int((x1 + (x2 - x1) * ax) * inv_scale)
            gy = int((y1 + (y2 - y1) * ay) * inv_scale)
            if 0 <= gx < sw and 0 <= gy < sh:
                xs.append(gx)
                ys.append(gy)
        if xs:
            np.add.at(grid, (ys, xs), weight)
            has_points = True

    if not has_points:
        return image

    return _render_grid(image, grid, radius, lut, opacity, threshold, gamma, vmax)
