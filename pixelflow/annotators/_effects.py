"""Shared high-FPS compositing primitives (quarter-res additive bloom & geometry helpers)."""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np


def _choose_bloom_scale(height: int, width: int) -> int:
    min_dim = min(height, width)
    if min_dim >= 256:
        return 4
    if min_dim >= 64:
        return 2
    return 1


def _make_glow_canvas(image: np.ndarray) -> Tuple[np.ndarray, int]:
    """Allocate a downsampled `(sh, sw, 3)` uint8 canvas for fast additive bloom."""
    h, w = image.shape[:2]
    scale = _choose_bloom_scale(h, w)
    sh = max(1, (h + scale - 1) // scale)
    sw = max(1, (w + scale - 1) // scale)
    return np.zeros((sh, sw, 3), dtype=np.uint8), scale


def _composite_glow_canvas(
    image: np.ndarray,
    small: np.ndarray,
    scale: int,
    radius: int,
    intensity: float,
) -> None:
    """Blur `small` with a dual-pass tight+wide bloom and add onto `image` in-place."""
    if radius <= 0 or intensity <= 0.0 or not small.any():
        return

    h, w = image.shape[:2]
    sh, sw = small.shape[:2]

    # Dual-pass bloom: tight bright inner halo + wide soft outer halo.
    k_wide = max(3, int(round(radius / scale * 2.5)) | 1)
    k_tight = max(3, int(round(max(1.0, radius / scale * 0.9))) | 1)

    wide = cv2.GaussianBlur(small, (k_wide, k_wide), 0)
    if k_tight < k_wide:
        tight = cv2.GaussianBlur(small, (k_tight, k_tight), 0)
        bloom = cv2.addWeighted(tight, 0.75 * intensity, wide, 0.70 * intensity, 0.0)
    else:
        bloom = cv2.convertScaleAbs(wide, alpha=1.25 * intensity)

    # Composite strictly inside the non-zero bounding box of the bloom buffer
    # for zero double-blending seams and sparse-scene speedup.
    nonzero = bloom[:, :, 0] | bloom[:, :, 1] | bloom[:, :, 2]
    bx, by, bw, bh = cv2.boundingRect(nonzero)
    if bw == 0 or bh == 0:
        return

    sy0 = max(0, by - 1)
    sy1 = min(sh, by + bh + 1)
    sx0 = max(0, bx - 1)
    sx1 = min(sw, bx + bw + 1)

    fy0 = sy0 * scale
    fy1 = min(h, sy1 * scale)
    fx0 = sx0 * scale
    fx1 = min(w, sx1 * scale)
    if fx0 >= fx1 or fy0 >= fy1:
        return

    patch = bloom[sy0:sy1, sx0:sx1]
    if scale > 1:
        patch = cv2.resize(patch, (fx1 - fx0, fy1 - fy0), interpolation=cv2.INTER_LINEAR)

    roi = image[fy0:fy1, fx0:fx1]
    cv2.add(roi, patch, dst=roi)


def _core_highlight(color: Tuple[int, int, int], mix: float = 0.55) -> Tuple[int, int, int]:
    """Blend `color` toward white to create a luminous neon core filament."""
    return tuple(int(round(c + (255 - c) * mix)) for c in color[:3])


def _mask_u8(mask: np.ndarray) -> np.ndarray:
    """Return a contiguous 0/1 (or 0/255) `uint8` view of a binary mask, copying only when needed."""
    if mask.dtype == np.bool_:
        return np.ascontiguousarray(mask).view(np.uint8)
    if mask.dtype == np.uint8:
        return np.ascontiguousarray(mask)
    return np.ascontiguousarray(mask > 0, dtype=np.uint8)


def _mask_roi_bounds(
    mask: np.ndarray,
    bbox,
    h: int,
    w: int,
) -> Optional[Tuple[int, int, int, int]]:
    """Return `(x1, y1, x2, y2)` enclosing every set pixel of full-frame `mask`, or `None` if empty.

    Uses the detection's padded `bbox` when the mask lies inside it (cheap), otherwise the
    mask's exact bounding rectangle.
    """
    if bbox is not None:
        rx1 = max(0, int(bbox[0]) - 2)
        ry1 = max(0, int(bbox[1]) - 2)
        rx2 = min(w, int(bbox[2]) + 3)
        ry2 = min(h, int(bbox[3]) + 3)
        if rx1 < rx2 and ry1 < ry2:
            sub = mask[ry1:ry2, rx1:rx2]
            if sub.any():
                touches_interior = (
                    (rx1 > 0 and sub[:, 0].any())
                    or (rx2 < w and sub[:, -1].any())
                    or (ry1 > 0 and sub[0, :].any())
                    or (ry2 < h and sub[-1, :].any())
                )
                if not touches_interior:
                    return rx1, ry1, rx2, ry2
    x, y, bw, bh = cv2.boundingRect(_mask_u8(mask))
    if not (bw and bh):
        return None
    return x, y, x + bw, y + bh


def _extract_contours(
    detection,
    shape: str,
    frame_shape: Tuple[int, int],
) -> Tuple[str, List[np.ndarray]]:
    """Return `(kind, list_of_Nx2_int32_arrays)` for `shape` in `'auto'|'box'|'polygon'|'mask'`.

    `kind` is `'poly'` (closed contours) or `'box'` (single 2-point `[x1,y1],[x2,y2]`).
    """
    h, w = frame_shape

    def _from_segments() -> List[np.ndarray]:
        if not detection.segments:
            return []
        polys = []
        for part in detection.segments:
            pts = np.asarray(part, dtype=np.int32)
            if len(pts) >= 3:
                polys.append(pts)
        return polys

    def _from_masks() -> List[np.ndarray]:
        if not detection.masks:
            return []
        polys: List[np.ndarray] = []
        for m in detection.masks:
            if isinstance(m, np.ndarray) and m.ndim == 2:
                if m.shape[:2] != (h, w):
                    continue
                bounds = _mask_roi_bounds(m, detection.bbox, h, w)
                if bounds is None:
                    continue
                rx1, ry1, rx2, ry2 = bounds
                cnts, _ = cv2.findContours(
                    _mask_u8(m[ry1:ry2, rx1:rx2]),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                    offset=(rx1, ry1),
                )
                for cnt in cnts:
                    if len(cnt) >= 3:
                        polys.append(cnt[:, 0, :].astype(np.int32))
            elif isinstance(m, list) and len(m) >= 3:
                pts = np.asarray(m, dtype=np.int32)
                if pts.ndim == 2 and pts.shape[1] == 2:
                    polys.append(pts)
        return polys

    def _from_box() -> List[np.ndarray]:
        if detection.bbox is None:
            return []
        x1, y1, x2, y2 = map(int, detection.bbox)
        return [np.array([[x1, y1], [x2, y2]], dtype=np.int32)]

    if shape == "box":
        return "box", _from_box()
    if shape == "polygon":
        return "poly", _from_segments()
    if shape == "mask":
        return "poly", _from_masks()
    if shape == "auto":
        polys = _from_segments()
        if polys:
            return "poly", polys
        polys = _from_masks()
        if polys:
            return "poly", polys
        return "box", _from_box()

    raise ValueError(f"shape must be 'auto', 'box', 'polygon', or 'mask', got {shape!r}")
