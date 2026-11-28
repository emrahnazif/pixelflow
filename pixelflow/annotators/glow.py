from typing import TYPE_CHECKING, List, Literal, Optional

if TYPE_CHECKING:
    from ..detections import Detections

import cv2
import numpy as np

from ..colors import _get_color_for_prediction
from ._effects import (
    _composite_glow_canvas,
    _core_highlight,
    _extract_contours,
    _make_glow_canvas,
)
from .utils import _get_adaptive_params


def glow(
    image: np.ndarray,
    detections: "Detections",
    shape: Literal["auto", "box", "polygon", "mask"] = "auto",
    radius: int = 18,
    intensity: float = 0.9,
    thickness: Optional[int] = None,
    core: bool = True,
    colors: Optional[List[tuple]] = None,
    palette: str = "default",
    color_by: Literal["class", "track", "instance"] = "class",
) -> np.ndarray:
    """Draw an additive outer neon glow around each detection in-place and return `image`.

    `shape='auto'` follows `segments`, then `masks`, else `bbox`. Uses a quarter-resolution
    dual-pass bloom composited strictly inside the active region, plus an optional bright `core`.
    """
    assert isinstance(image, np.ndarray), "Input image must be a NumPy array."

    if len(detections) == 0:
        return image

    if shape not in ("auto", "box", "polygon", "mask"):
        raise ValueError(f"shape must be 'auto', 'box', 'polygon', or 'mask', got {shape!r}")

    if thickness is None:
        thickness = _get_adaptive_params(image)["thickness"]
    thickness = max(1, int(thickness))

    h, w = image.shape[:2]
    small, scale = _make_glow_canvas(image)
    small_thick = max(2, int(round((thickness + 2) / scale)))

    # Collect extracted geometries once so we can draw the bloom pass first and core pass second.
    draw_items = []
    for idx, det in enumerate(detections):
        kind, geoms = _extract_contours(det, shape, (h, w))
        if not geoms:
            continue
        color = _get_color_for_prediction(det, colors, palette=palette, color_by=color_by, index=idx)
        draw_items.append((kind, geoms, color))

        if kind == "box":
            (x1, y1), (x2, y2) = geoms[0]
            cv2.rectangle(
                small,
                (x1 // scale, y1 // scale),
                (x2 // scale, y2 // scale),
                color,
                small_thick,
                cv2.LINE_AA,
            )
        else:
            scaled_polys = [(pts // scale).reshape((-1, 1, 2)) for pts in geoms]
            cv2.polylines(small, scaled_polys, isClosed=True, color=color, thickness=small_thick, lineType=cv2.LINE_AA)

    if not draw_items:
        return image

    _composite_glow_canvas(image, small, scale, radius=radius, intensity=intensity)

    if core:
        inner_thick = max(1, thickness // 2)
        for kind, geoms, color in draw_items:
            filament = _core_highlight(color, mix=0.55)
            if kind == "box":
                (x1, y1), (x2, y2) = geoms[0]
                cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
                cv2.rectangle(image, (x1, y1), (x2, y2), filament, inner_thick, cv2.LINE_AA)
            else:
                polys = [pts.reshape((-1, 1, 2)) for pts in geoms]
                cv2.polylines(image, polys, isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)
                cv2.polylines(image, polys, isClosed=True, color=filament, thickness=inner_thick, lineType=cv2.LINE_AA)

    return image
