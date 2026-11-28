from typing import List, Literal, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from ..detections import Detections

import cv2
import numpy as np
from .utils import _get_adaptive_params
from ..colors import _get_color_for_prediction


def filled_box(
    image: np.ndarray,
    detections: 'Detections',
    opacity: Optional[float] = None,
    colors: Optional[List[tuple]] = None,
    color_by: Literal['class', 'track', 'instance'] = 'class',
) -> np.ndarray:
    """Draw semi-transparent filled bounding boxes onto `image` in-place and return it.

    `opacity` is clamped to `[0.0, 1.0]` and adapts to image size (0.3–0.5) when omitted.
    """
    # Get adaptive opacity if not specified
    if opacity is None:
        params = _get_adaptive_params(image)
        # Calculate opacity based on image size - larger images get slightly lower opacity
        base_scale = np.sqrt(image.shape[0] * image.shape[1]) / 1000
        opacity = min(0.5, max(0.3, 0.4 - (base_scale - 1) * 0.05))
    
    # Clamp opacity to valid range
    opacity = max(0.0, min(1.0, opacity))
    
    img_h, img_w = image.shape[:2]

    # Blend strictly inside each box's clipped ROI rather than copying the full frame
    for idx, result in enumerate(detections):
        bbox = result.bbox
        x1, y1, x2, y2 = map(int, bbox)
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1

        rx1, ry1 = max(0, x1), max(0, y1)
        rx2, ry2 = min(img_w, x2 + 1), min(img_h, y2 + 1)
        if rx1 >= rx2 or ry1 >= ry2:
            continue

        color = _get_color_for_prediction(result, colors, color_by=color_by, index=idx)
        roi = image[ry1:ry2, rx1:rx2]
        if opacity >= 1.0:
            roi[:] = color
        elif opacity > 0.0:
            fill = np.empty_like(roi)
            fill[:] = color
            cv2.addWeighted(fill, opacity, roi, 1 - opacity, 0, roi)

    return image