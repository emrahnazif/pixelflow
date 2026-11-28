from typing import TYPE_CHECKING, List, Literal, Optional, Tuple

if TYPE_CHECKING:
    from ..detections import Detections

import cv2
import numpy as np
from .utils import _get_adaptive_params
from ..colors import _get_color_for_prediction


def polygon(
    image: np.ndarray,
    detections: 'Detections',
    thickness: Optional[int] = None,
    colors: Optional[List[Tuple[int, int, int]]] = None,
    color_by: Literal['class', 'track', 'instance'] = 'class',
) -> np.ndarray:
    """Draw closed polygon outlines from each detection's `segments` in-place and return `image`.

    Detections without `segments` are skipped.
    """
    assert isinstance(image, np.ndarray), "Input image must be a NumPy array."
    
    # Get adaptive thickness if not specified
    if thickness is None:
        params = _get_adaptive_params(image)
        thickness = params['thickness']

    for idx, result in enumerate(detections):
        # Detections without segments (plain boxes, keypoint-only results) are
        # skipped rather than raising, so mixed Detections can be drawn as-is.
        if not result.segments:
            continue

        # Convert the points to a NumPy array and reshape for OpenCV
        polygon = np.array(result.segments, dtype=np.int32).reshape((-1, 1, 2))
        # Draw the polygon on the canvas
        color = _get_color_for_prediction(result, colors, color_by=color_by, index=idx)
        cv2.polylines(image, [polygon], isClosed=True, color=color, thickness=thickness)

    return image