from typing import List, Literal, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from ..detections import Detections

import cv2
import numpy as np
from .utils import _get_adaptive_params
from ..colors import _get_color_for_prediction


def box(
    image: np.ndarray,
    detections: 'Detections',
    thickness: Optional[int] = None,
    colors: Optional[List[tuple]] = None,
    color_by: Literal['class', 'track', 'instance'] = 'class',
) -> np.ndarray:
    """Draw bounding boxes onto `image` in-place and return it.

    `thickness` adapts to image size when omitted; `color_by` picks colors per
    class, track, or instance.
    """
    if thickness is None:
        params = _get_adaptive_params(image)
        thickness = params['thickness']

    for idx, result in enumerate(detections):
        bbox = result.bbox
        x1, y1, x2, y2 = map(int, bbox)

        color = _get_color_for_prediction(result, colors, color_by=color_by, index=idx)

        cv2.rectangle(image, (x1, y1), (x2, y2), color=color, thickness=thickness)

    return image
