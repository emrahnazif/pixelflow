from typing import List, Literal, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from ..detections import Detections

import cv2
import numpy as np
from ._text import FontSpec, _draw_lines, _measure_lines, _resolve_font_size
from .utils import _get_adaptive_params, _meets_confidence
from ..colors import _get_color_for_prediction


def keypoint(
    image: np.ndarray,
    detections: "Detections",
    radius: Optional[int] = None,
    thickness: Optional[int] = None,
    colors: Optional[List[tuple]] = None,
    show_names: bool = False,
    min_confidence: float = 0.0,
    color_by: Literal["class", "track", "instance"] = "class",
    font: FontSpec = "sans",
    font_size: Optional[int] = None,
) -> np.ndarray:
    """Draw keypoint circles onto `image` in-place and return it.

    Skips keypoints scoring below `min_confidence` (unscored keypoints always draw).
    `thickness=None` draws filled circles.
    """
    if radius is None:
        params = _get_adaptive_params(image)
        radius = max(3, params["thickness"] * 2)

    if thickness is None:
        thickness = -1

    resolved_size = (
        _resolve_font_size(image, font, font_size=font_size, font_scale=0.4)
        if show_names
        else 12
    )

    for idx, detection in enumerate(detections):
        if detection.keypoints is None or len(detection.keypoints) == 0:
            continue

        color = _get_color_for_prediction(detection, colors, color_by=color_by, index=idx)

        for kp in detection.keypoints:
            if not _meets_confidence(kp, min_confidence):
                continue

            x, y = int(kp.x), int(kp.y)
            cv2.circle(image, (x, y), radius, color, thickness)

            if show_names and kp.name:
                _, th, items = _measure_lines(
                    [kp.name],
                    font=font,
                    font_size=resolved_size,
                    hershey_scale=0.4,
                    hershey_thickness=1,
                )
                text_x = x + radius + 2
                text_y = y - radius - 2 - th
                _draw_lines(
                    image,
                    [kp.name],
                    items,
                    text_x,
                    text_y,
                    color=color,
                    hershey_scale=0.4,
                    hershey_thickness=1,
                )

    return image
