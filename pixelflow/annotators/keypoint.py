from typing import List, Literal, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from ..detections import Detections

import cv2
import numpy as np
from .utils import _get_adaptive_params, _meets_confidence
from ..colors import _get_color_for_prediction


def keypoint(
    image: np.ndarray,
    detections: 'Detections',
    radius: Optional[int] = None,
    thickness: Optional[int] = None,
    colors: Optional[List[tuple]] = None,
    show_names: bool = False,
    min_confidence: float = 0.0,
    color_by: Literal['class', 'track', 'instance'] = 'class',
) -> np.ndarray:
    """Draw keypoint circles onto `image` in-place and return it.

    Skips keypoints scoring below `min_confidence` (unscored keypoints always draw).
    `thickness=None` draws filled circles.
    """
    # Get adaptive parameters if not specified
    if radius is None:
        params = _get_adaptive_params(image)
        radius = max(3, params['thickness'] * 2)  # Scale radius with image size

    # Default to filled circles
    if thickness is None:
        thickness = -1

    # Draw keypoints for each detection
    for idx, detection in enumerate(detections):
        # Skip if no keypoints
        if detection.keypoints is None or len(detection.keypoints) == 0:
            continue

        color = _get_color_for_prediction(detection, colors, color_by=color_by, index=idx)

        # Draw each keypoint
        for kp in detection.keypoints:
            if not _meets_confidence(kp, min_confidence):
                continue

            x, y = int(kp.x), int(kp.y)

            # Draw keypoint circle
            cv2.circle(image, (x, y), radius, color, thickness)

            # Optionally draw keypoint name
            if show_names and kp.name:
                # Position text slightly above and to the right of the keypoint
                text_x = x + radius + 2
                text_y = y - radius - 2
                cv2.putText(
                    image,
                    kp.name,
                    (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    color,
                    1,
                    cv2.LINE_AA
                )

    return image
